"""
run_pipeline.py — orchestration and the command-line entry point.

Usage (from Desktop\\claude):
    .\\yeast run_pipeline.py .                          full run, all analysed wells
    .\\yeast run_pipeline.py . --wells E1 H3 H4 --positions 0 1    quick partial run
    .\\yeast run_pipeline.py . --out results\\run1 --resume        continue an interrupted run

Outputs (in --out, default yeast_nd2_pipeline/results/run_<timestamp>/):
    cells.csv      ONE ROW PER SEGMENTED OBJECT, every flag kept (tidy table)
    run_log.json   software versions, every config value, per-file metadata,
                   per-image cell and filter counts, background/outlier tables,
                   autofluorescence comparison, warnings
    cache/         per-field intermediate results, so --resume can skip
                   fields already done (refused if the config changed)

Order, per field (process_field):
  1. read raw pixels (Z, C, Y, X)
  2. segment cells on the projected brightfield              (segment.py)
  3. per fluorescence channel: measurement projection,
     image background from cell-free pixels, subtract          (background.py, step 1)
  4. saturation mask from the RAW planes                      (measure.py)
  5. nuclei in each reporter channel (circular, flagged)      (segment.py)
  6. per-cell measurements on the corrected images            (measure.py)
Then, across all fields (main):
  7. field background outliers                                 (qc.py)
  8. cell filters: border / area / saturation, counted         (qc.py)
  9. autofluorescence from background strains, subtracted     (background.py, step 2)
 10. TagBFP normalisation — role 'sample' ONLY                 (measure.py)
 11. final column naming, CSV + JSON log

Column convention in cells.csv: <ch>_mean, <ch>_integrated, <ch>_nuc_integrated,
<ch>_nuc_fraction are FULLY corrected (image background AND autofluorescence).
The same values after image background only are kept as <ch>_..._bgonly, and
the autofluorescence subtracted is in <ch>_af_subtracted, so every corrected
number can be re-derived from the table.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.metadata as _md
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import background
import io_nd2
import measure
import qc
import samples
import segment

FLUORESCENCE_ROLES = ("bfp", "green", "red")
REPORTER_ROLES = ("green", "red")


def load_dark_offset(nd2_dir: str | Path, cfg: dict[str, Any]) -> float | None:
    """Mean of the camera dark frame named in config, or None if absent."""
    name = cfg["files"].get("dark_frame")
    if not name:
        return None
    p = Path(nd2_dir) / name
    if not p.exists():
        return None
    return float(io_nd2.read_position(p, 0).mean())


def process_field(path: str | Path, position: int, meta: io_nd2.ND2Metadata,
                  cfg: dict[str, Any], dark_offset: float | None = None
                  ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """All per-field steps. Returns (per-cell table, field report).
    `meta` must already have channel roles assigned."""
    path = Path(path)
    stack = io_nd2.read_position(path, position)
    px = meta.pixel_size_x_um
    if meta.pixel_size_y_um and not np.isclose(px, meta.pixel_size_y_um):
        raise ValueError(f"{path.name}: non-square pixels ({px} x {meta.pixel_size_y_um})")

    cells, seg_info = segment.segment_cells(segment.segmentation_image(stack, meta, cfg), px, cfg)

    roles = [r for r in FLUORESCENCE_ROLES if any(c.role == r for c in meta.channels)]
    proj = cfg["projection"]["measurement"]
    corrected, saturated, bg_info = {}, {}, {}
    for r in roles:
        ch = meta.channel(r)
        raw = io_nd2.project_z(stack[:, ch.index], proj)
        surface, info = background.estimate_background(raw, cells, px, cfg["background"],
                                                       dark_offset)
        corrected[r] = background.subtract_background(raw, surface)
        saturated[r] = measure.saturation_mask(stack[:, ch.index], ch.saturation_value)
        bg_info[r] = info

    reporters = {r: corrected[r] for r in REPORTER_ROLES if r in corrected}
    nuc_out, nuc_info = segment.segment_nuclei(cells, reporters, px, cfg)
    df = measure.measure_field(cells, corrected, {r: v[0] for r, v in nuc_out.items()},
                               saturated, px)

    for r, (_, ndf) in nuc_out.items():
        extra = ndf[["cell_id", "nuc_contrast", "nuc_cap_px", "flag_nuc_capped", "flag_nuc_fail"]]
        df = df.merge(extra.add_prefix(f"{r}_").rename(columns={f"{r}_cell_id": "cell_id"}),
                      on="cell_id", how="left")

    df.insert(0, "position_index", position)
    df.insert(0, "image_file", path.name)
    df["acquisition_timestamp"] = meta.acquisition_timestamp
    df["n_z"] = meta.n_z
    for r in roles:
        df[f"{r}_exposure_group"] = qc.exposure_group_label(meta.channel(r))
        df[f"{r}_bg_median"] = bg_info[r]["bg_median"]
        df[f"{r}_bg_crowded"] = bg_info[r]["bg_crowded"]
    df["nuc_method"] = nuc_info["nuc_method"]
    df["nuc_circular"] = nuc_info["nuc_circular"]

    report = {"image_file": path.name, "position_index": position,
              "n_objects": seg_info["n_objects"], "segmentation": seg_info,
              "nuclear": nuc_info, "background": bg_info}
    return df, report


# --------------------------------------------------------------------------- #
# Final table
# --------------------------------------------------------------------------- #
REQUIRED_COLUMNS = [
    "image_file", "acquisition_timestamp", "strain", "construct", "team",
    "channel_exposure_group", "cell_id", "cell_area_um2", "nuc_area_um2", "bfp_mean",
    "green_mean", "green_integrated", "green_nuc_integrated", "green_nuc_fraction",
    "red_mean", "red_integrated", "red_nuc_integrated", "red_nuc_fraction",
    "flag_border", "flag_area", "flag_saturated", "passed_filters"]
CORRECTED_BASES = ("mean", "integrated", "nuc_integrated", "nuc_fraction")


def finalize_cells(cells: pd.DataFrame, af: dict[str, float]) -> pd.DataFrame:
    """Rename to the final convention (see module docstring), pick the
    nuclear area of each strain's own reporter channel, and add BFP ratios
    for role 'sample' only. Expects apply_autofluorescence() output."""
    out = cells.copy()
    for ch in FLUORESCENCE_ROLES:
        for base in CORRECTED_BASES:
            col = f"{ch}_{base}"
            if col in out:
                out[f"{col}_bgonly"] = out[col]
                if f"{col}_af" in out:
                    out[col] = out.pop(f"{col}_af")
        if ch in af:
            out[f"{ch}_af_subtracted"] = af[ch]

    rc = out["reporter_channel"]
    out["nuc_area_um2"] = np.select([rc == "green", rc == "red"],
                                    [out.get("green_nuc_area_um2", np.nan),
                                     out.get("red_nuc_area_um2", np.nan)], default=np.nan)
    out["team"] = out["group"]
    groups = [c for c in (f"{r}_exposure_group" for r in FLUORESCENCE_ROLES) if c in out]
    out["channel_exposure_group"] = out[groups].astype(str).agg(" || ".join, axis=1)

    # TagBFP normalisation: ONLY role 'sample' carries TagBFP (measure.bfp_normalise
    # refuses anything else). Everyone else gets NaN, never a ratio.
    for ch in REPORTER_ROLES:
        out[f"{ch}_bfp_ratio"] = np.nan
    is_sample = out["role"] == "sample"
    if is_sample.any():
        norm = measure.bfp_normalise(out[is_sample], "sample")
        for ch in REPORTER_ROLES:
            out.loc[is_sample, f"{ch}_bfp_ratio"] = norm[f"{ch}_bfp_ratio"]
    out["bfp_normalised"] = is_sample

    missing = [c for c in REQUIRED_COLUMNS if c not in out]
    if missing:
        raise RuntimeError(f"final table lacks required columns {missing}")
    rest = [c for c in out.columns if c not in REQUIRED_COLUMNS]
    return out[REQUIRED_COLUMNS + rest]


# --------------------------------------------------------------------------- #
# Run log helpers
# --------------------------------------------------------------------------- #
def _versions() -> dict[str, str]:
    v = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("nd2", "numpy", "scipy", "pandas", "scikit-image", "cellpose", "torch", "pyyaml"):
        try:
            v[pkg] = _md.version(pkg)
        except _md.PackageNotFoundError:
            v[pkg] = "not installed"
    return v


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, pd.DataFrame):
        return _jsonable(o.to_dict(orient="records"))
    return o


def _config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


# Everything process_field() depends on. A cached field is reused only if all
# of these are unchanged; later steps (filters, autofluorescence, validation)
# always rerun, so changing their settings never needs re-segmentation.
PER_FIELD_SECTIONS = ("files", "projection", "segmentation", "nuclear_segmentation",
                      "background", "channel_roles")
PER_FIELD_MODULES = ("io_nd2.py", "segment.py", "measure.py", "background.py")


def code_fingerprint(files: list[str] | tuple[str, ...] | None = None) -> dict[str, str]:
    """sha256 (16 hex) of each pipeline source file, plus 'combined'."""
    here = Path(__file__).resolve().parent
    files = files or sorted(p.name for p in here.glob("*.py"))
    out = {f: hashlib.sha256((here / f).read_bytes()).hexdigest()[:16] for f in files}
    out["combined"] = hashlib.sha256("".join(out[f] for f in files).encode()).hexdigest()[:16]
    return out


def field_hash(cfg: dict[str, Any]) -> str:
    import inspect
    parts = {"config": {k: cfg.get(k) for k in PER_FIELD_SECTIONS},
             "code": code_fingerprint(PER_FIELD_MODULES)["combined"],
             "process_field": hashlib.sha256(inspect.getsource(process_field).encode()).hexdigest()}
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def exclude_fields(images: pd.DataFrame, entries: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    """Drop the fields listed in config `excluded_fields` (well + position, with a reason).

    Every entry must give a reason. An entry may match nothing (e.g. a --group
    run that does not include that well). Returns the remaining images and a
    record of what was left out (for run_log.json)."""
    keep = pd.Series(True, index=images.index)
    out = []
    for e in entries:
        if not str(e.get("reason", "")).strip():
            raise ValueError(f"excluded_fields entry {e} has no reason")
        hit = (images["well"] == e["well"]) & (images["position_index"] == int(e["position"]))
        for _, r in images[hit].iterrows():
            out.append({"well": e["well"], "image_file": r["image_file"],
                        "position_index": int(r["position_index"]), "reason": e["reason"]})
        keep &= ~hit
    return images[keep], out


def _git_commit(path: Path) -> str | None:
    import subprocess
    try:
        r = subprocess.run(["git", "-C", str(path), "log", "-1", "--format=%H", "--", "."],
                           capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--", "."],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        commit = r.stdout.strip()
        return None if not commit else commit + (" (+uncommitted changes)" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nd2_dir", type=Path)
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--group", help="one group's sample wells + the shared control wells "
                                    "(default: every group on the plate)")
    ap.add_argument("--wells", nargs="+", help="only these wells (default: every non-'other' well)")
    ap.add_argument("--positions", nargs="+", type=int, help="only these field positions")
    ap.add_argument("--resume", action="store_true", help="reuse cached fields in --out")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    started = _dt.datetime.now().isoformat(timespec="seconds")

    cfg = samples.load_config(a.config)
    chash = _config_hash(cfg)
    fhash = field_hash(cfg)
    out_dir = a.out or here / "results" / f"run_{_dt.datetime.now():%Y%m%d_%H%M%S}"
    cache = out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    sheet_path = a.config.parent / cfg["sample_sheet"]["path"]
    sheet = samples.load_sample_sheet(sheet_path, cfg)
    images, map_notes = samples.map_files(a.nd2_dir, sheet, cfg)
    images = images[images["role"] != "other"]
    if a.group:
        try:
            images = images[images["well"].isin(samples.group_wells(sheet, a.group, cfg))]
        except samples.SampleSheetError as e:
            print(f"STOPPED: {e}", file=sys.stderr)
            return 2
    if a.wells:
        images = images[images["well"].isin(a.wells)]
    if a.positions is not None:
        images = images[images["position_index"].isin(a.positions)]
    images, excluded = exclude_fields(images, cfg.get("excluded_fields") or [])
    for x in excluded:
        print(f"excluded by config: {x['image_file']} pos{x['position_index']} ({x['well']}): {x['reason']}")
    if images.empty:
        print("nothing to process", file=sys.stderr)
        return 2

    metas: dict[str, io_nd2.ND2Metadata] = {}
    for p in images["image_path"].unique():
        metas[Path(p).name] = io_nd2.assign_channel_roles(io_nd2.read_metadata(p),
                                                          cfg["channel_roles"])
    qc.assert_uniform([m.n_z for m in metas.values()], "number of z-planes")
    qc.assert_uniform([round(m.pixel_size_x_um, 6) for m in metas.values()], "pixel size")
    dark = load_dark_offset(a.nd2_dir, cfg)

    sheet_cols = [c for c in samples.SHEET_COLUMNS if c != "well"]
    tables, reports, failed = [], [], []
    n = len(images)
    print(f"{n} fields in {images['well'].nunique()} wells -> {out_dir}")
    for i, (_, row) in enumerate(images.iterrows(), 1):
        name, pos = row["image_file"], int(row["position_index"])
        stem = f"{Path(name).stem}_pos{pos}"
        csv_c, js_c = cache / f"{stem}.csv", cache / f"{stem}.json"
        tf = time.perf_counter()
        try:
            if a.resume and csv_c.exists() and js_c.exists():
                rep = json.loads(js_c.read_text())
                if rep.get("field_hash") != fhash:
                    raise RuntimeError("cached field was made with different per-field settings "
                                       "or code; rerun without --resume or into a new --out")
                df = pd.read_csv(csv_c)
                how = "cached"
            else:
                df, rep = process_field(row["image_path"], pos, metas[name], cfg, dark)
                rep["config_hash"] = chash
                rep["field_hash"] = fhash
                df.to_csv(csv_c, index=False)
                js_c.write_text(json.dumps(_jsonable(rep), indent=1))
                how = f"{time.perf_counter() - tf:.0f} s"
        except Exception as e:  # noqa: BLE001 — record, keep going, report loudly
            failed.append({"image_file": name, "position_index": pos, "error": repr(e)})
            print(f"[{i}/{n}] {stem}: FAILED {e!r}")
            continue
        for col in ["well", "seq", "position_name", "field_set"] + sheet_cols:
            df[col] = row[col]
        tables.append(df)
        reports.append(rep)
        print(f"[{i}/{n}] {stem} {row['strain']}: {len(df)} objects ({how})", flush=True)

    if not tables:
        print("every field failed", file=sys.stderr)
        return 1
    cells = pd.concat(tables, ignore_index=True)
    roles = [r for r in FLUORESCENCE_ROLES if f"{r}_mean" in cells]

    # 7. field background outliers
    key = ["image_file", "position_index"]
    fields = cells.groupby(key, sort=False).first().reset_index()[
        key + ["well", "strain", "role"] + [f"{r}_bg_median" for r in roles]
        + [f"{r}_exposure_group" for r in roles]]
    ref_roles = cfg["qc"]["bg_outlier"]["reference_roles"]
    all_ref_wells = set(sheet.loc[sheet["role"].isin(ref_roles), "well"])
    missing_ref = sorted(all_ref_wells - set(fields["well"]))
    if missing_ref:
        warnings.append(f"control wells {missing_ref} not in this run: background-outlier "
                        "reference differs from a full-plate run; flags may differ.")
    fields = qc.flag_background_outliers(fields, roles, cfg["qc"]["bg_outlier"],
                                         reference=fields["role"].isin(ref_roles))
    flag_cols = [f"flag_bg_outlier_{r}" for r in roles] + ["bg_outlier_field"]
    cells = cells.merge(fields[key + flag_cols], on=key, how="left")

    # 8. cell filters
    cells = qc.apply_cell_filters(cells, cfg["qc"])

    # 9. autofluorescence
    bg_cells = cells[(cells["role"] == "background") & cells["passed_filters"]]
    try:
        af, af_table, af_warn = background.estimate_autofluorescence(bg_cells, roles,
                                                                     cfg["autofluorescence"])
    except background.BackgroundError as e:
        print(f"STOPPED: {e}\nAutofluorescence needs both background strains "
              f"({cfg['autofluorescence']['primary']}, {cfg['autofluorescence']['secondary']}) "
              "in the run; include their wells. Nothing written.", file=sys.stderr)
        return 1
    warnings += af_warn
    af_groups = {r: qc.assert_single_exposure_group(bg_cells[f"{r}_exposure_group"],
                                                    f"autofluorescence {r}") for r in roles}
    cells = background.apply_autofluorescence(cells, af, af_groups)

    # 10-11. BFP normalisation (samples only) and final naming
    final = finalize_cells(cells, af)
    final.to_csv(out_dir / "cells.csv", index=False)

    # run log
    per_image = qc.filter_counts(final)
    per_strain = qc.filter_counts(final, by=["well", "strain", "clone", "role"])
    outliers = fields[fields["bg_outlier_field"]]
    if len(outliers):
        warnings.append(f"{len(outliers)} field(s) with abnormal background (see "
                        "background_outliers); excluded from autofluorescence.")
    if failed:
        warnings.append(f"!! {len(failed)} field(s) FAILED and are missing from cells.csv")
    nuc_info = reports[0]["nuclear"]
    if nuc_info.get("nuc_circular"):
        warnings.append(nuc_info["nuc_warning"])
    log = {
        "started": started, "finished": _dt.datetime.now().isoformat(timespec="seconds"),
        "runtime_s": round(time.perf_counter() - t0, 1),
        "command": sys.argv, "nd2_dir": str(Path(a.nd2_dir).resolve()),
        "software_versions": _versions(),
        "code_version": {"git_commit": _git_commit(here),
                         "file_sha256_16": code_fingerprint()},
        "field_hash": fhash, "group": a.group,
        "input_files": {Path(p).name: {"bytes": Path(p).stat().st_size,
                                       "modified": _dt.datetime.fromtimestamp(
                                           Path(p).stat().st_mtime).isoformat(timespec="seconds")}
                        for p in images["image_path"].unique()},
        "config_file": str(a.config.resolve()),
        "config_hash": chash, "config": cfg,
        "sample_sheet": str(sheet_path.resolve()),
        "sample_sheet_sha256": hashlib.sha256(sheet_path.read_bytes()).hexdigest(),
        "dark_offset": dark, "file_mapping_notes": map_notes,
        "files_metadata": {k: m.to_dict() for k, m in metas.items()},
        "n_fields_processed": len(reports), "failed_fields": failed,
        "excluded_fields": excluded,
        "n_objects": int(len(final)), "n_passed_filters": int(final["passed_filters"].sum()),
        "filter_counts_per_image": per_image, "filter_counts_per_strain": per_strain,
        "background_outliers": outliers, "field_backgrounds": fields,
        "autofluorescence": {"applied": af, "comparison": af_table},
        "field_reports": reports, "warnings": warnings,
    }
    (out_dir / "run_log.json").write_text(json.dumps(_jsonable(log), indent=1, default=str),
                                          encoding="utf-8")

    print(f"\n{len(final)} objects, {int(final['passed_filters'].sum())} passed filters, "
          f"{len(failed)} failed fields, {time.perf_counter() - t0:.0f} s")
    print(f"cells.csv and run_log.json written to {out_dir}")
    for w in warnings:
        print("WARNING:", w)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
