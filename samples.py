"""
samples.py — the sample sheet, and mapping ND2 files (and the fields of view
inside them) to wells.

Responsibilities
  * load samples.csv and refuse it if it is malformed (unknown role, duplicate
    well, a `sample` without a clone, a well/row/col mismatch, ...),
  * parse each ND2 filename into (row, col, seq) using the regex from config,
  * cross-check the field-of-view names stored INSIDE each file against the
    filename's well, and stop on any disagreement,
  * produce an "image table": one row per (file, field of view) with every
    sample-sheet column attached. All later modules iterate over this table,
    and its columns are carried into the per-cell CSV.

Nothing here reads pixels. Nothing about the plate is hard-coded: the layout is
samples.csv, the naming rule is config.yaml.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

import io_nd2

SHEET_COLUMNS = ["well", "row", "col", "strain", "group", "promoter", "reporter_channel",
                 "fluorophore", "construct", "clone", "role", "expected_localisation"]


class SampleSheetError(ValueError):
    pass


class FileMappingError(ValueError):
    pass


def well_id(row: str, col: int | str) -> str:
    """Canonical well id: row letter + column without leading zeros ('E01' → 'E1')."""
    return f"{str(row).strip().upper()}{int(col)}"


# --------------------------------------------------------------------------- #
# Sample sheet
# --------------------------------------------------------------------------- #
def load_sample_sheet(path: str | Path, cfg: dict[str, Any]) -> pd.DataFrame:
    sc = cfg["sample_sheet"]
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in SHEET_COLUMNS if c not in df.columns]
    if missing:
        raise SampleSheetError(f"{path}: missing columns {missing}")
    df = df.apply(lambda s: s.str.strip())

    problems: list[str] = []
    for i, r in df.iterrows():
        line = i + 2  # header is line 1
        try:
            canon = well_id(r["row"], r["col"])
        except ValueError:
            problems.append(f"line {line}: bad row/col {r['row']!r}/{r['col']!r}")
            continue
        if well_id(r["well"][0], r["well"][1:]) != canon:
            problems.append(f"line {line}: well {r['well']!r} != row+col {canon!r}")
        if r["role"] not in sc["roles"]:
            problems.append(f"line {line}: role {r['role']!r} not in {sc['roles']}")
        if r["role"] == "other":
            continue
        if not r["strain"]:
            problems.append(f"line {line}: role {r['role']!r} but no strain")
        if r["reporter_channel"] not in sc["reporter_channels"]:
            problems.append(f"line {line}: reporter_channel {r['reporter_channel']!r} "
                            f"not in {sc['reporter_channels']}")
        if r["expected_localisation"] not in sc["localisations"]:
            problems.append(f"line {line}: expected_localisation "
                            f"{r['expected_localisation']!r} not in {sc['localisations']}")
        if r["role"] == "sample":
            for col in ("clone", "group", "promoter", "construct"):
                if not r[col]:
                    problems.append(f"line {line}: role 'sample' needs a {col}")
        if r["role"] == "background" and r["reporter_channel"] != "none":
            problems.append(f"line {line}: background strain must have reporter_channel 'none'")
        if r["role"] != "background" and r["reporter_channel"] == "none":
            problems.append(f"line {line}: role {r['role']!r} needs a reporter channel")

    df["well"] = [well_id(r, c) if r and c else w for w, r, c in zip(df["well"], df["row"], df["col"])]
    dups = df["well"][df["well"].duplicated()].tolist()
    if dups:
        problems.append(f"duplicate wells: {sorted(set(dups))}")
    # one spelling per group: 'G5', 'g5', 'Group 5' would silently become three teams
    spellings: dict[str, set[str]] = {}
    for g in df.loc[df["role"] == "sample", "group"]:
        spellings.setdefault(_group_key(g), set()).add(g)
    for key, names in spellings.items():
        if len(names) > 1:
            problems.append(f"group written in different ways: {sorted(names)} — use one spelling")
    if problems:
        raise SampleSheetError(f"{path}: sample sheet invalid:\n  " + "\n  ".join(problems))
    return df


def _group_key(name: str) -> str:
    k = re.sub(r"[^a-z0-9]", "", name.lower())
    return re.sub(r"^(group|grp|g)(?=\d)", "", k)


def control_roles(cfg: dict[str, Any]) -> list[str]:
    """Roles shared by every group on the plate (everything except sample/other)."""
    return [r for r in cfg["sample_sheet"]["roles"] if r not in ("sample", "other")]


def groups(sheet: pd.DataFrame) -> list[str]:
    return sorted(sheet.loc[sheet["role"] == "sample", "group"].unique())


def group_wells(sheet: pd.DataFrame, group: str, cfg: dict[str, Any],
                with_controls: bool = True) -> list[str]:
    """Sample wells of one group (+ the shared control wells). Refuses unknown groups."""
    known = groups(sheet)
    if group not in known:
        raise SampleSheetError(f"group {group!r} has no sample wells in the sheet; known: {known}")
    sel = (sheet["role"] == "sample") & (sheet["group"] == group)
    if with_controls:
        sel |= sheet["role"].isin(control_roles(cfg))
    return sheet.loc[sel, "well"].tolist()


# --------------------------------------------------------------------------- #
# Files → wells
# --------------------------------------------------------------------------- #
def parse_filename(name: str, cfg: dict[str, Any]) -> dict[str, Any] | None:
    m = re.match(cfg["files"]["filename_regex"], name)
    if not m:
        return None
    return {"well": well_id(m["row"], m["col"]), "seq": int(m["seq"])}


def parse_position_name(name: str | None, cfg: dict[str, Any]) -> dict[str, Any] | None:
    if not name:
        return None
    m = re.match(cfg["files"]["position_name_regex"], name)
    if not m:
        return None
    return {"well": well_id(m["row"], m["col"]), "pos": int(m["pos"])}


def map_files(nd2_dir: str | Path, sheet: pd.DataFrame, cfg: dict[str, Any],
              read_meta=io_nd2.read_metadata) -> tuple[pd.DataFrame, list[str]]:
    """Return (image_table, notes). image_table has one row per field of view.
    Raises FileMappingError on anything that could mis-assign an image.
    `read_meta` is injectable so tests can run without real ND2 files."""
    nd2_dir = Path(nd2_dir)
    fc = cfg["files"]
    ignore = set(fc.get("ignore", []))
    files = sorted(p for p in nd2_dir.iterdir() if p.suffix.lower() == ".nd2")
    if not files:
        raise FileMappingError(f"no .nd2 files in {nd2_dir}")

    sheet_by_well = sheet.set_index("well")
    problems, notes, rows = [], [], []
    seen_wells: set[str] = set()
    for p in files:
        if p.name in ignore:
            notes.append(f"ignored (config files.ignore): {p.name}")
            continue
        parsed = parse_filename(p.name, cfg)
        if parsed is None:
            problems.append(f"{p.name}: does not match files.filename_regex and is not ignored")
            continue
        well = parsed["well"]
        if well not in sheet_by_well.index:
            problems.append(f"{p.name}: well {well} is not in the sample sheet")
            continue
        seen_wells.add(well)
        meta = read_meta(p)
        for pos_idx, pos_name in enumerate(meta.position_names):
            pp = parse_position_name(pos_name, cfg)
            if pos_name and pp is None:
                problems.append(f"{p.name}: field name {pos_name!r} does not match "
                                "files.position_name_regex")
            elif pp is not None and pp["well"] != well:
                problems.append(f"{p.name}: field {pos_idx} is named {pos_name!r} "
                                f"(well {pp['well']}) but the filename says {well}")
            elif pp is None:
                notes.append(f"{p.name}: field {pos_idx} has no stored name; "
                             "well taken from filename only")
            rows.append({"image_file": p.name, "image_path": str(p.resolve()),
                         "well": well, "seq": parsed["seq"],
                         "position_index": pos_idx, "position_name": pos_name,
                         "acquisition_timestamp": meta.acquisition_timestamp,
                         "n_positions_in_file": meta.n_positions})
        if meta.n_positions != len(meta.position_names):
            problems.append(f"{p.name}: {meta.n_positions} positions but "
                            f"{len(meta.position_names)} names")

    needed = set(sheet.loc[sheet["role"] != "other", "well"])
    for w in sorted(needed - seen_wells):
        problems.append(f"well {w} ({sheet_by_well.loc[w, 'strain']}) is in the sample "
                        "sheet but has no ND2 file")
    if problems:
        raise FileMappingError("file → well mapping failed:\n  " + "\n  ".join(problems))

    img = pd.DataFrame(rows).merge(sheet, on="well", how="left", validate="many_to_one")
    img["field_set"] = [field_set(p, cfg) for p in img["position_index"]]
    return img, notes


def field_set(position_index: int, cfg: dict[str, Any]) -> str:
    """'tuning', 'validation' or 'unassigned' per config field_split."""
    fs = cfg["field_split"]
    if position_index in fs["validation_positions"]:
        return "validation"
    if position_index in fs["tuning_positions"]:
        return "tuning"
    return "unassigned"


def load_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# CLI: check the mapping on a real folder
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Validate samples.csv and map ND2 files to wells.")
    ap.add_argument("nd2_dir", type=Path)
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    ap.add_argument("--sheet", type=Path, default=None)
    ap.add_argument("--out", type=Path, help="write the image table CSV here")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    sheet_path = a.sheet or (a.config.parent / cfg["sample_sheet"]["path"])
    sheet = load_sample_sheet(sheet_path, cfg)
    print(f"sample sheet OK: {len(sheet)} wells; roles: "
          f"{sheet['role'].value_counts().to_dict()}")

    img, notes = map_files(a.nd2_dir, sheet, cfg)
    for n in notes:
        print("  note:", n)
    used = img[img["role"] != "other"]
    print(f"\n{len(img)} fields of view in {img['image_file'].nunique()} files; "
          f"{len(used)} fields in {used['well'].nunique()} analysed wells\n")
    summary = (used.groupby(["role", "well", "strain"], sort=False)
                   .agg(fields=("position_index", "size"), file=("image_file", "first"))
                   .reset_index())
    print(summary.to_string(index=False))
    if a.out:
        img.to_csv(a.out, index=False)
        print(f"\nimage table written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
