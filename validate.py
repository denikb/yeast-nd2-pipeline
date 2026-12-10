"""
validate.py — does the pipeline measure what it claims? Held-out fields only.

Usage (from Desktop\\claude):
    .\\yeast validate.py yeast_nd2_pipeline\\results\\full

Reads <run>/cells.csv, uses ONLY cells from the validation fields (config
validation.field_set; field positions 2-3, never looked at while tuning), and
checks:

1. NUCLEAR-LOCALISATION ORDERING, per reporter channel, on <ch>_nuc_fraction,
   for the pairs in config validation.ordering_pairs:
     REQUIRED   nucleus refs (SEM1, MSN5) > cytoplasm refs (PGK1, ENO2, CDC19)
     REQUIRED   nucleus refs              > plasma-membrane refs (PDR5, SNQ2)
     REPORTED   cytoplasm refs            > plasma-membrane refs
   (the last was made report-only after seeing the held-out result; see config)
   Every strain of `higher` is compared with every strain of `lower`:
   median difference with a bootstrap CI (cells resampled within strain).
     PASS        right order, CI excludes 0
     UNRESOLVED  right order, CI includes 0  (FAIL if require_resolved)
     FAIL        wrong order, or too few cells to judge
     NOT MET     a report-only pair that did not pass (never fails the run)
     MISSING     a reference strain with no usable cells at all (config
                 missing_reference: report); FAIL if nothing at that level
                 could be compared
   If the nuclear mask could not separate these known references, its
   numbers for the Group 3 constructs would mean nothing.

2. BACKGROUND STRAIN NEAR ZERO (BY4741), per fluorescence channel.
   Autofluorescence is RE-ESTIMATED from TUNING fields only and subtracted
   from the validation cells' image-background-corrected means (*_bgonly),
   so the check is not circular. Pass if |median| <= fraction x the median
   signal of the dimmest EXPRESSING sample in that channel. Samples whose
   median is below analysis.expressing_sd x SD of the background strains
   (no signal at all) are listed and left out of that reference.

Any FAIL prints a banner and exits with code 1. The report is also written
to <run>/validation_report.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import background
import samples

REPORTERS = ("green", "red")
CHANNELS = ("bfp", "green", "red")


class ValidationError(RuntimeError):
    pass


def usable(cells: pd.DataFrame, field_set: str, drop_bg_outliers: bool = False) -> pd.DataFrame:
    """Cells of one field set that passed filters. Abnormal-background fields
    are dropped only when asked (background-strain check): for everything else
    the flag only marks the field, as in the pipeline (affects_passed_filters).
    Bright crowded wells are flagged for their haze, which is subtracted locally;
    dropping them would remove the cytoplasm references from the ordering."""
    ok = (cells["field_set"] == field_set) & cells["passed_filters"].astype(bool)
    if drop_bg_outliers and "flag_bg_outlier" in cells:
        ok &= ~cells["flag_bg_outlier"].astype(bool)
    return cells[ok]


def bootstrap_median_diff(a: np.ndarray, b: np.ndarray, n: int, level: float,
                          rng: np.random.Generator) -> tuple[float, float, float]:
    """median(a) - median(b) and its percentile bootstrap CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = float(np.median(a) - np.median(b))
    ia = rng.integers(0, len(a), size=(n, len(a)))
    ib = rng.integers(0, len(b), size=(n, len(b)))
    boot = np.median(a[ia], axis=1) - np.median(b[ib], axis=1)
    lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    return diff, float(lo), float(hi)


def check_ordering(cells: pd.DataFrame, v: dict[str, Any],
                   expected: pd.DataFrame | None = None) -> pd.DataFrame:
    """`cells`: already restricted to usable validation cells. `expected`: all
    objects (any filter state); reference strains listed there but with no
    usable cells then FAIL instead of silently dropping out."""
    rng = np.random.default_rng(v["random_seed"])
    refs = cells[cells["role"].isin(v["ordering_roles"])]
    exp = (expected if expected is not None else cells)
    exp = exp[exp["role"].isin(v["ordering_roles"])]
    rows = []
    for ch in REPORTERS:
        col = f"{ch}_nuc_fraction"
        sub = refs[refs["reporter_channel"] == ch]
        esub = exp[exp["reporter_channel"] == ch]
        def strains(loc):
            return sorted(esub.loc[esub["expected_localisation"] == loc, "strain"].unique())

        for pair in v["ordering_pairs"]:
            hi_loc, lo_loc, req = pair["higher"], pair["lower"], bool(pair["required"])
            hi_s, lo_s = strains(hi_loc), strains(lo_loc)
            if not hi_s or not lo_s:
                rows.append({"channel": ch, "higher": hi_loc, "lower": lo_loc, "required": req,
                             "status": "FAIL", "reason": "no reference strain at one level"})
                continue
            first = len(rows)
            for s_hi in hi_s:
                for s_lo in lo_s:
                    a = sub.loc[sub["strain"] == s_hi, col].dropna().to_numpy()
                    b = sub.loc[sub["strain"] == s_lo, col].dropna().to_numpy()
                    r = {"channel": ch, "higher": f"{s_hi} ({hi_loc})", "required": req,
                         "lower": f"{s_lo} ({lo_loc})", "n_higher": len(a), "n_lower": len(b)}
                    if min(len(a), len(b)) == 0 and v["missing_reference"] == "report":
                        r.update(status="MISSING", reason="no usable cells (empty well?)")
                    elif min(len(a), len(b)) < v["min_cells_per_strain"]:
                        r.update(status="FAIL", reason=f"fewer than {v['min_cells_per_strain']} cells")
                    else:
                        d, lo, hi = bootstrap_median_diff(a, b, v["bootstrap_n"], v["ci_level"], rng)
                        r.update(median_higher=float(np.median(a)), median_lower=float(np.median(b)),
                                 difference=d, ci_low=lo, ci_high=hi)
                        if d <= 0:
                            r.update(status="FAIL", reason="WRONG ORDER")
                        elif lo <= 0:
                            r.update(status="FAIL" if v["require_resolved"] else "UNRESOLVED",
                                     reason="right order but CI includes 0")
                        else:
                            r.update(status="PASS", reason="")
                    if not req and r["status"] not in ("PASS", "MISSING"):
                        r.update(status="NOT MET", reason=r["reason"] + " (reported, not required)")
                    rows.append(r)
            if req and all(x["status"] == "MISSING" for x in rows[first:]):
                rows.append({"channel": ch, "higher": hi_loc, "lower": lo_loc, "required": True,
                             "status": "FAIL",
                             "reason": "no strain at one level has usable cells; nothing compared"})
    return pd.DataFrame(rows)


def tuning_autofluorescence(cells: pd.DataFrame, cfg: dict[str, Any]
                            ) -> tuple[dict[str, float], pd.DataFrame, list[str]]:
    """Autofluorescence from TUNING-field background-strain cells only, on
    image-background-corrected means (the *_bgonly columns)."""
    bg = cells[(cells["field_set"] == cfg["validation"].get("tuning_set", "tuning"))
               & (cells["role"] == "background") & cells["passed_filters"].astype(bool)].copy()
    for ch in CHANNELS:
        bg[f"{ch}_mean"] = bg[f"{ch}_mean_bgonly"]
    return background.estimate_autofluorescence(bg, list(CHANNELS), cfg["autofluorescence"])


def check_near_zero(cells: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict]:
    v = cfg["validation"]
    af, af_table, af_warn = tuning_autofluorescence(cells, cfg)
    val = usable(cells, v["field_set"], drop_bg_outliers=True)
    smp = usable(cells, v["field_set"])
    smp = smp[smp["role"] == "sample"]
    bg = val[val["strain"].isin(cfg["analysis"]["background_strains"])]
    k_sd = cfg["analysis"]["expressing_sd"]
    rows = []
    for strain in [v["near_zero_strain"]] + list(v["also_report_strains"]):
        required = strain == v["near_zero_strain"]
        s = val[val["strain"] == strain]
        for ch in CHANNELS:
            own = smp if ch == "bfp" else smp[smp["reporter_channel"] == ch]
            meds = own.groupby("strain")[f"{ch}_mean"].median()
            sd = float(np.std(bg[f"{ch}_mean"].dropna(), ddof=1)) if len(bg) > 1 else np.nan
            dark = meds[meds < k_sd * sd] if np.isfinite(sd) else meds.iloc[0:0]
            meds = meds.drop(dark.index)
            r = {"strain": strain, "channel": ch, "required": required, "n": len(s),
                 "af_tuning": af[ch], "expressing_threshold": k_sd * sd,
                 "not_expressing_samples": ", ".join(f"{k} ({x:.0f})" for k, x in dark.items())}
            if meds.empty:
                r.update(status="FAIL" if required else "INFO",
                         reason="no expressing sample signal to compare")
            elif len(s) < v["min_cells_per_strain"]:
                r.update(status="FAIL" if required else "INFO",
                         reason=f"fewer than {v['min_cells_per_strain']} cells")
            else:
                med = float(np.median(s[f"{ch}_mean_bgonly"] - af[ch]))
                tol = v["near_zero_fraction_of_dimmest_sample"] * float(meds.min())
                ok = abs(med) <= tol
                r.update(median=med, tolerance=tol, dimmest_sample=str(meds.idxmin()),
                         dimmest_signal=float(meds.min()),
                         status="PASS" if ok else ("FAIL" if required else "INFO"),
                         reason="" if ok else "not near zero")
            rows.append(r)
    return pd.DataFrame(rows), {"af_tuning": af, "comparison": af_table, "warnings": af_warn}


def _fmt(x: Any, nd: int = 3) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    a = ap.parse_args(argv)
    cfg = samples.load_config(a.config)
    v = cfg["validation"]
    cells = pd.read_csv(a.run_dir / "cells.csv", low_memory=False)

    val = usable(cells, v["field_set"])
    if val.empty:
        print(f"!! VALIDATION CANNOT RUN: no usable cells from field set {v['field_set']!r} in "
              f"{a.run_dir / 'cells.csv'} (was the run limited with --positions?)")
        return 1
    print(f"validation fields: {val.groupby(['image_file', 'position_index']).ngroups}, "
          f"usable cells: {len(val)} (of {int((cells['field_set'] == v['field_set']).sum())} objects)")

    order = check_ordering(val, v, expected=cells)
    print("\n1. NUCLEAR-LOCALISATION ORDERING (<ch>_nuc_fraction, medians, "
          f"{v['ci_level']:.0%} bootstrap CI of difference)")
    for _, r in order.iterrows():
        print(f"  [{r['status']:10s}] {r['channel']:5s} {r['higher']:28s} > {r['lower']:30s} "
              f"{_fmt(r.get('median_higher'))} vs {_fmt(r.get('median_lower'))}  "
              f"diff {_fmt(r.get('difference'))} [{_fmt(r.get('ci_low'))}, {_fmt(r.get('ci_high'))}]  "
              f"n {r.get('n_higher', '')}/{r.get('n_lower', '')}  {r.get('reason', '')}")

    nz, af_info = check_near_zero(cells, cfg)
    print("\n2. BACKGROUND STRAIN NEAR ZERO (autofluorescence re-estimated from tuning fields: "
          + ", ".join(f"{k} {x:.1f}" for k, x in af_info["af_tuning"].items()) + ")")
    for w in af_info["warnings"]:
        print("   note:", w)
    for _, r in nz.iterrows():
        print(f"  [{r['status']:10s}] {r['strain']:9s} {r['channel']:5s} median {_fmt(r.get('median'), 1):>7s}"
              f"  tolerance ±{_fmt(r.get('tolerance'), 1)} (10% of {r.get('dimmest_sample', '')} "
              f"{_fmt(r.get('dimmest_signal'), 0)})  n {r['n']}  {r.get('reason', '')}")
    dark = {(r["channel"], r["not_expressing_samples"]) for _, r in nz.iterrows() if r["not_expressing_samples"]}
    for ch, names in sorted(dark):
        print(f"   not expressing in {ch} (median < {cfg['analysis']['expressing_sd']:g} SD of the "
              f"background strains), left out of the tolerance: {names}")

    failed = pd.concat([order[order["status"] == "FAIL"], nz[nz["status"] == "FAIL"]])
    unresolved = order[order["status"] == "UNRESOLVED"]
    not_met = order[order["status"] == "NOT MET"]
    missing = order[order["status"] == "MISSING"]
    missing_strains = sorted(
        {r["higher"].split(" (")[0] for _, r in missing.iterrows() if r["n_higher"] == 0}
        | {r["lower"].split(" (")[0] for _, r in missing.iterrows() if r["n_lower"] == 0})
    report = {"run_dir": str(a.run_dir.resolve()), "config": str(a.config.resolve()),
              "validation_settings": v, "n_usable_cells": int(len(val)),
              "ordering": order.to_dict(orient="records"),
              "near_zero": nz.to_dict(orient="records"),
              "autofluorescence_tuning": {k: (val_.to_dict(orient="records")
                                              if isinstance(val_, pd.DataFrame) else val_)
                                          for k, val_ in af_info.items()},
              "n_failed": int(len(failed)), "n_unresolved": int(len(unresolved)),
              "n_report_only_not_met": int(len(not_met)),
              "missing_reference_strains": missing_strains,
              "passed": bool(failed.empty)}
    (a.run_dir / "validation_report.json").write_text(
        json.dumps(report, indent=1, default=lambda o: None if pd.isna(o) else str(o)),
        encoding="utf-8")

    if not failed.empty:
        print("\n" + "!" * 72)
        print(f"!! VALIDATION FAILED: {len(failed)} check(s). Do NOT interpret nuclear "
              "fractions or\n!! corrected intensities from this run until this is understood.")
        print("!" * 72)
        return 1
    req_order = order[order["required"].astype(bool) & (order["status"] != "MISSING")]
    n_req_missing = int((order["required"].astype(bool) & (order["status"] == "MISSING")).sum())
    print(f"\nVALIDATION PASSED ({len(req_order) + int(nz['required'].sum())} required checks passed"
          + (f", {n_req_missing} could not be run" if n_req_missing else "")
          + (f", {len(unresolved)} unresolved" if len(unresolved) else "") + ")")
    if missing_strains:
        print(f"   !! MISSING reference strain(s), no usable cells: {', '.join(missing_strains)}")
    if len(not_met):
        print(f"   {len(not_met)} report-only pair(s) NOT MET (cytoplasm vs membrane); "
              "see above and validation_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
