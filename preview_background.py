"""
preview_background.py — run real fields through image-background correction,
estimate autofluorescence from the background strains, and show its effect.

Uses TUNING fields only (config field_split). Cell filters and field
background outliers come from qc.py; outliers are judged against the fields
shown here only (the full run compares against all fields).

Usage (from Desktop\\claude):
    .\\yeast preview_background.py .
    .\\yeast preview_background.py . --wells H3 H4 E1 --positions 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import background
import io_nd2
import qc
import run_pipeline
import samples


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nd2_dir", type=Path)
    ap.add_argument("--group", help="add this group's sample wells to the background strains")
    ap.add_argument("--wells", nargs="+", help="exactly these wells (default: background strains)")
    ap.add_argument("--positions", nargs="+", type=int, default=None)
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    a = ap.parse_args(argv)

    cfg = samples.load_config(a.config)
    tuning = cfg["field_split"]["tuning_positions"]
    positions = a.positions if a.positions is not None else tuning
    bad = [p for p in positions if p not in tuning]
    if bad:
        print(f"positions {bad} are not tuning fields {tuning}; refusing.", file=sys.stderr)
        return 2

    sheet = samples.load_sample_sheet(here / cfg["sample_sheet"]["path"], cfg)
    if not a.wells:
        a.wells = sheet.loc[sheet["role"] == "background", "well"].tolist()
        if a.group:
            a.wells += samples.group_wells(sheet, a.group, cfg, with_controls=False)
    img, _ = samples.map_files(a.nd2_dir, sheet, cfg)
    img = img[img["well"].isin(a.wells) & img["position_index"].isin(positions)]
    dark = run_pipeline.load_dark_offset(a.nd2_dir, cfg)
    print(f"dark-frame offset: {dark:.1f} counts" if dark is not None else "no dark frame")

    tables, metas = [], {}
    print("\nIMAGE BACKGROUND (step 1), per field and channel:")
    print(f"  {'file':22s} pos {'ch':5s} {'bg median':>9s} {'p5-p95':>13s} {'free':>5s} "
          f"{'tiles filled':>12s}  flags")
    for _, row in img.iterrows():
        p = Path(row["image_path"])
        if p.name not in metas:
            metas[p.name] = io_nd2.assign_channel_roles(io_nd2.read_metadata(p), cfg["channel_roles"])
        df, rep = run_pipeline.process_field(p, int(row["position_index"]), metas[p.name], cfg, dark)
        for ch, b in rep["background"].items():
            flags = [k for k in ("bg_crowded", "bg_below_dark") if b.get(k)]
            print(f"  {p.name:22s} {row['position_index']:3d} {ch:5s} {b['bg_median']:9.1f} "
                  f"{b['bg_p5']:6.0f}-{b['bg_p95']:<6.0f} {b['bg_free_fraction']:5.2f} "
                  f"{b['bg_tiles_filled']:5d}/{b['bg_tiles_total']:<6d}  {' '.join(flags)}")
        for col in ("well", "strain", "role", "reporter_channel"):
            df[col] = row[col]
        tables.append(df)
    cells = pd.concat(tables, ignore_index=True)
    roles = [r for r in run_pipeline.FLUORESCENCE_ROLES if f"{r}_mean" in cells]

    # field-level background outliers (qc.py)
    key = ["image_file", "position_index"]
    fields = cells.groupby(key, sort=False).first().reset_index()[
        key + ["well", "strain"] + [f"{r}_bg_median" for r in roles]
        + [f"{r}_exposure_group" for r in roles]]
    fields = qc.flag_background_outliers(fields, roles, cfg["qc"]["bg_outlier"])
    print("\nFIELD BACKGROUND OUTLIERS (robust z vs all fields shown; flagged if "
          f"|z|>{cfg['qc']['bg_outlier']['robust_z']} and "
          f"|deviation|>{cfg['qc']['bg_outlier']['min_relative_deviation']:.0%}):")
    any_flag = False
    for _, f in fields.iterrows():
        for r in roles:
            if f[f"flag_bg_outlier_{r}"]:
                any_flag = True
                print(f"  {f['image_file']:22s} pos {f['position_index']} {f['strain']:10s} {r:5s} "
                      f"bg {f[f'{r}_bg_median']:7.1f}  z {f[f'{r}_bg_robust_z']:+7.1f}  "
                      f"{f[f'{r}_bg_rel_dev']:+.0%}")
    if not any_flag:
        print("  none")
    flag_cols = [f"flag_bg_outlier_{r}" for r in roles]
    cells = cells.merge(fields[key + flag_cols], on=key, how="left")

    cells = qc.apply_cell_filters(cells, cfg["qc"])
    print("\nCELL FILTERS (qc.py), counted separately per field:")
    with pd.option_context("display.width", 200):
        print(qc.filter_counts(cells).to_string(index=False))
    acc = cells[cells["passed_filters"]]

    bgcells = acc[acc["role"] == "background"]
    if bgcells["strain"].nunique() < 2:
        print("need both background strains in --wells for autofluorescence")
        return 0
    af, table, warns = background.estimate_autofluorescence(bgcells, roles, cfg["autofluorescence"])
    print("\nAUTOFLUORESCENCE (step 2): per-cell mean after step 1, background strains")
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(table.to_string(index=False))
    for w in warns:
        print(w)

    groups = {r: bgcells[f"{r}_exposure_group"].iloc[0] for r in roles}
    corr = background.apply_autofluorescence(acc, af, groups)
    print("\nEFFECT on each strain's OWN reporter channel (medians over accepted cells):")
    print(f"  {'well':4s} {'strain':10s} {'ch':5s} {'n':>4s} {'mean':>8s} {'mean_af':>8s} "
          f"{'nuc_frac':>8s} {'nuc_frac_af':>11s} {'bfp_mean_af':>11s}")
    for (well, strain, rc), g in corr.groupby(["well", "strain", "reporter_channel"], sort=False):
        for ch in ([rc] if rc in ("green", "red") else ["green", "red"]):
            print(f"  {well:4s} {strain:10s} {ch:5s} {len(g):4d} {g[f'{ch}_mean'].median():8.1f} "
                  f"{g[f'{ch}_mean_af'].median():8.1f} {g[f'{ch}_nuc_fraction'].median():8.2f} "
                  f"{g[f'{ch}_nuc_fraction_af'].median():11.2f} {g['bfp_mean_af'].median():11.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
