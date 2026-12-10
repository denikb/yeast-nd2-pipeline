"""
preview_measure.py — run segmentation + nuclei + measurement on ONE field and
print the per-cell table. For checking measure.py on real data.

NOT background-corrected yet (that is background.py, next): values here are
raw camera counts including the ~100-count camera offset.

Usage:
    .venv\\Scripts\\python preview_measure.py ..\\WellE01_Seq0028.nd2
    .venv\\Scripts\\python preview_measure.py ..\\WellE01_Seq0028.nd2 --position 1 --csv e01_pos1.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

import io_nd2
import measure
import samples
import segment


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nd2_file", type=Path)
    ap.add_argument("--position", type=int, default=0)
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    ap.add_argument("--csv", type=Path, help="write the per-cell table here")
    ap.add_argument("--allow-validation-field", action="store_true")
    a = ap.parse_args(argv)

    cfg = samples.load_config(a.config)
    if samples.field_set(a.position, cfg) == "validation" and not a.allow_validation_field:
        print(f"position {a.position} is a held-out validation field; use "
              f"{cfg['field_split']['tuning_positions']}", file=sys.stderr)
        return 2

    meta = io_nd2.assign_channel_roles(io_nd2.read_metadata(a.nd2_file), cfg["channel_roles"])
    stack = io_nd2.read_position(a.nd2_file, a.position)
    px = meta.pixel_size_x_um
    cells, _ = segment.segment_cells(segment.segmentation_image(stack, meta, cfg), px, cfg)

    roles = [r for r in ("bfp", "green", "red") if any(c.role == r for c in meta.channels)]
    proj = cfg["projection"]["measurement"]
    images = {r: io_nd2.project_z(stack[:, meta.channel(r).index], proj) for r in roles}
    sat = {r: measure.saturation_mask(stack[:, meta.channel(r).index],
                                      meta.channel(r).saturation_value) for r in roles}
    reporters = {ch: images[ch] for ch in ("green", "red") if ch in images}
    nuc_out, ninfo = segment.segment_nuclei(cells, reporters, px, cfg)
    df = measure.measure_field(cells, images, {ch: v[0] for ch, v in nuc_out.items()}, sat, px)

    print(f"{meta.file_name} pos {a.position}: {len(df)} cells   "
          f"nuclear method {ninfo['nuc_method']} (circular={ninfo['nuc_circular']})")
    print("RAW counts, not background-corrected.\n")
    show = ["cell_id", "cell_area_um2", "touches_border", "bfp_mean", "green_mean",
            "green_integrated", "green_nuc_area_um2", "green_nuc_fraction", "green_n_sat_px",
            "red_mean", "red_nuc_fraction", "red_n_sat_px"]
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.2f}".format):
        print(df[[c for c in show if c in df]].head(12).to_string(index=False))
        print("\nmedians over all cells:")
        print(df.drop(columns=["cell_id", "centroid_y", "centroid_x"]).median(numeric_only=True)
                .to_string())
    print(f"\ncells with any saturated pixel: "
          + ", ".join(f"{r} {int((df[f'{r}_n_sat_px'] > 0).sum())}" for r in roles))
    if a.csv:
        df.to_csv(a.csv, index=False)
        print(f"table written to {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
