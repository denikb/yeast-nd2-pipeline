"""
preview_group.py — picture overview of a set of wells: brightfield, the strain's
reporter channel, and TagBFP, one tuning field per well.

Display contrast is FIXED PER CHANNEL across all wells shown (same black and
white point), so brighter-looking really means brighter. Raw counts, no
background correction: a picture for orientation, not a measurement.

Usage (from Desktop\\claude):
    .\\yeast preview_group.py . --group G3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import io_nd2  # noqa: E402
import samples  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nd2_dir", type=Path)
    ap.add_argument("--group", help="show this group's sample wells (from samples.csv)")
    ap.add_argument("--wells", nargs="+", help="show exactly these wells instead")
    ap.add_argument("--position", type=int, default=0)
    ap.add_argument("--crop", type=int, default=800, help="central crop size in px (0 = full field)")
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    ap.add_argument("--out", type=Path, default=here / "previews" / "group_overview.png")
    a = ap.parse_args(argv)

    cfg = samples.load_config(a.config)
    if samples.field_set(a.position, cfg) == "validation":
        print("that is a validation field; choose a tuning position", file=sys.stderr)
        return 2
    sheet_df = samples.load_sample_sheet(here / cfg["sample_sheet"]["path"], cfg)
    if not a.wells:
        if not a.group:
            ap.error(f"give --group (one of {samples.groups(sheet_df)}) or --wells")
        a.wells = samples.group_wells(sheet_df, a.group, cfg, with_controls=False)
    sheet = sheet_df.set_index("well")
    files = {samples.parse_filename(p.name, cfg)["well"]: p
             for p in sorted(a.nd2_dir.glob("*.nd2")) if samples.parse_filename(p.name, cfg)}

    data = []
    for w in a.wells:
        p = files[w]
        meta = io_nd2.assign_channel_roles(io_nd2.read_metadata(p), cfg["channel_roles"])
        st = io_nd2.read_position(p, a.position)
        rep = sheet.loc[w, "reporter_channel"]
        imgs = {r: io_nd2.project_z(st[:, meta.channel(r).index], cfg["projection"]["measurement"])
                for r in ("brightfield", "green", "red", "bfp")}
        if a.crop:
            h, wd = imgs["green"].shape
            y0, x0 = (h - a.crop) // 2, (wd - a.crop) // 2
            imgs = {k: v[y0:y0 + a.crop, x0:x0 + a.crop] for k, v in imgs.items()}
        data.append((w, sheet.loc[w], rep, imgs, meta))

    # one fixed display range per channel across all wells
    rng = {}
    for ch in ("green", "red", "bfp"):
        vals = np.concatenate([d[3][ch].ravel() for d in data])
        rng[ch] = (np.percentile(vals, 1), np.percentile(vals, 99.9))

    cols = ["brightfield", "reporter", "bfp"]
    fig, ax = plt.subplots(len(data), 3, figsize=(10.5, 3.6 * len(data)))
    ax = np.atleast_2d(ax)
    cmap = {"green": "Greens_r", "red": "Reds_r", "bfp": "Blues_r"}
    for i, (w, info, rep, imgs, meta) in enumerate(data):
        bf = imgs["brightfield"]
        lo, hi = np.percentile(bf, [1, 99.5])
        ax[i, 0].imshow(bf, cmap="gray", vmin=lo, vmax=hi)
        ax[i, 0].set_title(f"{w}  {info['strain']}\n{info['promoter']} · {rep} · clone {info['clone']}",
                           fontsize=10, loc="left")
        for j, ch in ((1, rep), (2, "bfp")):
            lo, hi = rng[ch]
            ax[i, j].imshow(imgs[ch], cmap="gray", vmin=lo, vmax=hi)
            exp = meta.channel(ch).exposure_ms
            ax[i, j].set_title(f"{ch} ({exp:g} ms)  display {lo:.0f}–{hi:.0f}", fontsize=9)
        for x in ax[i]:
            x.set_axis_off()
    fig.suptitle(f"Field {a.position}, central {a.crop}×{a.crop} px "
                 f"({a.crop * data[0][4].pixel_size_x_um:.0f} µm).  Same contrast per channel "
                 "across wells — raw counts", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    a.out.parent.mkdir(exist_ok=True)
    fig.savefig(a.out, dpi=90)
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
