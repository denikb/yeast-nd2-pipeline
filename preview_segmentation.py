"""
preview_segmentation.py — run cell segmentation on one field of view and save
a picture of the outlines so you can judge it by eye.

Usage (from yeast_nd2_pipeline, with the .venv python):
    .venv\\Scripts\\python preview_segmentation.py ..\\WellE01_Seq0028.nd2
    .venv\\Scripts\\python preview_segmentation.py ..\\WellE01_Seq0028.nd2 --position 2 --method watershed

Writes  previews/<file>_pos<k>_<method>.png  with three panels:
brightfield + outlines | reporter channel + outlines | label image.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage import segmentation as sksegm  # noqa: E402

from scipy import ndimage as ndi  # noqa: E402

import io_nd2  # noqa: E402
import samples  # noqa: E402
import segment  # noqa: E402


def ndi_sum(img: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Sum of img per label 1..labels.max() (0 for labels with no pixels)."""
    n = int(labels.max())
    if n == 0:
        return np.zeros(0)
    return np.asarray(ndi.sum_labels(img, labels, index=np.arange(1, n + 1)), dtype=float)


def _stretch(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / max(b - a, 1e-9), 0, 1)


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nd2_file", type=Path)
    ap.add_argument("--position", type=int, default=0)
    ap.add_argument("--method", choices=sorted(segment.CELL_METHODS), help="override config")
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    ap.add_argument("--outdir", type=Path, default=here / "previews")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("Y0", "X0", "H", "W"),
                    help="also save a full-resolution crop")
    ap.add_argument("--preview-min-area", type=float, default=15.0,
                    help="µm²; preview summary only (real filter is in qc.py / config)")
    ap.add_argument("--preview-max-area", type=float, default=60.0)
    ap.add_argument("--allow-validation-field", action="store_true",
                    help="look at a held-out validation field anyway (this spoils it for validation)")
    a = ap.parse_args(argv)

    cfg = samples.load_config(a.config)
    if samples.field_set(a.position, cfg) == "validation" and not a.allow_validation_field:
        print(f"position {a.position} is a held-out VALIDATION field (config field_split). "
              f"Preview a tuning field instead: {cfg['field_split']['tuning_positions']}. "
              "Use --allow-validation-field only if you accept that it can no longer "
              "serve as an independent check.", file=sys.stderr)
        return 2
    if a.method:
        cfg["segmentation"]["method"] = a.method
    meta = io_nd2.assign_channel_roles(io_nd2.read_metadata(a.nd2_file), cfg["channel_roles"])
    stack = io_nd2.read_position(a.nd2_file, a.position)
    bf = segment.segmentation_image(stack, meta, cfg)

    t0 = time.perf_counter()
    labels, info = segment.segment_cells(bf, meta.pixel_size_x_um, cfg)
    dt = time.perf_counter() - t0

    areas_um2 = np.bincount(labels.ravel())[1:] * meta.pixel_size_x_um * meta.pixel_size_y_um
    border = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
    print(f"{meta.file_name} pos {a.position}: {info['n_objects']} objects in {dt:.1f} s "
          f"({info['method']})")
    if len(areas_um2):
        q = np.percentile(areas_um2, [5, 25, 50, 75, 95])
        print("  area µm²  p5/p25/median/p75/p95 = " + " / ".join(f"{v:.1f}" for v in q))
        print(f"  touching border: {len(border)}  (flagged later in qc.py, not removed)")
    print("  params:", info)

    # reporter for display: whichever fluorescent channel is brighter here
    reporters = [r for r in ("green", "red") if any(c.role == r for c in meta.channels)]
    rep = max(reporters, key=lambda r: np.percentile(stack[:, meta.channel(r).index], 99.5))
    rep_img = io_nd2.project_z(stack[:, meta.channel(rep).index], cfg["projection"]["measurement"])

    # nuclei, defined in the displayed reporter channel (CIRCULAR — see segment.py)
    nuc_out, ninfo = segment.segment_nuclei(labels, {rep: rep_img}, meta.pixel_size_x_um, cfg)
    nuc, ndf = nuc_out[rep]
    print(f"  nuclei ({ninfo['nuc_method']}, circular={ninfo['nuc_circular']}) in {rep}:")
    # PREVIEW-ONLY numbers: crude background = median of non-cell pixels.
    # The real pipeline uses background.py and qc.py filters instead.
    bg = np.median(rep_img[labels == 0])
    corr = rep_img - bg
    cell_sum = ndi_sum(corr, labels)
    nuc_sum = ndi_sum(corr, nuc)
    ok = ((areas_um2 >= a.preview_min_area) & (areas_um2 <= a.preview_max_area)
          & ~np.isin(np.arange(1, labels.max() + 1), list(border)))
    frac = np.divide(nuc_sum, cell_sum, out=np.full_like(cell_sum, np.nan), where=cell_sum > 0)[ok]
    sel = ndf[ok]
    print(f"    preview set: {ok.sum()} cells ({a.preview_min_area}-{a.preview_max_area} µm², not on border)")
    print(f"    nuclear area µm² median {sel['nuc_area_um2'].median():.2f}   "
          f"contrast (nuc/rest) median {sel['nuc_contrast'].median():.2f}   "
          f"capped {int(sel['flag_nuc_capped'].sum())}  failed {int(sel['flag_nuc_fail'].sum())}")
    print(f"    nuclear fraction (crude bg {bg:.0f}) median {np.nanmedian(frac):.2f}  "
          f"IQR {np.nanpercentile(frac, 25):.2f}-{np.nanpercentile(frac, 75):.2f}   [preview only]")

    edges = sksegm.find_boundaries(labels, mode="inner")
    nuc_edges = sksegm.find_boundaries(nuc, mode="inner")
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.2))
    for k, (img, title) in enumerate([(bf, "brightfield"), (rep_img, f"{rep} channel")]):
        rgb = np.dstack([_stretch(img, 1, 99.5)] * 3)
        rgb[edges] = (1, 0.15, 0.15) if k == 0 else (0, 1, 1)
        if k == 1:
            rgb[nuc_edges] = (1, 0.85, 0)
        ax[k].imshow(rgb)
        ax[k].set_title(f"{title} + cell outlines" + (" + nuclei (yellow)" if k else ""))
    shuffled = np.random.default_rng(0).permutation(labels.max() + 1)
    shuffled[0] = 0
    ax[2].imshow(np.ma.masked_equal(shuffled[labels], 0), cmap="tab20", interpolation="nearest")
    ax[2].set_title(f"{info['n_objects']} labels ({info['method']})")
    for x in ax:
        x.set_axis_off()
    fig.suptitle(f"{meta.file_name}  position {a.position}", fontsize=12)
    fig.tight_layout()
    a.outdir.mkdir(exist_ok=True)
    out = a.outdir / f"{a.nd2_file.stem}_pos{a.position}_{info['method']}.png"
    fig.savefig(out, dpi=110)
    print(f"  preview saved: {out}")

    # ---- cell-id map: full field, large, every cell numbered --------------
    # These are the same cell_id values preview_measure.py prints, as long as
    # both run with the same config on the same file and position.
    n = int(labels.max())
    cnt = np.bincount(labels.ravel(), minlength=n + 1)
    yy, xx = np.indices(labels.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        cy = np.bincount(labels.ravel(), weights=yy.ravel(), minlength=n + 1) / cnt
        cx = np.bincount(labels.ravel(), weights=xx.ravel(), minlength=n + 1) / cnt

    def put_ids(axis, y0=0, x0=0, h=None, w=None, size=7):
        h = h or labels.shape[0]
        w = w or labels.shape[1]
        for cid in range(1, n + 1):
            if cnt[cid] == 0:
                continue
            y, x = cy[cid] - y0, cx[cid] - x0
            if 0 <= y < h and 0 <= x < w:
                axis.text(x, y, str(cid), color="yellow", fontsize=size, ha="center",
                          va="center", fontweight="bold",
                          bbox=dict(boxstyle="round,pad=0.1", fc="black", ec="none", alpha=0.55))

    fig, ax1 = plt.subplots(figsize=(15, 15))
    rgb = np.dstack([_stretch(bf, 1, 99.5)] * 3)
    rgb[edges] = (1, 0.15, 0.15)
    ax1.imshow(rgb)
    put_ids(ax1)
    ax1.set_axis_off()
    ax1.set_title(f"{meta.file_name}  position {a.position}  —  cell_id map "
                  f"({info['n_objects']} objects)", fontsize=13)
    fig.tight_layout()
    idout = a.outdir / f"{a.nd2_file.stem}_pos{a.position}_ids.png"
    fig.savefig(idout, dpi=110)
    plt.close(fig)
    print(f"  cell_id map saved: {idout}")

    if a.crop:
        y0, x0, h, w = a.crop
        sl = (slice(y0, y0 + h), slice(x0, x0 + w))
        fig, ax = plt.subplots(1, 2, figsize=(12, 6.2))
        for k, img in enumerate([bf, rep_img]):
            rgb = np.dstack([_stretch(img[sl], 1, 99.8)] * 3)
            rgb[edges[sl]] = (1, 0.15, 0.15) if k == 0 else (0, 1, 1)
            if k == 1:
                rgb[nuc_edges[sl]] = (1, 0.85, 0)
            ax[k].imshow(rgb, interpolation="nearest")
            put_ids(ax[k], y0, x0, h, w, size=9)
            ax[k].set_axis_off()
        fig.suptitle(f"{meta.file_name} pos {a.position} crop y{y0} x{x0}")
        fig.tight_layout()
        cout = a.outdir / f"{a.nd2_file.stem}_pos{a.position}_crop_y{y0}_x{x0}.png"
        fig.savefig(cout, dpi=110)
        print(f"  crop saved: {cout}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
