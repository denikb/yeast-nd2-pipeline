"""
background.py — the two background corrections, kept separate on purpose.

STEP 1 — image background (per image, per channel, pixel-wise)
  What it removes: camera offset (~100 counts on this Flash4.0) + fluorescence
  of the medium + out-of-focus haze. Estimated from CELL-FREE pixels of the
  same image: every segmented object (cells AND debris) is grown by
  `exclusion_margin_um` so the bright widefield halo around cells is not
  mistaken for background. Two estimators:
    global_median  one number per image
    tiled_median   median per tile, filled where a tile is too crowded,
                   interpolated to a smooth surface — follows uneven
                   illumination across the field (the green channel is
                   visibly darker towards one edge in these images)
  The surface is subtracted from the measurement image before measuring.
  Optional check: background should not be below the camera dark offset
  (Dark-noise.nd2); if it is, the estimate is suspicious and reported.

STEP 2 — autofluorescence (per cell, per channel, from control strains)
  What it removes: the cells' own fluorescence (flavins etc.), which step 1
  cannot see because it is inside cells. Estimated from untagged strains
  (role 'background': BY4741, YDK901-1) AFTER step 1, as the mean of their
  per-cell means, and subtracted from every cell:
     mean_af        = mean - AF
     integrated_af  = integrated - AF * cell_area_px
     nuc_integrated_af = nuc_integrated - AF * nuc_area_px
     nuc_fraction_af   = nuc_integrated_af / integrated_af
  The two controls are compared first. If they disagree (statistically clear
  AND practically large, thresholds in config) they are NOT averaged: the
  primary is used and the disagreement is reported loudly.
  The value is an explicit input (a table), never hard-coded.

Both steps compare intensities across images, so both go through the
exposure guard in qc.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.transform import resize

import qc


class BackgroundError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# STEP 1 — image background
# --------------------------------------------------------------------------- #
def cell_free_mask(object_labels: np.ndarray, pixel_um: float, margin_um: float) -> np.ndarray:
    """True for pixels farther than margin_um from every segmented object."""
    occupied = object_labels > 0
    if not occupied.any():
        return np.ones_like(occupied)
    dist_px = ndi.distance_transform_edt(~occupied)
    return dist_px > margin_um / pixel_um


def _fill_nan_nearest(grid: np.ndarray) -> np.ndarray:
    bad = np.isnan(grid)
    if not bad.any():
        return grid
    idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return grid[tuple(idx)]


def estimate_background(img: np.ndarray, object_labels: np.ndarray, pixel_um: float,
                        c: dict[str, Any], dark_offset: float | None = None
                        ) -> tuple[np.ndarray, dict[str, Any]]:
    """Background surface (same shape as img) and a report dict."""
    free = cell_free_mask(object_labels, pixel_um, c["exclusion_margin_um"])
    free_frac = float(free.mean())
    if not free.any():
        raise BackgroundError("no cell-free pixels left in this image — cannot estimate background")
    info: dict[str, Any] = {"bg_method": c["method"], "bg_free_fraction": round(free_frac, 4),
                            "bg_crowded": free_frac < c["min_free_fraction_image"]}

    if c["method"] == "global_median":
        val = float(np.median(img[free]))
        surface = np.full(img.shape, val)
        info["bg_tiles_filled"] = 0
    elif c["method"] == "tiled_median":
        t = max(8, int(round(c["tile_um"] / pixel_um)))
        h, w = img.shape
        ny, nx = -(-h // t), -(-w // t)
        grid = np.full((ny, nx), np.nan)
        for i in range(ny):
            for j in range(nx):
                sl = (slice(i * t, (i + 1) * t), slice(j * t, (j + 1) * t))
                m = free[sl]
                if m.mean() >= c["min_free_fraction_tile"]:
                    grid[i, j] = np.median(img[sl][m])
        n_filled = int(np.isnan(grid).sum())
        if n_filled == grid.size:
            raise BackgroundError("every tile is too crowded for tiled_median; "
                                  "use global_median or a larger tile_um")
        grid = _fill_nan_nearest(grid)
        surface = resize(grid, img.shape, order=1, mode="edge", anti_aliasing=False,
                         preserve_range=True)
        info.update(bg_tile_px=t, bg_tiles_filled=n_filled, bg_tiles_total=int(grid.size))
    else:
        raise ValueError(f"background.method {c['method']!r} not in ['global_median', 'tiled_median']")

    p5, med, p95 = np.percentile(surface, [5, 50, 95])
    info.update(bg_median=float(med), bg_p5=float(p5), bg_p95=float(p95))
    if dark_offset is not None:
        info["dark_offset"] = float(dark_offset)
        info["bg_below_dark"] = bool(p5 < dark_offset - c["dark_offset_tolerance"])
    return surface, info


def subtract_background(img: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """Float result; negative values are kept (they are noise, and clipping
    them to 0 would bias dim cells upward)."""
    return img.astype(np.float64) - surface


# --------------------------------------------------------------------------- #
# STEP 2 — autofluorescence
# --------------------------------------------------------------------------- #
def _strain_stats(values: np.ndarray) -> dict[str, float]:
    v = values[np.isfinite(values)]
    n = int(v.size)
    if n == 0:
        return {"n": 0, "mean": np.nan, "sd": np.nan, "se": np.nan, "median": np.nan}
    sd = float(v.std(ddof=1)) if n > 1 else np.nan
    return {"n": n, "mean": float(v.mean()), "sd": sd,
            "se": sd / np.sqrt(n) if n > 1 else np.nan, "median": float(np.median(v))}


def estimate_autofluorescence(cells: pd.DataFrame, channels: list[str], c: dict[str, Any]
                              ) -> tuple[dict[str, float], pd.DataFrame, list[str]]:
    """Autofluorescence per channel from background-strain cells.

    `cells` must contain ONLY cells already accepted by QC, with columns
    'strain', '{ch}_mean' and '{ch}_exposure_group' (step-1-corrected means).
    If 'flag_bg_outlier_{ch}' is present, flagged cells are left out of that
    channel's estimate (abnormal field background, see qc.py).
    Returns (af_by_channel, comparison_table, warnings)."""
    prim, sec = c["primary"], c["secondary"]
    all_cells = cells
    af: dict[str, float] = {}
    rows, warnings = [], []
    for ch in channels:
        flag = f"flag_bg_outlier_{ch}"
        n_out = int(all_cells[flag].sum()) if flag in all_cells else 0
        cells = all_cells[~all_cells[flag].astype(bool)] if flag in all_cells else all_cells
        for s in (prim, sec):
            if not (cells["strain"] == s).any():
                raise BackgroundError(f"no accepted cells of background strain {s!r} "
                                      f"in {ch} (after excluding {n_out} bg-outlier cells)")
        if n_out:
            warnings.append(f"{ch}: {n_out} background-strain cells from abnormal-background "
                            "fields left out of the autofluorescence estimate.")
        qc.assert_single_exposure_group(cells[f"{ch}_exposure_group"],
                                        f"autofluorescence controls, {ch} channel")
        a = _strain_stats(cells.loc[cells["strain"] == prim, f"{ch}_mean"].to_numpy(float))
        b = _strain_stats(cells.loc[cells["strain"] == sec, f"{ch}_mean"].to_numpy(float))
        diff = a["mean"] - b["mean"]
        se = np.sqrt(a["se"] ** 2 + b["se"] ** 2)
        denom = abs((a["mean"] + b["mean"]) / 2)
        rel = abs(diff) / denom if denom > 0 else np.inf
        disagree = bool(abs(diff) > c["disagree_z"] * se and rel > c["disagree_relative"])
        if c["combine"] == "mean_if_agree" and not disagree:
            pooled = cells.loc[cells["strain"].isin([prim, sec]), f"{ch}_mean"].to_numpy(float)
            af[ch], used = float(np.nanmean(pooled)), f"pooled {prim}+{sec}"
        elif c["combine"] in ("mean_if_agree", "primary_only"):
            af[ch], used = a["mean"], f"{prim} only"
        else:
            raise ValueError(f"autofluorescence.combine {c['combine']!r} unknown")
        if disagree:
            warnings.append(f"!! AUTOFLUORESCENCE CONTROLS DISAGREE in {ch}: {prim} "
                            f"{a['mean']:.1f} (n={a['n']}) vs {sec} {b['mean']:.1f} (n={b['n']}), "
                            f"diff {diff:+.1f} = {rel:.0%}; NOT averaged, using {prim}.")
        rows.append({"channel": ch, f"{prim}_mean": a["mean"], f"{prim}_sd": a["sd"],
                     f"{prim}_n": a["n"], f"{sec}_mean": b["mean"], f"{sec}_sd": b["sd"],
                     f"{sec}_n": b["n"], "difference": diff, "relative_difference": rel,
                     "z": abs(diff) / se if se > 0 else np.inf, "disagree": disagree,
                     "n_excluded_bg_outlier": n_out,
                     "af_used": af[ch], "af_source": used})
    return af, pd.DataFrame(rows), warnings


def apply_autofluorescence(df: pd.DataFrame, af: dict[str, float],
                           af_exposure_groups: dict[str, str]) -> pd.DataFrame:
    """Add *_af columns (autofluorescence-corrected) for every channel in `af`.
    Refuses if any cell's exposure group differs from the controls'."""
    out = df.copy()
    for ch, val in af.items():
        qc.assert_same_exposure_group(out[f"{ch}_exposure_group"], af_exposure_groups[ch],
                                      f"autofluorescence subtraction, {ch} channel")
        out[f"{ch}_mean_af"] = out[f"{ch}_mean"] - val
        out[f"{ch}_integrated_af"] = out[f"{ch}_integrated"] - val * out["cell_area_px"]
        if f"{ch}_nuc_integrated" in out:
            out[f"{ch}_nuc_integrated_af"] = (out[f"{ch}_nuc_integrated"]
                                              - val * out[f"{ch}_nuc_area_px"])
            tot = out[f"{ch}_integrated_af"]
            out[f"{ch}_nuc_fraction_af"] = np.where(tot > 0, out[f"{ch}_nuc_integrated_af"] / tot,
                                                    np.nan)
    return out
