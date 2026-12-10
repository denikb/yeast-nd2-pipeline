"""
measure.py — per-cell numbers from label images.

Pure functions: no file reading, no background logic, no filtering.
Whatever images are passed in get measured as-is. The pipeline passes
background-corrected images (background.py); this module neither knows nor
cares, which is what keeps it testable by hand.

Definitions (per cell, per channel):
  area_px            number of pixels in the cell mask
  integrated         SUM of pixel values over the mask (total fluorescence)
  mean               integrated / area_px
  nuc_integrated     SUM over the nuclear mask (defined in that same channel, see segment.py)
  nuc_fraction       nuc_integrated / integrated   (NaN if integrated <= 0)
  n_sat_px           pixels in the mask at or above the camera maximum in ANY z-plane
                     of the RAW data (saturation is a property of the raw
                     acquisition, not of a projection or a corrected image)

On mean vs integrated: `mean` depends on cell size and on how the protein is
distributed, so it is not comparable between nuclear-concentrated constructs
and diffuse cytoplasmic ladder strains. The intensity-ladder comparison uses
`integrated` (total fluorescence per cell) only. Both are always written.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class BFPNormalisationError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def label_sums(img: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    """Sum of img per label 1..n (index 0 of the result = label 1)."""
    return np.bincount(labels.ravel(), weights=img.ravel().astype(np.float64),
                       minlength=n + 1)[1:n + 1]


def label_counts(labels: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(labels.ravel(), minlength=n + 1)[1:n + 1]


def touches_border(labels: np.ndarray, n: int) -> np.ndarray:
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    out = np.zeros(n, dtype=bool)
    ids = np.unique(edge)
    ids = ids[(ids > 0) & (ids <= n)]
    out[ids - 1] = True
    return out


def saturation_mask(stack_zyx: np.ndarray, saturation_value: int) -> np.ndarray:
    """True where ANY z-plane of the raw data is at/above the camera maximum."""
    if stack_zyx.ndim != 3:
        raise ValueError(f"saturation_mask expects (Z, Y, X), got {stack_zyx.shape}")
    return (stack_zyx >= saturation_value).any(axis=0)


# --------------------------------------------------------------------------- #
# Per-field measurement
# --------------------------------------------------------------------------- #
def measure_field(cell_labels: np.ndarray,
                  images: dict[str, np.ndarray],
                  nuc_labels: dict[str, np.ndarray],
                  saturated: dict[str, np.ndarray],
                  pixel_um: float) -> pd.DataFrame:
    """One row per cell present in cell_labels.

    images      {role: 2-D image to measure}, e.g. bfp/green/red
    nuc_labels  {channel: nuclear label image with the SAME ids as cell_labels}
    saturated   {role: 2-D bool mask of saturated raw pixels}
    """
    n = int(cell_labels.max())
    area = label_counts(cell_labels, n)
    present = area > 0
    ids = np.arange(1, n + 1)
    yy, xx = np.indices(cell_labels.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        cy = label_sums(yy, cell_labels, n) / area
        cx = label_sums(xx, cell_labels, n) / area
    cols: dict[str, Any] = {
        "cell_id": ids, "cell_area_px": area, "cell_area_um2": area * pixel_um ** 2,
        "centroid_y": cy, "centroid_x": cx, "touches_border": touches_border(cell_labels, n)}

    for role, img in images.items():
        if img.shape != cell_labels.shape:
            raise ValueError(f"{role} image shape {img.shape} != labels {cell_labels.shape}")
        integ = label_sums(img, cell_labels, n)
        cols[f"{role}_integrated"] = integ
        with np.errstate(invalid="ignore", divide="ignore"):
            cols[f"{role}_mean"] = integ / area
        if role in saturated:
            cols[f"{role}_n_sat_px"] = label_counts(np.where(saturated[role], cell_labels, 0), n)

    for ch, nuc in nuc_labels.items():
        if ch not in images:
            raise ValueError(f"nuclear mask given for {ch!r} but no {ch!r} image to measure")
        outside = (nuc > 0) & (nuc != cell_labels)
        if outside.any():
            raise ValueError(f"{ch} nuclear mask has {int(outside.sum())} pixels outside "
                             "their own cell — nuclear ids must match cell ids")
        n_area = label_counts(nuc, n)
        n_int = label_sums(images[ch], nuc, n)
        cell_int = cols[f"{ch}_integrated"]
        cols[f"{ch}_nuc_area_px"] = n_area
        cols[f"{ch}_nuc_area_um2"] = n_area * pixel_um ** 2
        cols[f"{ch}_nuc_integrated"] = n_int
        with np.errstate(invalid="ignore", divide="ignore"):
            cols[f"{ch}_nuc_mean"] = np.where(n_area > 0, n_int / n_area, np.nan)
            cols[f"{ch}_nuc_fraction"] = np.where(cell_int > 0, n_int / cell_int, np.nan)

    return pd.DataFrame(cols)[present].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# TagBFP normalisation
# --------------------------------------------------------------------------- #
def bfp_normalise(df: pd.DataFrame, role: str,
                  channels: tuple[str, ...] = ("green", "red")) -> pd.DataFrame:
    """Add {ch}_bfp_ratio = {ch}_mean / bfp_mean for every cell.

    REFUSES unless role == 'sample': only the Group 3 constructs carry TagBFP.
    The controls (ladder, localisation references, backgrounds) have no BFP,
    so a ratio for them would divide by autofluorescence and be meaningless —
    BFP-normalised values may only be compared WITHIN the sample set.
    Pass background- and autofluorescence-corrected means.
    Cells with bfp_mean <= 0 get NaN (no usable reference signal)."""
    if role != "sample":
        raise BFPNormalisationError(
            f"BFP normalisation refused for role {role!r}: only role 'sample' carries TagBFP.")
    out = df.copy()
    bfp = out["bfp_mean"].to_numpy(dtype=float)
    for ch in channels:
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"{ch}_bfp_ratio"] = np.where(bfp > 0, out[f"{ch}_mean"] / bfp, np.nan)
    return out
