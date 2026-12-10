"""
segment.py — finding cells (and, once the method is decided, nuclei).

Cell segmentation
  * Input: the BRIGHTFIELD channel of one field of view, z-projected with the
    method in config `projection.segmentation`. Fluorescence is never used to
    find cells, so a dim or absent reporter (BY4741, weak clones) cannot make
    cells disappear from the table — they are found exactly like bright ones.
  * Default: Cellpose `cyto3` (Cellpose 3.x; 4.x removed this model).
    The diameter is set in µm in config and converted to pixels with the
    file's own calibrated pixel size, so a different objective cannot silently
    change the expected cell size.
  * Fallback (`segmentation.method: watershed`): classical, no neural net.
    Yeast in brightfield are textured objects on a flat background, so we
    threshold local standard deviation, fill the outlines, and split touching
    cells with a distance-transform watershed. Cruder than Cellpose; use it
    to cross-check, or if Cellpose is unavailable.
  * Output: integer label image, 0 = background, 1..N = cells, plus a dict of
    the exact parameters used (goes into the run log).
  * No filtering happens here. Border-touching, wrong-size and saturated cells
    are FLAGGED later in qc.py, never dropped in this module (the one
    exception is the watershed's sub-µm speck removal, which is config).

Nuclear segmentation — see the NUCLEAR SEGMENTATION section at the bottom.
"""

from __future__ import annotations

import importlib.metadata as _md
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, morphology, segmentation

import io_nd2

_MODEL_CACHE: dict[tuple[str, bool], Any] = {}


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def segmentation_image(stack_zcyx: np.ndarray, meta: io_nd2.ND2Metadata,
                       cfg: dict[str, Any]) -> np.ndarray:
    """Brightfield channel of one field, projected per config."""
    bf = meta.channel("brightfield").index
    return io_nd2.project_z(stack_zcyx[:, bf], cfg["projection"]["segmentation"])


def um_to_px(value_um: float, pixel_um: float) -> float:
    if not pixel_um or pixel_um <= 0:
        raise ValueError("pixel size unknown/zero — cannot convert µm to pixels")
    return value_um / pixel_um


def _relabel(labels: np.ndarray) -> np.ndarray:
    out, _, _ = segmentation.relabel_sequential(labels.astype(np.int32))
    return out


# --------------------------------------------------------------------------- #
# Cellpose
# --------------------------------------------------------------------------- #
def _cellpose_model(name: str, gpu: bool):
    key = (name, gpu)
    if key not in _MODEL_CACHE:
        from cellpose import models  # imported lazily: heavy, and not needed for watershed
        version = _md.version("cellpose")
        if int(version.split(".")[0]) >= 4 and name != "cpsam":
            raise RuntimeError(
                f"cellpose {version} has no {name!r} model (4.x ships only 'cpsam'). "
                "Use the pipeline's .venv (cellpose 3.x, see requirements.txt).")
        _MODEL_CACHE[key] = models.CellposeModel(gpu=gpu, model_type=name)
    return _MODEL_CACHE[key]


def _segment_cellpose(img: np.ndarray, pixel_um: float, c: dict[str, Any]
                      ) -> tuple[np.ndarray, dict[str, Any]]:
    diam_px = um_to_px(c["diameter_um"], pixel_um)
    model = _cellpose_model(c["model"], bool(c["use_gpu"]))
    lo, hi = c["normalize_percentiles"]
    masks, _flows, _styles = model.eval(
        img.astype(np.float32), diameter=diam_px, channels=[0, 0],
        flow_threshold=c["flow_threshold"], cellprob_threshold=c["cellprob_threshold"],
        normalize={"percentile": [lo, hi]})
    info = {"method": "cellpose", "cellpose_version": _md.version("cellpose"),
            "model": c["model"], "diameter_um": c["diameter_um"],
            "diameter_px": round(diam_px, 2), "flow_threshold": c["flow_threshold"],
            "cellprob_threshold": c["cellprob_threshold"],
            "normalize_percentiles": [lo, hi], "gpu": bool(c["use_gpu"])}
    return _relabel(masks), info


# --------------------------------------------------------------------------- #
# Classical watershed fallback
# --------------------------------------------------------------------------- #
def _segment_watershed(img: np.ndarray, pixel_um: float, c: dict[str, Any]
                       ) -> tuple[np.ndarray, dict[str, Any]]:
    px = lambda um: um_to_px(um, pixel_um)  # noqa: E731
    sm = filters.gaussian(img.astype(np.float64), sigma=px(c["smoothing_sigma_um"]))
    # local standard deviation = texture; flat background ~0, cell walls high
    w = max(3, int(round(px(c["texture_window_um"]))) | 1)
    mean = ndi.uniform_filter(sm, w)
    sq = ndi.uniform_filter(sm * sm, w)
    texture = np.sqrt(np.clip(sq - mean * mean, 0, None))
    fg = texture > filters.threshold_otsu(texture)
    close_r = max(1, int(round(px(c["closing_radius_um"]))))
    fg = ndi.binary_closing(fg, structure=morphology.disk(close_r), border_value=0)
    fg = ndi.binary_fill_holes(fg)
    # The w-wide texture window "sees" a cell from w//2 px outside its edge,
    # so the mask is too large by w//2; shrink it back by exactly that.
    if w // 2 >= 1:
        fg = ndi.binary_erosion(fg, structure=morphology.disk(w // 2))
    # drop specks below min_fragment_area_um2
    lab, _ = ndi.label(fg)
    sizes = np.bincount(lab.ravel())
    min_area_px = c["min_fragment_area_um2"] / (pixel_um ** 2)
    keep = sizes >= min_area_px
    keep[0] = False
    fg = keep[lab]

    dist = ndi.distance_transform_edt(fg)
    min_d = max(1, int(round(px(c["min_seed_distance_um"]))))
    peaks = feature.peak_local_max(dist, min_distance=min_d, labels=ndi.label(fg)[0],
                                   exclude_border=False)
    markers = np.zeros(img.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = segmentation.watershed(-dist, markers, mask=fg)
    info = {"method": "watershed", "skimage_version": _md.version("scikit-image"),
            **{k: c[k] for k in sorted(c)}, "texture_window_px": w,
            "min_seed_distance_px": min_d}
    return _relabel(labels), info


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
CELL_METHODS = {"cellpose": _segment_cellpose, "watershed": _segment_watershed}


def segment_cells(img: np.ndarray, pixel_um: float, cfg: dict[str, Any]
                  ) -> tuple[np.ndarray, dict[str, Any]]:
    """Label cells in a 2-D brightfield image. Returns (labels, params_used)."""
    sc = cfg["segmentation"]
    method = sc["method"]
    if method not in CELL_METHODS:
        raise ValueError(f"segmentation.method {method!r} not in {sorted(CELL_METHODS)}")
    if img.ndim != 2:
        raise ValueError(f"segment_cells expects a 2-D image, got {img.shape}")
    labels, info = CELL_METHODS[method](img, pixel_um, sc[method])
    info["n_objects"] = int(labels.max())
    info["pixel_size_um"] = pixel_um
    return labels, info


# --------------------------------------------------------------------------- #
# NUCLEAR SEGMENTATION
# --------------------------------------------------------------------------- #
# Requirements from the brief:
#   * the nuclear mask must be defined IDENTICALLY for every strain;
#   * the method is pluggable and its name is written into every output row;
#   * defining the nucleus from the same channel that is then measured is
#     CIRCULAR and must be flagged whenever that path is used.
#
# !! CIRCULARITY WARNING — reporter_threshold IS the circular path. !!
# These images have no nuclear stain, and the control strains carry no
# TagBFP, so the only rule that can be applied identically to every strain is
# to find the nucleus in the reporter channel itself. Consequences:
#   * the mask is placed where the signal is bright, so nuclear fraction is
#     biased upward;
#   * the bias is largest for diffuse/cytoplasmic strains, where a per-cell
#     threshold still carves out a "nucleus" from noise and shading. Plain
#     Otsu made that region cover most of the cell (ENO2 ranked above SEM1 on
#     the 2026-12-09 data), so the region is capped at a per-cell size set A
#     PRIORI from the published nuclear:cell volume ratio (config), and such
#     cells get flag_nuc_capped=True. The cap is validated only on held-out
#     fields (config field_split), never tuned on them;
#   * so absolute nuclear-fraction values are NOT the true nuclear share.
#     The ordering between strains (nuclear refs > cytoplasmic > membrane)
#     is what validate.py checks, and is what the numbers are good for.
# Every output row carries nuc_method and nuc_circular=True for this method.
#
# Method signature:
#     fn(cell_labels, reporter_image_2d, pixel_um, params)
#         -> (nuc_labels with the SAME ids as cell_labels, per-cell DataFrame)

def nuclear_cap_px(cell_area_px: int, radius_scale: float, margin_px: float) -> int:
    """Largest allowed nuclear area (px) for a cell of this projected area.
    Cell and nucleus treated as spheres; radius_scale = (V_nuc/V_cell)^(1/3)."""
    r_cell = np.sqrt(cell_area_px / np.pi)
    r_nuc = r_cell * radius_scale + margin_px
    return max(1, int(np.pi * r_nuc ** 2))


def _nuclei_reporter_threshold(cell_labels: np.ndarray, img: np.ndarray,
                               pixel_um: float, p: dict[str, Any]):
    import pandas as pd

    if p["threshold"] != "otsu":
        raise ValueError(f"reporter_threshold.threshold {p['threshold']!r} not supported (only 'otsu')")
    sm = filters.gaussian(img.astype(np.float64), sigma=um_to_px(p["smoothing_sigma_um"], pixel_um))
    erode_px = int(round(um_to_px(p["interior_erosion_um"], pixel_um)))
    px_area = pixel_um ** 2
    radius_scale = float(p["nc_volume_ratio"]) ** (1.0 / 3.0)
    margin_px = um_to_px(p["psf_margin_um"], pixel_um)
    nuc = np.zeros_like(cell_labels, dtype=np.int32)
    rows = []

    def region(sm_cell, interior, peak, thr):
        cand = interior & (sm_cell > thr)
        cand[peak] = True                     # the peak always belongs to its own region
        lab, _ = ndi.label(cand)
        return ndi.binary_fill_holes(lab == lab[peak]) & interior

    for cid, sl in enumerate(ndi.find_objects(cell_labels), start=1):
        if sl is None:
            continue
        cell = cell_labels[sl] == cid
        interior = ndi.binary_erosion(cell, morphology.disk(erode_px)) if erode_px else cell
        cap_px = nuclear_cap_px(int(cell.sum()), radius_scale, margin_px)
        rec = {"cell_id": cid, "nuc_area_px": 0, "nuc_cap_px": cap_px, "nuc_threshold": np.nan,
               "nuc_contrast": np.nan, "flag_nuc_fail": False, "flag_nuc_capped": False}
        vals = sm[sl][interior]
        if vals.size < 2 or np.ptp(vals) == 0:
            rec["flag_nuc_fail"] = True
            rows.append(rec)
            continue
        sub = np.where(interior, sm[sl], -np.inf)
        peak = np.unravel_index(np.argmax(sub), sub.shape)
        thr = filters.threshold_otsu(vals)
        mask = region(sm[sl], interior, peak, thr)
        capped = int(mask.sum()) > cap_px
        if capped:
            # raise the threshold to the cap_px-th brightest interior value:
            # at most cap_px pixels can then lie above it
            thr = max(thr, float(np.partition(vals, vals.size - min(cap_px, vals.size))
                                 [vals.size - min(cap_px, vals.size)]))
            mask = region(sm[sl], interior, peak, thr)
        area = int(mask.sum())
        nuc[sl][mask] = cid
        rest = cell & ~mask
        rec.update(nuc_area_px=area, nuc_threshold=float(thr),
                   nuc_contrast=float(img[sl][mask].mean() / img[sl][rest].mean())
                   if area and rest.any() and img[sl][rest].mean() > 0 else np.nan,
                   flag_nuc_fail=area * px_area < p["min_area_um2"],
                   flag_nuc_capped=capped)
        rows.append(rec)
    df = pd.DataFrame(rows, columns=["cell_id", "nuc_area_px", "nuc_cap_px", "nuc_threshold",
                                     "nuc_contrast", "flag_nuc_fail", "flag_nuc_capped"])
    df["nuc_area_um2"] = df["nuc_area_px"] * px_area
    return nuc, df


NUCLEAR_METHODS: dict[str, Any] = {"reporter_threshold": _nuclei_reporter_threshold}
# Methods that define the nucleus from the channel being measured.
CIRCULAR_METHODS = {"reporter_threshold"}


def segment_nuclei(cell_labels: np.ndarray, reporter_images: dict[str, np.ndarray],
                   pixel_um: float, cfg: dict[str, Any]):
    """Nuclear masks for every cell, once per reporter channel.
    reporter_images: {'green': 2-D image, 'red': 2-D image} (measurement projection).
    Returns ({channel: (nuc_labels, per_cell_df)}, info)."""
    nc = cfg["nuclear_segmentation"]
    method = nc["method"]
    if method not in NUCLEAR_METHODS:
        raise ValueError(f"nuclear_segmentation.method {method!r} not in {sorted(NUCLEAR_METHODS)}")
    out = {ch: NUCLEAR_METHODS[method](cell_labels, img, pixel_um, nc[method])
           for ch, img in reporter_images.items()}
    circular = method in CIRCULAR_METHODS
    info = {"nuc_method": method, "nuc_circular": circular, **nc[method]}
    if circular:
        info["nuc_warning"] = ("CIRCULAR: nucleus defined from the measured channel; "
                               "nuclear fraction biased upward, most for diffuse strains.")
    return out, info
