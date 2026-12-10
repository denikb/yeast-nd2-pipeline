"""
qc.py — guards, cell filters, and field-level background outliers.

Cell filters (brief): each applied and COUNTED separately, never dropping rows.
  flag_border     object touches the image edge (part of it is missing)
  flag_area       cell area outside config qc.area_um2
  flag_saturated  any pixel at/above the camera maximum in any channel of
                  qc.saturation_channels (also per channel: flag_saturated_<ch>).
                  Saturation preferentially removes the BRIGHTEST cells, so its
                  count is reported per image and per strain, never hidden.
  passed_filters  none of the above (and, only if configured, no bg outlier)

Field background outliers
  A field whose image background in a channel is far from the run's typical
  level (robust z AND relative deviation, config qc.bg_outlier) gets
  flag_bg_outlier_<ch> on all its cells. Typical causes: less excitation light
  reaching that field, a bubble, or haze from very bright crowded cells. Such
  cells are always kept out of the autofluorescence estimate for that channel.

Exposure guard
  Intensities are only comparable between images acquired with identical
  settings. Each channel of each image gets an exposure-group label built from
  io_nd2.ChannelInfo.exposure_group: (channel name, exposure ms, camera
  settings incl. gain/binning/readout, active light source + power).
  Any operation that compares or combines intensities across images — the
  autofluorescence subtraction, strain-vs-strain statistics — must call one of
  the assert_* functions below. They RAISE; nothing is ever rescaled.
  A label with unknown exposure can never be confirmed equal, so it is refused.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

import io_nd2

MAD_TO_SD = 1.4826   # scale factor making the MAD a consistent SD estimate for normal data


class ExposureGroupError(ValueError):
    pass


def exposure_group_label(ch: io_nd2.ChannelInfo) -> str:
    name, exp, cam, light = ch.exposure_group
    return f"{name} | {exp} ms | {cam} | {light}"


def _check_known(labels: set[str], context: str) -> None:
    unknown = sorted(l for l in labels if "| None ms |" in l)
    if unknown:
        raise ExposureGroupError(f"{context}: exposure time unknown for {unknown}; "
                                 "cannot confirm images are comparable.")


def assert_single_exposure_group(labels: Iterable[str], context: str) -> str:
    """All labels identical -> return it; otherwise raise."""
    s = set(pd.Series(list(labels)).dropna().astype(str))
    if not s:
        raise ExposureGroupError(f"{context}: no exposure-group labels")
    _check_known(s, context)
    if len(s) > 1:
        raise ExposureGroupError(
            f"{context}: REFUSED — intensities come from {len(s)} different acquisition "
            "settings and are not comparable:\n  " + "\n  ".join(sorted(s)))
    return s.pop()


def assert_same_exposure_group(labels: Iterable[str], reference: str, context: str) -> None:
    """Every label must equal `reference`."""
    got = assert_single_exposure_group(labels, context)
    _check_known({reference}, context)
    if got != reference:
        raise ExposureGroupError(f"{context}: REFUSED — data acquired with\n  {got}\n"
                                 f"but the reference was acquired with\n  {reference}")


def assert_uniform(values: Iterable[Any], what: str) -> Any:
    """E.g. the number of z-planes: the same projection must see the same input."""
    s = set(pd.Series(list(values)).dropna())
    if len(s) != 1:
        raise ValueError(f"REFUSED — {what} differs between images: {sorted(s)}")
    return s.pop()


# --------------------------------------------------------------------------- #
# Cell filters
# --------------------------------------------------------------------------- #
def apply_cell_filters(df: pd.DataFrame, c: dict[str, Any]) -> pd.DataFrame:
    """Add flag_* columns and passed_filters. Rows are never removed."""
    out = df.copy()
    lo, hi = c["area_um2"]
    out["flag_border"] = out["touches_border"].astype(bool)
    out["flag_area"] = ~out["cell_area_um2"].between(lo, hi)
    sat = np.zeros(len(out), dtype=bool)
    for ch in c["saturation_channels"]:
        col = f"{ch}_n_sat_px"
        if col in out:
            out[f"flag_saturated_{ch}"] = out[col] > 0
            sat |= out[f"flag_saturated_{ch}"].to_numpy()
    out["flag_saturated"] = sat
    bg_cols = [col for col in out if col.startswith("flag_bg_outlier_")]
    out["flag_bg_outlier"] = out[bg_cols].any(axis=1) if bg_cols else False
    passed = ~(out["flag_border"] | out["flag_area"] | out["flag_saturated"])
    if c["bg_outlier"]["affects_passed_filters"]:
        passed &= ~out["flag_bg_outlier"]
    out["passed_filters"] = passed
    return out


def filter_counts(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Separate count of each filter, per image (or per `by` groups).
    Filters overlap, so the counts need not add up to n_objects - n_passed."""
    by = by or ["image_file", "position_index"]
    agg = {"n_objects": ("cell_id", "size"),
           "n_flag_border": ("flag_border", "sum"),
           "n_flag_area": ("flag_area", "sum"),
           "n_flag_saturated": ("flag_saturated", "sum"),
           "n_flag_bg_outlier": ("flag_bg_outlier", "sum"),
           "n_passed": ("passed_filters", "sum")}
    for col in sorted(c for c in df if c.startswith("flag_saturated_")):
        agg[f"n_{col}"] = (col, "sum")
    return df.groupby(by, sort=False).agg(**agg).reset_index()


# --------------------------------------------------------------------------- #
# Field-level background outliers
# --------------------------------------------------------------------------- #
def flag_background_outliers(fields: pd.DataFrame, channels: list[str],
                             c: dict[str, Any],
                             reference: pd.Series | np.ndarray | None = None) -> pd.DataFrame:
    """`fields`: one row per field with '{ch}_bg_median' and '{ch}_exposure_group'.
    Adds '{ch}_bg_robust_z', '{ch}_bg_rel_dev', '{ch}_bg_outlier_detected'
    (this channel's own verdict), 'bg_outlier_field' (any channel) and
    'flag_bg_outlier_{ch}' (the flag acted on; = bg_outlier_field when
    config whole_field is true).

    Reference level = median/MAD over the `reference` fields (boolean mask;
    default all) of the same exposure group. The pipeline passes the shared
    CONTROL wells, so a group's flags do not depend on which other groups'
    wells are in the same run."""
    out = fields.copy()
    ref = (np.ones(len(out), bool) if reference is None
           else np.asarray(reference, dtype=bool))
    for ch in channels:
        z = np.full(len(out), np.nan)
        rel = np.full(len(out), np.nan)
        for g, idx in out.groupby(f"{ch}_exposure_group").groups.items():
            pos = out.index.get_indexer(idx)
            v = out[f"{ch}_bg_median"].to_numpy(float)[pos]
            r = v[ref[pos]]
            if len(r) == 0:
                raise ValueError(f"no reference fields for {ch} exposure group {g!r}")
            med = np.median(r)
            mad = MAD_TO_SD * np.median(np.abs(r - med))
            z[pos] = (v - med) / mad if mad > 0 else np.where(v == med, 0.0, np.inf)
            rel[pos] = (v - med) / med if med != 0 else np.nan
        out[f"{ch}_bg_robust_z"] = z
        out[f"{ch}_bg_rel_dev"] = rel
        # what this channel's own numbers say, kept for the log
        out[f"{ch}_bg_outlier_detected"] = ((np.abs(z) > c["robust_z"])
                                            & (np.abs(rel) > c["min_relative_deviation"]))
    detected = out[[f"{ch}_bg_outlier_detected" for ch in channels]]
    out["bg_outlier_field"] = detected.any(axis=1)
    for ch in channels:
        # the flag that is acted on: per channel, or whole field (config)
        out[f"flag_bg_outlier_{ch}"] = (out["bg_outlier_field"] if c["whole_field"]
                                        else out[f"{ch}_bg_outlier_detected"])
    return out
