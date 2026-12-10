"""background.py and the exposure guard — synthetic data with known answers."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import background  # noqa: E402
import qc  # noqa: E402
import samples  # noqa: E402

CFG = samples.load_config(ROOT / "config.yaml")
PX = 0.1
G = "GFP | 20.0 ms | Binning=1x1 | ExW470nm@100%"
G2 = "GFP | 50.0 ms | Binning=1x1 | ExW470nm@100%"


def _field(shape=(300, 300), bg=100.0):
    lab = np.zeros(shape, np.int32)
    yy, xx = np.indices(shape)
    lab[np.hypot(yy - 150, xx - 150) < 20] = 1
    img = np.full(shape, bg)
    img[lab == 1] += 400
    return lab, img, yy, xx


# ---------------------------- step 1 -------------------------------------- #
def test_global_median_flat_background_exact():
    lab, img, *_ = _field()
    c = {**CFG["background"], "method": "global_median"}
    surf, info = background.estimate_background(img, lab, PX, c)
    assert info["bg_median"] == 100.0
    corr = background.subtract_background(img, surf)
    assert corr[lab == 0].max() == 0 and corr[lab == 1].mean() == 400


def test_halo_is_excluded_by_margin():
    lab, img, yy, xx = _field()
    r = np.hypot(yy - 150, xx - 150)
    img[(r >= 20) & (r < 30)] += 300          # 1 µm bright halo around the cell
    c = {**CFG["background"], "method": "global_median", "exclusion_margin_um": 2.0}
    _, info = background.estimate_background(img, lab, PX, c)
    assert info["bg_median"] == 100.0
    free = background.cell_free_mask(lab, PX, 2.0)
    # cell radius 20 px + 2 µm (20 px) margin -> nothing free inside r ~ 39
    assert not free[(r < 38)].any() and free[r > 41].all()


def test_tiled_median_follows_ramp():
    shape = (400, 400)
    lab = np.zeros(shape, np.int32)
    yy, xx = np.indices(shape)
    lab[np.hypot(yy - 200, xx - 200) < 20] = 1
    ramp = 100 + 100 * xx / (shape[1] - 1)    # 100 -> 200 across the field
    img = ramp + np.where(lab == 1, 400.0, 0.0)
    c = {**CFG["background"], "method": "tiled_median", "tile_um": 5.0}   # 50-px tiles
    surf, info = background.estimate_background(img, lab, PX, c)
    err = np.abs(surf - ramp)[shape[0] // 4: -shape[0] // 4, shape[1] // 8: -shape[1] // 8]
    assert err.max() < 5                      # within 5 counts away from the extreme edges
    corr = background.subtract_background(img, surf)
    assert corr[lab == 1].mean() == pytest.approx(400, abs=5)
    # a global median would be off by up to ~50 counts on this field
    g, _ = background.estimate_background(img, lab, PX, {**c, "method": "global_median"})
    assert np.abs(g - ramp).max() > 40


def test_crowded_and_empty():
    lab = np.ones((50, 50), np.int32)
    with pytest.raises(background.BackgroundError, match="no cell-free"):
        background.estimate_background(np.zeros((50, 50)), lab, PX, CFG["background"])
    lab2, img2, *_ = _field(shape=(60, 60))
    lab2[:] = 0
    lab2[5:55, 5:55] = 1        # free = 60² - 52² = 896 px = 25 % of the field
    c = {**CFG["background"], "method": "global_median", "exclusion_margin_um": 0.1}
    _, info = background.estimate_background(img2, lab2, PX, {**c, "min_free_fraction_image": 0.3})
    assert info["bg_free_fraction"] == pytest.approx(896 / 3600, abs=0.01)
    assert info["bg_crowded"]
    _, info = background.estimate_background(img2, lab2, PX, {**c, "min_free_fraction_image": 0.2})
    assert not info["bg_crowded"]


def test_dark_offset_check():
    lab, img, *_ = _field(bg=80.0)
    _, info = background.estimate_background(img, lab, PX, {**CFG["background"], "method": "global_median"},
                                             dark_offset=100.0)
    assert info["bg_below_dark"]


# ---------------------------- step 2 -------------------------------------- #
def _controls(a_vals, b_vals, group=G):
    rows = [{"strain": "BY4741", "green_mean": v, "green_exposure_group": group} for v in a_vals]
    rows += [{"strain": "YDK901-1", "green_mean": v, "green_exposure_group": group} for v in b_vals]
    return pd.DataFrame(rows)


def test_af_agreeing_controls_are_pooled():
    cells = _controls([10, 12, 14] * 10, [11, 13, 15] * 10)   # means 12 and 13
    af, table, warn = background.estimate_autofluorescence(cells, ["green"], CFG["autofluorescence"])
    assert not table.loc[0, "disagree"] and not warn
    assert af["green"] == pytest.approx(12.5)
    assert table.loc[0, "af_source"].startswith("pooled")


def test_af_disagreeing_controls_use_primary_and_warn():
    cells = _controls([10, 12, 14] * 10, [30, 32, 34] * 10)   # 12 vs 32: clear and large
    af, table, warn = background.estimate_autofluorescence(cells, ["green"], CFG["autofluorescence"])
    assert table.loc[0, "disagree"]
    assert af["green"] == pytest.approx(12.0)
    assert warn and "DISAGREE" in warn[0] and "NOT averaged" in warn[0]


def test_af_small_but_significant_difference_is_not_disagreement():
    cells = _controls([100.0] * 200, [103.0] * 200)            # z huge, only 3 %
    cells["green_mean"] += np.tile([-0.5, 0.5], 200)
    _, table, _ = background.estimate_autofluorescence(cells, ["green"], CFG["autofluorescence"])
    assert not table.loc[0, "disagree"]


def test_apply_af_by_hand():
    df = pd.DataFrame({"green_mean": [50.0], "green_integrated": [5000.0], "cell_area_px": [100],
                       "green_nuc_integrated": [2000.0], "green_nuc_area_px": [20],
                       "green_exposure_group": [G]})
    out = background.apply_autofluorescence(df, {"green": 10.0}, {"green": G})
    assert out.loc[0, "green_mean_af"] == 40
    assert out.loc[0, "green_integrated_af"] == 5000 - 10 * 100          # 4000
    assert out.loc[0, "green_nuc_integrated_af"] == 2000 - 10 * 20       # 1800
    assert out.loc[0, "green_nuc_fraction_af"] == pytest.approx(1800 / 4000)


# ---------------------------- exposure guard ------------------------------ #
def test_exposure_guard_refuses_mixed_groups():
    cells = _controls([10] * 5, [11] * 5)
    cells.loc[0, "green_exposure_group"] = G2
    with pytest.raises(qc.ExposureGroupError, match="REFUSED"):
        background.estimate_autofluorescence(cells, ["green"], CFG["autofluorescence"])
    df = pd.DataFrame({"green_mean": [1.0], "green_integrated": [1.0], "cell_area_px": [1],
                       "green_exposure_group": [G2]})
    with pytest.raises(qc.ExposureGroupError, match="REFUSED"):
        background.apply_autofluorescence(df, {"green": 1.0}, {"green": G})


def test_exposure_guard_refuses_unknown_exposure():
    with pytest.raises(qc.ExposureGroupError, match="unknown"):
        qc.assert_single_exposure_group(["GFP | None ms | x | y"], "test")
