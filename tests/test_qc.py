"""qc.py tests — small tables with hand-countable answers."""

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
QC = CFG["qc"]
G = "GFP | 20.0 ms | x | y"


def _cells():
    # area range in config is [15, 60]
    return pd.DataFrame({
        "image_file": ["a.nd2"] * 5 + ["b.nd2"] * 2,
        "position_index": [0] * 7,
        "cell_id": [1, 2, 3, 4, 5, 1, 2],
        "touches_border": [False, True, False, False, True, False, False],
        "cell_area_um2": [30.0, 30.0, 10.0, 30.0, 70.0, 15.0, 60.0],
        "green_n_sat_px": [0, 0, 0, 3, 0, 0, 0],
        "red_n_sat_px": [0, 0, 0, 0, 1, 0, 0],
        "bfp_n_sat_px": [0, 0, 0, 0, 0, 0, 0],
    })


def test_flags_by_hand():
    out = qc.apply_cell_filters(_cells(), QC)
    assert out["flag_border"].tolist() == [False, True, False, False, True, False, False]
    assert out["flag_area"].tolist() == [False, False, True, False, True, False, False]  # 15 and 60 inclusive
    assert out["flag_saturated_green"].tolist() == [False, False, False, True, False, False, False]
    assert out["flag_saturated"].tolist() == [False, False, False, True, True, False, False]
    assert out["passed_filters"].tolist() == [True, False, False, False, False, True, True]
    assert len(out) == 7                                  # nothing dropped


def test_counts_are_separate_per_image():
    out = qc.apply_cell_filters(_cells(), QC)
    cnt = qc.filter_counts(out).set_index("image_file")
    a = cnt.loc["a.nd2"]
    assert (a.n_objects, a.n_flag_border, a.n_flag_area, a.n_flag_saturated, a.n_passed) == (5, 2, 2, 2, 1)
    # cell 5 is counted under border, area AND saturation: filters overlap
    assert a.n_flag_saturated_red == 1 and a.n_flag_saturated_green == 1
    assert cnt.loc["b.nd2"].n_passed == 2


def test_bg_outlier_flag_by_hand():
    fields = pd.DataFrame({"green_bg_median": [350, 352, 348, 355, 345, 189, 351, 349],
                           "green_exposure_group": [G] * 8})
    out = qc.flag_background_outliers(fields, ["green"], QC["bg_outlier"])
    assert out["flag_bg_outlier_green"].tolist() == [False] * 5 + [True] + [False] * 2
    # sorted: 189 345 348 349 350 351 352 355 -> median (349+350)/2 = 349.5
    assert out.loc[5, "green_bg_rel_dev"] == pytest.approx((189 - 349.5) / 349.5)


def test_bg_outlier_needs_both_z_and_relative():
    # tiny spread makes a 5 % deviation "significant" by z, but it is not large
    fields = pd.DataFrame({"green_bg_median": [350.0, 350.1, 349.9, 350.0, 367.5],
                           "green_exposure_group": [G] * 5})
    out = qc.flag_background_outliers(fields, ["green"], QC["bg_outlier"])
    assert out.loc[4, "green_bg_robust_z"] > QC["bg_outlier"]["robust_z"]
    assert not out["flag_bg_outlier_green"].any()


def test_bg_outlier_only_compares_within_exposure_group():
    G2 = "GFP | 50.0 ms | x | y"
    fields = pd.DataFrame({"green_bg_median": [350, 352, 348, 875, 880, 870],
                           "green_exposure_group": [G, G, G, G2, G2, G2]})
    out = qc.flag_background_outliers(fields, ["green"], QC["bg_outlier"])
    assert not out["flag_bg_outlier_green"].any()


def test_whole_field_rule():
    # field 5 is clearly off in green (-46%) but only -12% in red (under the 15% line)
    fields = pd.DataFrame({
        "green_bg_median": [350, 352, 348, 355, 345, 189, 351, 349],
        "red_bg_median": [146, 147, 145, 146, 148, 128, 145, 146],
        "green_exposure_group": [G] * 8, "red_exposure_group": ["R"] * 8})
    per = qc.flag_background_outliers(fields, ["green", "red"],
                                      {**QC["bg_outlier"], "whole_field": False})
    assert per.loc[5, "flag_bg_outlier_green"] and not per.loc[5, "flag_bg_outlier_red"]
    whole = qc.flag_background_outliers(fields, ["green", "red"],
                                        {**QC["bg_outlier"], "whole_field": True})
    assert whole.loc[5, "flag_bg_outlier_red"] and whole.loc[5, "bg_outlier_field"]
    assert not whole.loc[5, "red_bg_outlier_detected"]       # red's own verdict still logged
    assert whole["flag_bg_outlier_red"].sum() == 1


def test_outlier_flag_optional_in_passed_filters():
    df = _cells()
    df["flag_bg_outlier_green"] = [True] + [False] * 6
    assert qc.apply_cell_filters(df, QC)["passed_filters"].iloc[0]
    cfg = {**QC, "bg_outlier": {**QC["bg_outlier"], "affects_passed_filters": True}}
    assert not qc.apply_cell_filters(df, cfg)["passed_filters"].iloc[0]


def test_af_excludes_outlier_cells_per_channel():
    rows = []
    for v in [10, 12, 14] * 10:
        rows.append({"strain": "BY4741", "green_mean": v, "flag_bg_outlier_green": False})
    for v in [0.0] * 30:                                  # an abnormally dim field
        rows.append({"strain": "BY4741", "green_mean": v, "flag_bg_outlier_green": True})
    for v in [11, 13, 15] * 10:
        rows.append({"strain": "YDK901-1", "green_mean": v, "flag_bg_outlier_green": False})
    cells = pd.DataFrame(rows).assign(green_exposure_group=G)
    af, table, warn = background.estimate_autofluorescence(cells, ["green"], CFG["autofluorescence"])
    assert table.loc[0, "n_excluded_bg_outlier"] == 30
    assert table.loc[0, "BY4741_mean"] == pytest.approx(12.0)   # dim field did not drag it down
    assert not table.loc[0, "disagree"]
    assert any("left out" in w for w in warn)


def test_assert_uniform():
    assert qc.assert_uniform([1, 1, 1], "n_z") == 1
    with pytest.raises(ValueError, match="REFUSED"):
        qc.assert_uniform([1, 11], "n_z")


def test_outlier_reference_is_controls_only():
    # 4 control fields at ~350; adding another group's fields must not move the reference
    base = pd.DataFrame({"green_bg_median": [350, 352, 348, 351, 189],
                         "green_exposure_group": [G] * 5,
                         "ctrl": [True, True, True, True, True]})
    extra = pd.DataFrame({"green_bg_median": [420, 425, 430, 418, 422, 428],
                          "green_exposure_group": [G] * 6, "ctrl": [False] * 6})
    a = qc.flag_background_outliers(base, ["green"], QC["bg_outlier"], reference=base["ctrl"])
    both = pd.concat([base, extra], ignore_index=True)
    b = qc.flag_background_outliers(both, ["green"], QC["bg_outlier"], reference=both["ctrl"])
    assert a["green_bg_rel_dev"].tolist() == b["green_bg_rel_dev"].iloc[:5].tolist()
    assert b["flag_bg_outlier_green"].tolist()[:5] == [False] * 4 + [True]
    # without anchoring, the extra fields shift the median from 350 to 420
    c = qc.flag_background_outliers(both, ["green"], QC["bg_outlier"])
    assert c["green_bg_rel_dev"].iloc[0] != a["green_bg_rel_dev"].iloc[0]


def test_outlier_reference_must_exist():
    f = pd.DataFrame({"green_bg_median": [350.0], "green_exposure_group": [G]})
    with pytest.raises(ValueError, match="no reference"):
        qc.flag_background_outliers(f, ["green"], QC["bg_outlier"], reference=[False])
