"""run_pipeline.finalize_cells — column naming, nuclear area choice, BFP rule."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import background  # noqa: E402
import run_pipeline  # noqa: E402

AF = {"bfp": 30.0, "green": 10.0, "red": 5.0}


def _cells():
    base = {
        "image_file": ["a.nd2"] * 3, "acquisition_timestamp": ["t"] * 3,
        "strain": ["G3 #1-1", "ENO2-mSc", "BY4741"], "construct": ["syn_green", "ENO2", "none"],
        "group": ["G3", "ctrl", "ctrl"], "role": ["sample", "intensity_reference", "background"],
        "reporter_channel": ["green", "red", "none"], "cell_id": [1, 2, 3],
        "cell_area_px": [100, 100, 100], "cell_area_um2": [20.0, 20.0, 20.0],
        "flag_border": [False] * 3, "flag_area": [False] * 3, "flag_saturated": [False] * 3,
        "passed_filters": [True] * 3,
    }
    df = pd.DataFrame(base)
    for ch, mean in (("bfp", 330.0), ("green", 210.0), ("red", 105.0)):
        df[f"{ch}_mean"] = mean
        df[f"{ch}_integrated"] = mean * 100
        df[f"{ch}_exposure_group"] = f"{ch} | 1.0 ms | c | l"
    for ch in ("green", "red"):
        df[f"{ch}_nuc_area_px"] = [10, 20, 10]
        df[f"{ch}_nuc_area_um2"] = [0.5, 1.0, 0.5]
        df[f"{ch}_nuc_integrated"] = df[f"{ch}_mean"] * 10 * 2   # nucleus twice as bright
        df[f"{ch}_nuc_fraction"] = df[f"{ch}_nuc_integrated"] / df[f"{ch}_integrated"]
    groups = {ch: f"{ch} | 1.0 ms | c | l" for ch in AF}
    return background.apply_autofluorescence(df, AF, groups)


def test_corrected_values_and_bgonly_by_hand():
    out = run_pipeline.finalize_cells(_cells(), AF)
    r = out.iloc[0]
    assert r.green_mean == pytest.approx(200.0)          # 210 - 10
    assert r.green_mean_bgonly == pytest.approx(210.0)
    assert r.green_integrated == pytest.approx(21000 - 10 * 100)
    assert r.green_nuc_integrated == pytest.approx(4200 - 10 * 10)
    assert r.green_nuc_fraction == pytest.approx(4100 / 20000)
    assert r.green_af_subtracted == 10.0
    assert not any(c.endswith("_af") for c in out.columns)


def test_required_columns_first_and_nuc_area_from_own_channel():
    out = run_pipeline.finalize_cells(_cells(), AF)
    assert list(out.columns[:len(run_pipeline.REQUIRED_COLUMNS)]) == run_pipeline.REQUIRED_COLUMNS
    assert out["nuc_area_um2"].iloc[0] == 0.5            # green strain -> green nucleus
    assert out["nuc_area_um2"].iloc[1] == 1.0            # red strain -> red nucleus
    assert np.isnan(out["nuc_area_um2"].iloc[2])         # no reporter
    assert (out["team"] == out["group"]).all()


def test_bfp_ratio_only_for_samples():
    out = run_pipeline.finalize_cells(_cells(), AF)
    assert out["green_bfp_ratio"].iloc[0] == pytest.approx(200.0 / 300.0)
    assert out[["green_bfp_ratio", "red_bfp_ratio"]].iloc[1:].isna().all().all()
    assert out["bfp_normalised"].tolist() == [True, False, False]


def test_missing_required_column_is_refused():
    with pytest.raises(RuntimeError, match="required columns"):
        run_pipeline.finalize_cells(_cells().drop(columns="construct"), AF)


def test_field_hash_ignores_later_steps_only():
    import copy
    import samples
    cfg = samples.load_config(ROOT / "config.yaml")
    h = run_pipeline.field_hash(cfg)
    later = copy.deepcopy(cfg)
    later["qc"]["area_um2"] = [10.0, 70.0]                 # filters rerun anyway
    later["validation"]["bootstrap_n"] = 10
    assert run_pipeline.field_hash(later) == h
    seg = copy.deepcopy(cfg)
    seg["segmentation"]["cellpose"]["flow_threshold"] = 0.5   # needs re-segmentation
    assert run_pipeline.field_hash(seg) != h


def test_excluded_fields_are_dropped_and_recorded():
    images = pd.DataFrame({"well": ["A6", "A6", "B2", "E1"], "position_index": [1, 2, 2, 2],
                           "image_file": ["WellA06.nd2", "WellA06.nd2", "WellB02.nd2", "WellE01.nd2"]})
    entries = [{"well": "A6", "position": 2, "reason": "crowded"},
               {"well": "H7", "position": 0, "reason": "not in this run"}]
    kept, out = run_pipeline.exclude_fields(images, entries)
    assert list(zip(kept["well"], kept["position_index"])) == [("A6", 1), ("B2", 2), ("E1", 2)]
    assert out == [{"well": "A6", "image_file": "WellA06.nd2", "position_index": 2, "reason": "crowded"}]


def test_excluded_field_needs_a_reason():
    images = pd.DataFrame({"well": ["A6"], "position_index": [2], "image_file": ["x.nd2"]})
    with pytest.raises(ValueError, match="reason"):
        run_pipeline.exclude_fields(images, [{"well": "A6", "position": 2, "reason": " "}])


def test_config_exclusions_do_not_touch_the_field_cache():
    # excluded_fields must stay out of the per-field settings, or every cached field is redone
    assert "excluded_fields" not in run_pipeline.PER_FIELD_SECTIONS
