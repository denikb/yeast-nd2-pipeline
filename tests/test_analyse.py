"""analyse.py / plots.py — small synthetic cell tables with hand-checkable answers."""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analyse  # noqa: E402
import qc  # noqa: E402
import samples  # noqa: E402

CFG = samples.load_config(ROOT / "config.yaml")
A = {**CFG["analysis"], "bootstrap_n": 300, "bfp_min": 40.0}
RNG = lambda: np.random.default_rng(0)  # noqa: E731


def _cells(strain, role, ch, values, construct="", promoter="", clone="", group="control",
           loc="nucleus", bfp=300.0, other=None, integrated=None, nuc=0.5):
    n = len(values)
    d = pd.DataFrame({"strain": strain, "role": role, "reporter_channel": ch,
                      "construct": construct or strain, "promoter": promoter, "clone": clone,
                      "group": group, "expected_localisation": loc, "passed_filters": True,
                      "field_set": "validation", "flag_saturated": False, "flag_bg_outlier": False},
                     index=range(n))
    v = np.asarray(values, float)
    for c in analyse.CHANNELS:
        own = v if c == ch else (np.zeros(n) if other is None else np.asarray(other.get(c, np.zeros(n)), float))
        d[f"{c}_mean"] = own if c != "bfp" else (np.full(n, bfp) if other is None or "bfp" not in other else own)
        d[f"{c}_mean_bgonly"] = d[f"{c}_mean"]
        d[f"{c}_integrated"] = (integrated if integrated is not None and c == ch else d[f"{c}_mean"] * 100)
        d[f"{c}_nuc_fraction"] = nuc if c == ch else np.nan
        d[f"{c}_exposure_group"] = f"{c} | 1.0 ms | cam | light"
    for c in analyse.REPORTERS:
        d[f"{c}_bfp_ratio"] = d[f"{c}_mean"] / d["bfp_mean"] if role == "sample" else np.nan
    return d


def _plate(test2=10.0):
    v = lambda m: m * np.array([0.8, 0.9, 1.0, 1.1, 1.2] * 6)  # mean m, 30 cells  # noqa: E731
    parts = [
        _cells("S1", "sample", "green", v(10), "syn_g", "synthetic", "1", "G3"),
        _cells("S2", "sample", "green", v(test2), "syn_g", "synthetic", "2", "G3"),
        _cells("T1", "sample", "green", v(50), "TEF_g", "TEF", "1", "G3"),
        _cells("T2", "sample", "green", v(50), "TEF_g", "TEF", "2", "G3"),
        _cells("BY4741", "background", "none", v(1), bfp=0.0, other={"bfp": np.tile([-8, 8], 15)}),
        _cells("YDK901-1", "background", "none", v(1), bfp=0.0, other={"bfp": np.tile([-8, 8], 15)}),
    ]
    return pd.concat(parts, ignore_index=True)


def test_cv_by_hand():
    assert analyse.cv(np.array([1.0, 2.0, 3.0])) == pytest.approx(0.5)     # sd 1 / mean 2
    assert analyse.cv2(np.array([1.0, 2.0, 3.0])) == pytest.approx(0.25)
    assert np.isnan(analyse.cv(np.array([-1.0, 1.0])))                      # mean 0: undefined


def test_promoter_ratio_pooled_and_clone_pairs():
    cells = _plate()
    agree = analyse.clone_agreement(cells, A, RNG())
    pr = analyse.promoter_ratios(cells, agree, A, RNG())
    raw = pr[pr["metric"] == "mean"]
    pooled = raw[raw["level"] == "pooled"].iloc[0]
    assert pooled["ratio"] == pytest.approx(10 / 50)
    assert pooled["status"].startswith("pooled")
    assert pooled["ci_low"] <= 0.2 <= pooled["ci_high"]
    assert np.allclose(raw[raw["level"] == "clone_pair"]["ratio"], 0.2)
    assert len(raw[raw["level"] == "clone_pair"]) == 4                     # 2 x 2 clones


def test_disagreeing_clones_are_not_pooled():
    cells = _plate(test2=20.0)                                             # clone 2 twice clone 1
    agree = analyse.clone_agreement(cells, A, RNG())
    syn = agree[(agree["construct"] == "syn_g") & (agree["metric"] == "mean")].iloc[0]
    assert syn["ratio_a_over_b"] == pytest.approx(0.5) and syn["disagree"]
    pr = analyse.promoter_ratios(cells, agree, A, RNG())
    pooled = pr[(pr["level"] == "pooled") & (pr["metric"] == "mean")].iloc[0]
    assert np.isnan(pooled["ratio"]) and "NOT POOLED" in pooled["status"]
    pairs = pr[(pr["level"] == "clone_pair") & (pr["metric"] == "mean")]
    assert sorted(pairs["ratio"].round(3)) == [0.2, 0.2, 0.4, 0.4]       # still reported per clone


def test_bfp_negative_cells_left_out_of_bfp_metrics_only():
    cells = _plate()
    cells.loc[0, "bfp_mean"] = 5.0                                         # below bfp_min 40
    cells.loc[0, "green_bfp_ratio"] = cells.loc[0, "green_mean"] / 5.0
    expr = analyse.expression_table(cells, A, RNG())
    s1 = expr[expr["unit"] == "syn_g #1"].set_index("metric")
    assert s1.loc["mean", "n"] == 30 and s1.loc["bfp_ratio", "n"] == 29
    assert s1.loc["bfp_ratio", "n_bfp_negative_excluded"] == 1


def test_bfp_threshold_from_background_strains():
    # background BFP alternates -8/+8 -> sample SD of 60 values = 8 * sqrt(60/59)
    thr = analyse.bfp_threshold(_plate(), A)
    assert thr == pytest.approx(A["bfp_positive_sd"] * 8 * np.sqrt(60 / 59))


def test_no_bfp_ratio_for_controls():
    cells = pd.concat([_plate(), _cells("ENO2-mNG", "intensity_reference", "green", [100.0] * 30,
                                        loc="cytoplasm")], ignore_index=True)
    expr = analyse.expression_table(cells, A, RNG())
    assert set(expr.loc[expr["strain"] == "ENO2-mNG", "metric"]) == {"mean"}


def test_noise_by_hand():
    cells = _plate()
    nz = analyse.noise_table(cells, A, RNG())
    r = nz[(nz["unit"] == "syn_g #1") & (nz["metric"] == "mean")].iloc[0]
    x = 10 * np.array([0.8, 0.9, 1.0, 1.1, 1.2] * 6)
    assert r["n"] == 30 and r["cv"] == pytest.approx(np.std(x, ddof=1) / 10)
    assert r["cv2"] == pytest.approx(r["cv"] ** 2)


def test_bleedthrough_slope_by_hand():
    x = np.linspace(100, 1000, 40)
    cells = _cells("ENO2-mNG", "intensity_reference", "green", x, loc="cytoplasm",
                   other={"red": 0.05 * x, "bfp": 0.001 * x})
    bt = analyse.bleedthrough_table(cells, {**A, "bleedthrough_check_strains": []}, RNG()).set_index("to_channel")
    assert bt.loc["red", "coefficient"] == pytest.approx(0.05)
    assert bt.loc["red", "warn"] and not bt.loc["bfp", "warn"]


def test_ladder_order_and_saturation_count():
    lad = [_cells(f"{g}-mNG", "intensity_reference", "green", [1.0] * 30, loc="cytoplasm",
                  integrated=np.full(30, v)) for g, v in (("PGK1", 3e7), ("ENO2", 1e7), ("CDC19", 2e7))]
    all_cells = pd.concat(lad, ignore_index=True)
    sat = all_cells.iloc[:3].copy()
    sat["flag_saturated"] = True
    sat["passed_filters"] = False
    all_cells = pd.concat([all_cells, sat], ignore_index=True)
    t = analyse.ladder_table(analyse.usable(all_cells, A), all_cells, A, RNG())
    t = t.set_index("name")
    assert t.loc["PGK1-mNG", "n_saturated_excluded"] == 3
    assert t.loc["PGK1-mNG", "order_check"].endswith("yes")
    assert "WRONG ORDER" in t.loc["ENO2-mNG", "order_check"]               # 1e7 < 2e7


def test_background_strains_compared_not_averaged():
    a = _cells("BY4741", "background", "none", [0.0] * 40, other={"green": np.full(40, 10.0) + np.tile([-1, 1], 20)})
    b = _cells("YDK901-1", "background", "none", [0.0] * 40, other={"green": np.full(40, 30.0) + np.tile([-1, 1], 20)})
    t = analyse.background_table(pd.concat([a, b], ignore_index=True), A).set_index("channel")
    assert t.loc["green", "difference"] == pytest.approx(-20.0)
    assert t.loc["green", "disagree"]
    assert "pooled" not in " ".join(t.columns)


def test_localisation_bracket():
    cells = pd.concat([
        _cells("SEM1-mNG", "localisation_reference", "green", [1.0] * 30, loc="nucleus", nuc=0.45),
        _cells("ENO2-mNG", "intensity_reference", "green", [1.0] * 30, loc="cytoplasm", nuc=0.32),
        _cells("S1", "sample", "green", [1.0] * 30, "syn_g", "synthetic", "1", "G3", nuc=0.50),
        _cells("S2", "sample", "green", [1.0] * 30, "syn_g", "synthetic", "2", "G3", nuc=0.30),
    ], ignore_index=True)
    t = analyse.localisation_table(cells, A, RNG()).set_index("unit")
    assert t.loc["syn_g #1", "bracket"].startswith("within/above nuclear")
    assert t.loc["syn_g #2", "bracket"].startswith("NOT above")


def test_mixed_exposure_groups_refused():
    cells = _plate()
    cells.loc[cells["strain"] == "T1", "green_exposure_group"] = "green | 50.0 ms | cam | light"
    agree = analyse.clone_agreement(cells, A, RNG())
    with pytest.raises(qc.ExposureGroupError):
        analyse.promoter_ratios(cells, agree, A, RNG())


def test_figures_are_written(tmp_path):
    import plots
    cells = pd.concat([_plate(),
                       _cells("ENO2-mNG", "intensity_reference", "green", np.linspace(500, 900, 30),
                              loc="cytoplasm", integrated=np.full(30, 1e7)),
                       _cells("SEM1-mNG", "localisation_reference", "green", np.linspace(50, 90, 30),
                              loc="nucleus", nuc=0.45)], ignore_index=True)
    cfg = copy.deepcopy(CFG)
    cfg["analysis"]["bootstrap_n"] = 100
    t = analyse.run_analysis(cells, cfg)
    for name, df in t.items():
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    made = plots.make_all(tmp_path, cells, cfg)
    names = {p.stem for p in made}
    assert {"hist_expression", "hist_normalised", "noise_cv2", "cv2_vs_mean",
            "promoter_bars", "ladder", "localisation"} <= names
    assert all(p.stat().st_size > 0 for p in made)


def _two_groups():
    a = _plate()
    b = _plate(test2=10.0)
    b = b[b["role"] == "sample"].copy()
    b["group"] = "G4"
    b["strain"] = "G4_" + b["strain"]
    b["green_mean"] = b["green_mean"] * 2              # G4 twice as bright as G3, same ratio
    b["green_integrated"] = b["green_integrated"] * 2
    return pd.concat([a, b], ignore_index=True)


def test_ladder_keeps_groups_apart():
    cells = _two_groups()
    t = analyse.ladder_table(analyse.usable(cells, A), cells, A, RNG())
    s = t[t["kind"] == "sample"]
    assert len(s) == 8                                    # 2 groups x 2 constructs x 2 clones
    g3 = s[(s["group"] == "G3") & (s["name"] == "syn_g") & (s["clone"] == "1")]["integrated_mean"].iloc[0]
    g4 = s[(s["group"] == "G4") & (s["name"] == "syn_g") & (s["clone"] == "1")]["integrated_mean"].iloc[0]
    assert g4 == pytest.approx(2 * g3)                   # not pooled across groups


def test_comparison_figures_for_several_groups(tmp_path):
    import compare_groups
    cells = _two_groups()
    cfg = copy.deepcopy(CFG)
    cfg["analysis"]["bootstrap_n"] = 100
    for name, df in analyse.run_analysis(cells, cfg).items():
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    made = compare_groups.make_all(tmp_path, cells, cfg)
    names = {p.stem for p in made}
    assert {"overview", "compare_promoter_ratio", "compare_expression", "compare_hist_expression",
            "compare_hist_normalised", "compare_noise_cv2", "compare_cv2_vs_mean",
            "compare_ladder", "compare_localisation", "groups_summary"} <= names
    summ = pd.read_csv(tmp_path / "comparison" / "groups_summary.csv")
    assert list(summ["group"]) == ["G3", "G4"]
    assert summ["ratio_green_raw"].astype(float).tolist() == pytest.approx([0.2, 0.2])


def _plate_with_dark_clone():
    cells = _plate()
    noise = np.tile([-1.0, 1.0], 15)                       # background SD = sqrt(30/29)
    for s in ("BY4741", "YDK901-1"):
        cells.loc[cells["strain"] == s, "green_mean"] = noise
    dark = cells["strain"] == "S2"
    cells.loc[dark, "green_mean"] = np.tile([-0.5, 2.5], 15)   # median 1 < 5 SD: no signal
    cells.loc[dark, "green_bfp_ratio"] = cells.loc[dark, "green_mean"] / cells.loc[dark, "bfp_mean"]
    return cells


def test_expression_status_by_hand():
    st = analyse.expression_status(_plate_with_dark_clone(), A).set_index("strain")
    thr = A["expressing_sd"] * np.sqrt(60 / 59)          # 60 background cells of +-1
    assert st.loc["S2", "threshold"] == pytest.approx(thr)
    assert not st.loc["S2", "expressing"] and st.loc["S1", "expressing"] and st.loc["T1", "expressing"]


def test_not_expressing_clone_left_out_of_comparisons():
    cfg = copy.deepcopy(CFG)
    cfg["analysis"]["bootstrap_n"] = 100
    t = analyse.run_analysis(_plate_with_dark_clone(), cfg)
    pr = t["promoter_ratio"]
    pooled = pr[(pr["level"] == "pooled") & (pr["metric"] == "mean")].iloc[0]
    assert np.isnan(pooled["ratio"]) and "not expressing" in pooled["status"]
    pairs = pr[(pr["level"] == "clone_pair") & (pr["metric"] == "mean")]
    assert pairs.loc[pairs["test_clone"] == "2", "ratio"].isna().all()       # dark clone: no ratio
    assert pairs.loc[pairs["test_clone"] == "1", "ratio"].notna().all()      # clone 1 still compared
    ag = t["clone_agreement"]
    assert ag.loc[ag["construct"] == "syn_g", "note"].str.contains("not expressing: #2").all()
    nz = t["noise"].set_index(["unit", "metric"])
    assert np.isnan(nz.loc[("syn_g #2", "mean"), "cv"]) and np.isfinite(nz.loc[("syn_g #1", "mean"), "cv"])
    assert "NOT EXPRESSING  G3 syn_g #2" in "\n".join(analyse.summary_text(t, cfg["analysis"]))
