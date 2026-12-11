"""make_results_page.py - the page is built from the tables, and nothing local leaks into it."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import make_results_page as mrp  # noqa: E402


def _write_cells(run: Path, units) -> None:
    """A fake cells.csv: for each unit, n cells whose mean is exactly the given mean (the deviations
    sum to zero), as the figures check the cells against the expression table."""
    rows = []
    for u in units:
        u = dict(u)
        n, mean, ch = u.pop("n"), u.pop("mean"), u["reporter_channel"]
        nuc, bfp = u.pop("nuc", 0.5), u.pop("bfp", 300.0)
        for z in np.linspace(-1, 1, n):
            v = mean * (1 + 0.3 * z)
            rows.append({**u, "passed_filters": True, "field_set": "tuning", "bfp_mean": bfp,
                         f"{ch}_mean": v, f"{ch}_bfp_ratio": v / bfp, f"{ch}_integrated": v * 100,
                         f"{ch}_nuc_fraction": nuc + 0.05 * z})
    pd.DataFrame(rows).to_csv(run / "cells.csv", index=False)


def _sample(g, construct, promoter, clone, ch, n, mean, **kw):
    return dict(role="sample", group=g, strain=f"{g} {construct}{clone}", construct=construct,
                promoter=promoter, clone=clone, reporter_channel=ch, n=n, mean=mean, **kw)


def _run_dir(tmp: Path, ratio_red=float("nan")) -> Path:
    run = tmp / "run"
    a = run / "analysis_G9"
    (a / "figures").mkdir(parents=True)
    pd.DataFrame([
        dict(group="G9", channel="green", metric="mean", test_construct="s", reference_construct="t",
             level="pooled", test_clone="", reference_clone="", n_test=100, n_reference=90,
             ratio=0.25, ci_low=0.2, ci_high=0.3, status="pooled (clones agree)"),
        dict(group="G9", channel="red", metric="mean", test_construct="s", reference_construct="t",
             level="pooled", test_clone="", reference_clone="", n_test=50, n_reference=60,
             ratio=ratio_red, ci_low=float("nan"), ci_high=float("nan"),
             status="NOT POOLED: clones disagree in s"),
        dict(group="G9", channel="green", metric="mean", test_construct="s", reference_construct="t",
             level="clone_pair", test_clone=1, reference_clone=1, n_test=50, n_reference=45,
             ratio=0.24, ci_low=0.2, ci_high=0.28, status=""),
    ]).to_csv(a / "promoter_ratio.csv", index=False)
    pd.DataFrame([dict(group="G9", construct="s", channel="red", metric="mean", clone_a=1, clone_b=2,
                       n_a=20, n_b=30, ratio_a_over_b=1.6, ci_low=1.2, ci_high=2.0, disagree=True)]
                 ).to_csv(a / "clone_agreement.csv", index=False)
    pd.DataFrame([
        dict(channel="green", kind="ladder", ladder_rank=0, name="A-mNG", clone="", unit="A-mNG", n=40,
             integrated_mean=1e6, ci_low=9e5, ci_high=1.1e6, n_saturated_excluded=7, low_n=False,
             order_check="> B-mNG: WRONG ORDER"),
        dict(channel="green", kind="ladder", ladder_rank=1, name="B-mNG", clone="", unit="B-mNG", n=40,
             integrated_mean=2e6, ci_low=1.9e6, ci_high=2.1e6, n_saturated_excluded=0, low_n=False,
             order_check=None),
    ]).to_csv(a / "ladder.csv", index=False)
    pd.DataFrame([dict(role="sample", group="G9", unit="s #1", strain="S1", construct="s", clone=1,
                       channel="green", expected_localisation="nucleus", n=40, nuc_fraction_median=0.5,
                       ci_low=0.48, ci_high=0.52, bracket="within/above nuclear references (x)")]
                 ).to_csv(a / "localisation.csv", index=False)
    pd.DataFrame([dict(kind="primary", strain="A-mNG", from_channel="green", to_channel="red", n=40,
                       coefficient=0.001, ci_low=0.0, ci_high=0.002, warn=False)]
                 ).to_csv(a / "bleedthrough.csv", index=False)
    pd.DataFrame([{"channel": "green", "BY_mean": 10.0, "BY_sd": 1.0, "BY_n": 20, "YD_mean": 11.0,
                   "YD_sd": 1.0, "YD_n": 30, "difference": -1.0, "z": 0.5,
                   "relative_difference": 0.1, "disagree": False}]).to_csv(a / "background_strains.csv", index=False)
    pd.DataFrame([dict(role="sample", group="G9", unit="s #1", strain="S1", construct="s", promoter="syn",
                       clone=1, channel="green", metric="mean", n=40, mean=100.0, sd=40.0, cv=0.4,
                       cv_ci_low=0.1, cv_ci_high=0.9, cv2=0.16, cv2_ci_low=0.1, cv2_ci_high=0.3,
                       n_nonpositive=2, n_bfp_negative_excluded=0, low_n=False)]
                 ).to_csv(a / "noise.csv", index=False)
    pd.DataFrame([dict(bfp_positive_min_bfp_mean=42.0)]).to_csv(a / "settings_used.csv", index=False)
    (a / "summary.txt").write_text("summary\n", encoding="utf-8")
    (a / "analysis_log.json").write_text(json.dumps(
        {"cells_csv": "C:\\Users\\someone\\secret\\cells.csv", "cells_csv_sha256": "ab" * 32}), encoding="utf-8")
    (a / "figures" / "promoter_bars_G9.png").write_bytes(b"\x89PNG fake")      # replaced by a drawn figure
    (a / "figures" / "cv2_vs_mean_G9.png").write_bytes(b"\x89PNG fake")        # copied from the run
    (a / "figures" / "cv2_vs_mean_G9.svg").write_text("<svg/>", encoding="utf-8")
    (run / "validation_report.json").write_text(json.dumps(
        {"passed": True, "n_failed": 0, "n_unresolved": 0, "n_report_only_not_met": 0,
         "missing_reference_strains": []}), encoding="utf-8")
    _write_cells(run, [_sample("G9", "s", "syn", 1, "green", 50, 100.0), _sample("G9", "s", "syn", 2, "green", 50, 100.0),
                       _sample("G9", "t", "TEF", 1, "green", 45, 400.0), _sample("G9", "t", "TEF", 2, "green", 45, 400.0),
                       _sample("G9", "s", "syn", 1, "red", 20, 100.0), _sample("G9", "s", "syn", 2, "red", 30, 160.0),
                       _sample("G9", "t", "TEF", 1, "red", 30, 400.0), _sample("G9", "t", "TEF", 2, "red", 30, 400.0)])
    return run


def test_page_numbers_come_from_tables(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    md = mrp.build(_run_dir(tmp_path), "G9", out)
    page = md.read_text(encoding="utf-8")
    assert "green **0.25** (0.20 – 0.30)" in page                     # at a glance, from the CSV
    assert "not pooled" in page and "clones disagree in s" in page   # red not invented
    assert "B-mNG is brighter than A-mNG" in page                    # wrong-order caveat
    assert "A-mNG 7" in page                                         # saturation caveat
    assert "1 of 1 clones lie within or above" in page
    assert "Validation on held-out fields: passed." in page
    assert "![Figure 1. Expression level](results_G9/figures/expression_G9.png)" in page   # cells + ratio table
    assert "![Figure 2. Noise vs expression level](results_G9/figures/noise_G9.png)" in page
    assert "Figure 3" not in page                                     # no clone of a known promoter: no nucleus
    assert "cv2_vs_mean" not in page                                  # the run's own figures stay in the run


def test_copies_small_files_only_and_strips_local_paths(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    mrp.build(_run_dir(tmp_path), "G9", out)
    copied = {p.relative_to(out / "results_G9").as_posix() for p in (out / "results_G9").rglob("*") if p.is_file()}
    assert {"figures/expression_G9.png", "figures/noise_G9.png"} <= copied
    assert not {"figures/promoter_bars_G9.png", "figures/cv2_vs_mean_G9.png"} & copied   # run's figures stay
    assert (out / "results_G9" / "figures" / "expression_G9.png").read_bytes()[:4] == b"\x89PNG"
    assert not any(c.endswith(".svg") for c in copied)
    log = (out / "results_G9" / "analysis_log.json").read_text(encoding="utf-8")
    assert "Users" not in log and json.loads(log)["cells_csv"] == "cells.csv"


def _all_run(tmp: Path, groups=("G8", "G9")) -> Path:
    # Two groups: G8 has a pooled green ratio 0.25; G9 has a dark synthetic clone #2 (TagBFP also
    # at background) and constructs at 0.31 nuclear fraction (non-nuclear refs up to 0.33).
    run = tmp / "run"
    a = run / "analysis"
    (a / "comparison").mkdir(parents=True)
    pr, ag, ex, st, loc, nz, lad, cells = [], [], [], [], [], [], [], []
    for g in groups:
        dark = g == "G9"
        pr.append(dict(group=g, channel="green", metric="mean", test_construct="s", reference_construct="t",
                       level="pooled", test_clone="", reference_clone="", n_test=100, n_reference=90,
                       ratio=float("nan") if dark else 0.25, ci_low=float("nan") if dark else 0.2,
                       ci_high=float("nan") if dark else 0.3,
                       status="NOT POOLED: not expressing: s #2" if dark else "pooled (clones agree)"))
        ag.append(dict(group=g, construct="s", channel="green", metric="mean", clone_a=1, clone_b=2, n_a=50,
                       n_b=50, ratio_a_over_b=float("nan") if dark else 1.0, ci_low=0.9, ci_high=1.1,
                       disagree=dark, note="not expressing: #2" if dark else ""))
        for c, prom, k, mean in (("s", "synthetic", 1, 100.0), ("s", "synthetic", 2, 2.0 if dark else 110.0),
                                 ("t", "TEF", 1, 400.0 if dark else 4000.0), ("t", "TEF", 2, 420.0 if dark else 4100.0)):
            off = dark and c == "s" and k == 2
            ex.append(dict(role="sample", group=g, strain=f"{g} {c}{k}", construct=c, promoter=prom, clone=k,
                           channel="green", metric="mean", unit=f"{c} #{k}", n=50, mean=mean, ci_low=mean * 0.9,
                           ci_high=mean * 1.1, low_n=False, expressing=not off))
            st.append(dict(group=g, construct=c, clone=k, strain=f"{g} {c}{k}", channel="green", n=50,
                           median=mean, background_sd=8.0, threshold=40.0, bfp_median=-5.0 if off else 300.0,
                           expressing=not off))
            loc.append(dict(role="sample", group=g, unit=f"{c} #{k}", strain=f"{g} {c}{k}", construct=c, clone=k,
                            channel="green", expected_localisation="nucleus", n=50,
                            nuc_fraction_median=float("nan") if off else (0.31 if dark else 0.5),
                            ci_low=0.3, ci_high=0.6, expressing=not off,
                            bracket="not expressing: no signal to localise" if off else
                            ("between non-nuclear and nuclear references" if dark else "within/above nuclear references")))
            nz.append(dict(role="sample", group=g, unit=f"{c} #{k}", strain=f"{g} {c}{k}", construct=c, promoter=prom,
                           clone=k, channel="green", metric="mean", n=50, mean=mean, cv=0.3, cv_ci_low=0.2,
                           cv_ci_high=0.4, cv2=float("nan") if off else 0.09, cv2_ci_low=0.05, cv2_ci_high=0.12,
                           n_nonpositive=0, n_bfp_negative_excluded=0, low_n=False, expressing=not off))
            lad.append(dict(channel="green", kind="sample", ladder_rank=None, group=g, name=c, clone=k, n=50,
                            integrated_mean=mean * 100, ci_low=mean * 90, ci_high=mean * 110,
                            n_saturated_excluded=0, order_check=None, expressing=not off))
            cells.append(_sample(g, c, prom, k, "green", 50, mean, nuc=0.31 if dark else 0.5,
                                 bfp=-5.0 if off else 300.0))
    for strain, exp, f in (("N-mNG", "nucleus", 0.45), ("C-mNG", "cytoplasm", 0.33)):
        loc.append(dict(role="localisation_reference", group="", unit=strain, strain=strain, construct="", clone="",
                        channel="green", expected_localisation=exp, n=40, nuc_fraction_median=f, ci_low=f - 0.01,
                        ci_high=f + 0.01, expressing=True, bracket=""))
        cells.append(dict(role="localisation_reference", group="", strain=strain, construct="", promoter="",
                          clone="", reporter_channel="green", n=40, mean=5000.0, nuc=f))
    _write_cells(run, cells)
    for name, rows in (("promoter_ratio", pr), ("clone_agreement", ag), ("expression", ex),
                       ("expression_status", st), ("localisation", loc), ("noise", nz), ("ladder", lad)):
        pd.DataFrame(rows).to_csv(a / f"{name}.csv", index=False)
    pd.DataFrame([dict(kind="primary", strain="A-mNG", from_channel="green", to_channel="red", n=40,
                       coefficient=0.001, ci_low=0.0, ci_high=0.002, warn=False)]).to_csv(a / "bleedthrough.csv", index=False)
    pd.DataFrame([{"channel": "green", "BY_mean": 1.0, "BY_sd": 8.0, "BY_n": 20, "z": 0.5, "disagree": False}]
                 ).to_csv(a / "background_strains.csv", index=False)
    pd.DataFrame([dict(bfp_positive_min_bfp_mean=42.0)]).to_csv(a / "settings_used.csv", index=False)
    (a / "summary.txt").write_text("summary\n", encoding="utf-8")
    (a / "analysis_log.json").write_text(json.dumps(
        {"cells_csv": "C:\\Users\\someone\\secret\\cells.csv",
         "analysis_settings": {"expressing_sd": 5.0, "min_cells_per_clone": 20}}), encoding="utf-8")
    (a / "comparison" / "overview.png").write_bytes(b"\x89PNG fake")
    (a / "comparison" / "overview.svg").write_text("<svg/>", encoding="utf-8")
    pd.DataFrame([{"group": g} for g in groups]).to_csv(a / "comparison" / "groups_summary.csv", index=False)
    (run / "run_log.json").write_text(json.dumps(
        {"excluded_fields": [{"well": "A6", "image_file": "x.nd2", "position_index": 2, "reason": "too crowded"}],
         "background_outliers": [1, 2], "config": {"qc": {"bg_outlier": {"affects_passed_filters": False}}}}),
        encoding="utf-8")
    (run / "validation_report.json").write_text(json.dumps(
        {"passed": True, "n_failed": 0, "n_unresolved": 0, "n_report_only_not_met": 0,
         "missing_reference_strains": []}), encoding="utf-8")
    return run


def test_all_groups_page_numbers_come_from_tables(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    md = mrp.build_all(_all_run(tmp_path), out)
    page = md.read_text(encoding="utf-8")
    assert md.name == "RESULTS_ALL.md" and page.startswith("# Results - all groups (G8, G9)")
    assert "| G8 | **0.250** (0.200 – 0.300) |" in page                       # glance, from the CSV
    assert "| G9 | no ratio (not expressing: s #2) |" in page                  # not invented
    assert "1 of 8 clones are **not expressing**" in page
    assert "TagBFP also at background (-5)" in page                          # dark clone, no BFP either
    assert "**TEF, green: 10-fold** between groups" in page                  # same construct, other group
    assert "**Not nuclear: G9 s (0.31), G9 t (0.31).**" in page               # closer to non-nuclear refs
    assert "A6 position 2 - too crowded" in page
    assert "![Figure 1. Expression level](results_all/figures/compare_expression.png)" in page
    assert "![Figure 2. Nuclear localisation](results_all/figures/compare_nucleus.png)" in page
    assert "![Figure 3. Noise vs expression level](results_all/figures/compare_noise.png)" in page
    assert "overview" not in page.lower()                                    # three figures, nothing else
    assert "{hl}" not in page and "shaded. " not in page                     # no --highlight, no sentence
    assert "Drawn by `simple_plots.py`" in page and "Users" not in page


def test_highlight_is_named_in_the_figure_legends(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    page = mrp.build_all(_all_run(tmp_path), out, highlight="G9").read_text(encoding="utf-8")
    assert "Group 9 is shaded." in page and "Group 9's clones are drawn larger and named" in page


def test_ratio_written_above_each_group():
    def ratio(**kw):
        return dict(group="G1", channel="green", metric="mean", test_construct="s", reference_construct="t", **kw)
    run = mrp.simple_plots._Run({"promoter_ratio": pd.DataFrame([
        ratio(level="pooled", ratio=0.2, ci_low=0.1916, ci_high=0.21, status="pooled (clones agree)"),
        {**ratio(level="pooled", ratio=float("nan"), ci_low=float("nan"), ci_high=float("nan"),
                 status="NOT POOLED: not expressing: s #1"), "channel": "red"},
        {**ratio(level="clone_pair", ratio=0.0617, ci_low=0.05, ci_high=0.07, status=""), "channel": "red"},
        {**ratio(level="clone_pair", ratio=0.118, ci_low=0.09, ci_high=0.18, status=""), "channel": "red"},
        {**ratio(level="pooled", ratio=0.142241, ci_low=0.139806, ci_high=0.144513, status="pooled (clones agree)"),
         "group": "G3"},
    ])}, {})
    assert run.ratio_text("G1", "green") == "0.20×\n(0.19–0.21)"       # pooled, with its 95% CI
    assert run.ratio_text("G3", "green") == "0.142×\n(0.140–0.145)"    # a digit more for a narrow CI
    assert run.ratio_text("G1", "red") == "0.062–0.12×\n(not pooled)"   # range of the clone pairs
    assert run.ratio_text("G2", "green") == ""                          # no ratio: nothing written


def test_figures_need_the_cells_the_tables_came_from(tmp_path):
    run = _all_run(tmp_path)
    cells = pd.read_csv(run / "cells.csv")
    cells.drop(index=cells.index[0]).to_csv(run / "cells.csv", index=False)   # one cell fewer than the table
    with pytest.raises(ValueError, match="cells.csv does not hold the cells"):
        mrp.build_all(run, tmp_path / "out")


def test_without_cells_csv_only_the_scatter_is_drawn(tmp_path):
    run = _all_run(tmp_path)
    (run / "cells.csv").unlink()
    out = tmp_path / "out"
    out.mkdir()
    mrp.build_all(run, out, highlight="G9")
    drawn = {p.name for p in (out / "results_all" / "figures").glob("compare_*.png")}
    assert drawn == {"compare_noise.png"}


def test_highlight_must_be_a_group(tmp_path):
    with pytest.raises(SystemExit):
        mrp.build_all(_all_run(tmp_path), tmp_path, highlight="G5")


def test_all_groups_page_copies_small_files_only(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    mrp.build_all(_all_run(tmp_path), out)
    copied = {q.relative_to(out / "results_all").as_posix() for q in (out / "results_all").rglob("*") if q.is_file()}
    assert {"groups_summary.csv", "expression_status.csv"} <= copied
    assert {c for c in copied if c.startswith("figures/")} == {
        f"figures/compare_{s}.png" for s in ("expression", "nucleus", "noise")}   # the run's overview stays
    assert not any(c.endswith(".svg") for c in copied)
    log = (out / "results_all" / "analysis_log.json").read_text(encoding="utf-8")
    assert "Users" not in log


def test_all_groups_page_needs_several_groups(tmp_path):
    with pytest.raises(SystemExit):
        mrp.build_all(_all_run(tmp_path, groups=("G8",)), tmp_path)
