"""make_results_page.py - the page is built from the tables, and nothing local leaks into it."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import make_results_page as mrp  # noqa: E402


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
    (a / "figures" / "promoter_bars_G9.png").write_bytes(b"\x89PNG fake")
    (a / "figures" / "promoter_bars_G9.svg").write_text("<svg/>", encoding="utf-8")
    (run / "validation_report.json").write_text(json.dumps(
        {"passed": True, "n_failed": 0, "n_unresolved": 0, "n_report_only_not_met": 0,
         "missing_reference_strains": []}), encoding="utf-8")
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
    assert "![Synthetic promoter vs TEF1](results_G9/figures/promoter_bars_G9.png)" in page
    assert "Cell-to-cell variation" not in page                      # figure absent -> no section


def test_copies_small_files_only_and_strips_local_paths(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    mrp.build(_run_dir(tmp_path), "G9", out)
    copied = {p.relative_to(out / "results_G9").as_posix() for p in (out / "results_G9").rglob("*") if p.is_file()}
    assert "figures/promoter_bars_G9.png" in copied
    assert not any(c.endswith(".svg") for c in copied)
    log = (out / "results_G9" / "analysis_log.json").read_text(encoding="utf-8")
    assert "Users" not in log and json.loads(log)["cells_csv"] == "cells.csv"
