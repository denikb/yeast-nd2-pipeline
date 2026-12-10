"""validate.py — synthetic cell tables with known answers."""

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import samples  # noqa: E402
import validate  # noqa: E402

CFG = samples.load_config(ROOT / "config.yaml")
V = CFG["validation"]
N = 40


def _strain(strain, role, loc, ch, nuc, field_set="validation", spread=0.02, **means):
    rng = np.random.default_rng(zlib.crc32(f"{strain}{field_set}".encode()))
    d = {"strain": strain, "role": role, "expected_localisation": loc, "reporter_channel": ch,
         "field_set": field_set, "passed_filters": True, "flag_bg_outlier": False,
         "image_file": f"{strain}.nd2", "position_index": 2}
    df = pd.DataFrame([d] * N)
    for c in ("green", "red"):
        df[f"{c}_nuc_fraction"] = nuc + np.linspace(-spread, spread, N) if c == ch else np.nan
    for c in validate.CHANNELS:
        m = means.get(c, 0.0)
        df[f"{c}_mean"] = m + rng.normal(0, 1, N)
        df[f"{c}_mean_bgonly"] = df[f"{c}_mean"] + means.get("af", 0.0)
        df[f"{c}_exposure_group"] = f"{c} | 1 ms | c | l"
    return df


def _refs(cyto_nuc=0.30):
    parts = []
    for ch in ("green", "red"):
        parts += [_strain(f"SEM1-{ch}", "localisation_reference", "nucleus", ch, 0.50),
                  _strain(f"MSN5-{ch}", "localisation_reference", "nucleus", ch, 0.45),
                  _strain(f"ENO2-{ch}", "intensity_reference", "cytoplasm", ch, cyto_nuc),
                  _strain(f"PDR5-{ch}", "localisation_reference", "plasma_membrane", ch, 0.20)]
    return pd.concat(parts, ignore_index=True)


def test_correct_order_passes():
    out = validate.check_ordering(_refs(), V)
    # per channel: 2 nuclear x 1 cyto + 2 nuclear x 1 membrane + 1 cyto x 1 membrane = 5
    assert len(out) == 10
    assert (out["status"] == "PASS").all()
    assert out["required"].sum() == 8


def test_wrong_order_fails():
    out = validate.check_ordering(_refs(cyto_nuc=0.60), V)    # cytoplasm above nucleus
    nuc_vs_cyto = out[out["higher"].str.contains("nucleus") & out["lower"].str.contains("cytoplasm")]
    assert len(nuc_vs_cyto) == 4
    assert (nuc_vs_cyto["reason"] == "WRONG ORDER").all()
    assert (nuc_vs_cyto["status"] == "FAIL").all()


def test_cytoplasm_vs_membrane_is_report_only():
    out = validate.check_ordering(_refs(cyto_nuc=0.15), V)    # cytoplasm BELOW membrane (0.20)
    cm = out[out["higher"].str.contains("cytoplasm")]
    assert (cm["status"] == "NOT MET").all() and not cm["required"].any()
    assert "WRONG ORDER" in cm["reason"].iloc[0]
    assert (out.loc[out["required"], "status"] == "PASS").all()
    strict = {**V, "ordering_pairs": [{**p, "required": True} for p in V["ordering_pairs"]]}
    assert (validate.check_ordering(_refs(cyto_nuc=0.15), strict)
            .query("higher.str.contains('cytoplasm')", engine="python")["status"] == "FAIL").all()


def test_unresolved_depends_on_config():
    # MSN5 0.45 vs ENO2 0.44, both spread +-0.2: right order, CI clearly includes 0
    df = _refs()
    for s, nuc in (("MSN5-green", 0.45), ("ENO2-green", 0.44)):
        df.loc[df["strain"] == s, "green_nuc_fraction"] = nuc + np.linspace(-0.2, 0.2, N)
    strict = validate.check_ordering(df, V)
    row = strict[strict["higher"].str.startswith("MSN5-green")].iloc[0]
    assert row["difference"] == pytest.approx(0.01)
    assert row["ci_low"] < 0 < row["ci_high"]
    assert row["status"] == "FAIL" and "CI includes 0" in row["reason"]
    loose = validate.check_ordering(df, {**V, "require_resolved": False})
    assert loose[loose["higher"].str.startswith("MSN5-green")].iloc[0]["status"] == "UNRESOLVED"

def test_too_few_cells_fails():
    df = _refs()
    df = df[~((df["strain"] == "PDR5-green") & (df.index % N >= 5))]   # keep 5 cells
    out = validate.check_ordering(df, V)
    row = out[out["lower"].str.startswith("PDR5-green")].iloc[0]
    assert row["status"] == "FAIL" and "fewer" in row["reason"]


def test_bootstrap_ci_contains_true_difference():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 0.1, 200), rng.normal(0.5, 0.1, 200)
    d, lo, hi = validate.bootstrap_median_diff(a, b, 1000, 0.95, np.random.default_rng(1))
    assert lo < 0.5 < hi and d == pytest.approx(0.5, abs=0.05)


def _bg_table(by_val_bgonly):
    # AF = 30 in every channel, learned from TUNING background cells
    parts = [
        _strain("BY4741", "background", "none", "none", 0, "tuning", af=30.0),
        _strain("YDK901-1", "background", "none", "none", 0, "tuning", af=30.0),
        _strain("BY4741", "background", "none", "none", 0, "validation", af=by_val_bgonly),
        _strain("YDK901-1", "background", "none", "none", 0, "validation", af=30.0),
        _strain("G3 dim", "sample", "nucleus", "green", 0.5, green=250, red=0, bfp=300),
        _strain("G3 red", "sample", "nucleus", "red", 0.5, green=0, red=200, bfp=320),
    ]
    return pd.concat(parts, ignore_index=True)


def test_near_zero_passes_with_tuning_af():
    nz, info = validate.check_near_zero(_bg_table(31.0), CFG)
    assert info["af_tuning"]["green"] == pytest.approx(30.0, abs=0.5)
    by = nz[nz["strain"] == "BY4741"].set_index("channel")
    assert (by["status"] == "PASS").all()
    assert by.loc["green", "tolerance"] == pytest.approx(25.0, abs=0.5)   # 10% of 250
    assert by.loc["bfp", "tolerance"] == pytest.approx(30.0, abs=0.5)     # 10% of dimmest BFP 300


def test_near_zero_fails_when_validation_background_is_off():
    nz, _ = validate.check_near_zero(_bg_table(70.0), CFG)   # 40 counts left over
    by = nz[nz["strain"] == "BY4741"].set_index("channel")
    assert by.loc["red", "status"] == "FAIL"                 # tolerance 20
    assert by.loc["green", "status"] == "FAIL"               # tolerance 25


def test_usable_drops_tuning_filtered_and_outlier_cells():
    df = _refs()
    df.loc[0, "passed_filters"] = False
    df.loc[1, "flag_bg_outlier"] = True
    df.loc[2, "field_set"] = "tuning"
    assert len(validate.usable(df, "validation", drop_bg_outliers=True)) == len(df) - 3
    assert len(validate.usable(df, "validation")) == len(df) - 2      # outlier field kept


def test_main_exit_code(tmp_path):
    good = pd.concat([_refs(), _bg_table(31.0)], ignore_index=True)
    good.to_csv(tmp_path / "cells.csv", index=False)
    assert validate.main([str(tmp_path)]) == 0
    assert (tmp_path / "validation_report.json").exists()
    bad = pd.concat([_refs(cyto_nuc=0.60), _bg_table(31.0)], ignore_index=True)
    bad.to_csv(tmp_path / "cells.csv", index=False)
    assert validate.main([str(tmp_path)]) == 1


def test_only_membrane_strain_missing_fails_the_level():
    df = _refs()
    df.loc[df["strain"] == "PDR5-red", "passed_filters"] = False      # e.g. an empty well
    use = validate.usable(df, "validation")
    out = validate.check_ordering(use, V, expected=df)                 # missing_reference: report
    red_mem = out[(out["channel"] == "red") & out["lower"].str.contains("plasma_membrane")]
    assert (red_mem.loc[red_mem["lower"].str.startswith("PDR5"), "status"] == "MISSING").all()
    # PDR5-red was the ONLY red membrane strain: nothing compared -> the required pair FAILS
    assert (red_mem["reason"].str.contains("nothing compared", na=False)
            & (red_mem["status"] == "FAIL")).sum() == 1
    strict = validate.check_ordering(use, {**V, "missing_reference": "fail"}, expected=df)
    row = strict[strict["lower"].str.startswith("PDR5-red")].iloc[0]
    assert row["status"] == "FAIL" and row["n_lower"] == 0


def test_missing_strain_with_a_measured_partner_passes():
    df = pd.concat([_refs(), _strain("SNQ2-red", "localisation_reference", "plasma_membrane",
                                     "red", 0.2)], ignore_index=True)
    df.loc[df["strain"] == "SNQ2-red", "passed_filters"] = False
    out = validate.check_ordering(validate.usable(df, "validation"), V, expected=df)
    assert set(out["status"]) == {"PASS", "MISSING"}
    assert (out.loc[out["lower"].str.startswith("SNQ2-red"), "status"] == "MISSING").all()


def test_few_but_not_zero_cells_still_fails():
    df = _refs()
    df = df[~((df["strain"] == "PDR5-red") & (df.index % N >= 5))]   # 5 cells left
    out = validate.check_ordering(validate.usable(df, "validation"), V, expected=df)
    pdr5 = out[out["lower"].str.startswith("PDR5-red")]
    assert (pdr5.loc[pdr5["required"], "status"] == "FAIL").all()          # nucleus vs PDR5
    assert (pdr5.loc[~pdr5["required"], "status"] == "NOT MET").all()      # report-only pair


def test_near_zero_ignores_not_expressing_sample():
    # a clone with no signal (green ~1, background SD ~1) must not shrink the tolerance to ~0.1
    df = pd.concat([_bg_table(31.0),
                    _strain("G2 dark", "sample", "nucleus", "green", 0.5, green=1.0, red=0, bfp=300)],
                   ignore_index=True)
    nz, _ = validate.check_near_zero(df, CFG)
    by = nz[nz["strain"] == "BY4741"].set_index("channel")
    assert by.loc["green", "dimmest_sample"] == "G3 dim"
    assert by.loc["green", "tolerance"] == pytest.approx(25.0, abs=0.5)
    assert "G2 dark" in by.loc["green", "not_expressing_samples"]
    assert by.loc["red", "not_expressing_samples"] == ""
    assert (by["status"] == "PASS").all()
