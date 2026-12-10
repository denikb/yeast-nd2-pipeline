"""run_all.py — order of steps and stopping, with the three steps replaced by stubs."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_all  # noqa: E402


@pytest.fixture
def steps(monkeypatch, tmp_path):
    calls, codes = [], {"pipeline": 0, "validate": 0, "analyse": 0}

    def stub(name):
        def f(argv):
            calls.append((name, argv))
            if name == "analyse":
                adir = Path(argv[0]) / "analysis_G3"
                adir.mkdir(parents=True, exist_ok=True)
                (adir / "summary.txt").write_text("results\n", encoding="utf-8")
            if name == "validate":
                print("VALIDATION OUTPUT LINE")
            return codes[name]
        return f

    monkeypatch.setattr(run_all.run_pipeline, "main", stub("pipeline"))
    monkeypatch.setattr(run_all.validate, "main", stub("validate"))
    monkeypatch.setattr(run_all.analyse, "main", stub("analyse"))
    return calls, codes, tmp_path


def _run(tmp_path, *extra):
    return run_all.main([".", "--out", str(tmp_path), "--group", "G3", *extra])


def test_all_three_steps_in_order(steps):
    calls, codes, tmp = steps
    assert _run(tmp, "--resume") == 0
    assert [c[0] for c in calls] == ["pipeline", "validate", "analyse"]
    assert "--resume" in calls[0][1] and "G3" in calls[0][1] and "G3" in calls[2][1]
    assert "VALIDATION OUTPUT LINE" in (tmp / "validation_output.txt").read_text(encoding="utf-8")


def test_failed_fields_stop_before_validation(steps):
    calls, codes, tmp = steps
    codes["pipeline"] = 1
    assert _run(tmp) == 1
    assert [c[0] for c in calls] == ["pipeline"]


def test_failed_validation_stops_before_analysis(steps):
    calls, codes, tmp = steps
    codes["validate"] = 1
    assert _run(tmp) == 1
    assert [c[0] for c in calls] == ["pipeline", "validate"]


def test_forced_analysis_is_marked(steps):
    calls, codes, tmp = steps
    codes["validate"] = 1
    assert _run(tmp, "--force-analysis") == 1                     # still not a success
    assert [c[0] for c in calls] == ["pipeline", "validate", "analyse"]
    s = (tmp / "analysis_G3" / "summary.txt").read_text(encoding="utf-8")
    assert s.startswith("!! VALIDATION FAILED")
