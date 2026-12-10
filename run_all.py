"""
run_all.py — the whole pipeline in one command:

    1. run_pipeline.py   images -> cells.csv + run_log.json
    2. validate.py       held-out checks -> validation_report.json (+ validation_output.txt)
    3. analyse.py        tables, summary.txt and figures -> analysis[_<group>]/

Stops after step 1 if any field failed, and after step 2 if validation
failed (the analysis is not run on numbers that did not pass validation,
unless --force-analysis; the summary then carries a warning).

Usage (from Desktop\\claude):
    .\\yeast run_all.py . --group G3                 first run (~40 min on CPU)
    .\\yeast run_all.py . --group G3 --resume        reuse processed fields (~1 min)
    .\\yeast run_all.py .                            every group on the plate

Output folder: --out, default yeast_nd2_pipeline/results/plate (all groups)
or yeast_nd2_pipeline/results/<group> (with --group).
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

import analyse
import run_pipeline
import validate


class _Tee:
    """Write to the console and to a file at the same time."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _banner(text: str) -> None:
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72, flush=True)


def _figure_dir(adir: Path) -> Path:
    """analyse.py writes figures/ for one group and comparison/ for several: name the one just written."""
    dirs = [d for d in (adir / "figures", adir / "comparison") if d.is_dir()]
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else adir / "figures"


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nd2_dir", type=Path)
    ap.add_argument("--group", help="one group's samples + the shared controls (default: all groups)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    ap.add_argument("--resume", action="store_true", help="reuse fields already processed in --out")
    ap.add_argument("--force-analysis", action="store_true",
                    help="run the analysis even if validation fails (marked in the summary)")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    out = a.out or here / "results" / (a.group or "plate")
    cfg_args = ["--config", str(a.config)]

    _banner(f"STEP 1/3  PIPELINE  ->  {out}")
    args1 = [str(a.nd2_dir), "--out", str(out)] + cfg_args
    args1 += ["--group", a.group] if a.group else []
    args1 += ["--resume"] if a.resume else []
    rc = run_pipeline.main(args1)
    if rc != 0:
        _banner(f"STOPPED after step 1 (exit code {rc}): see messages above and "
                f"{out / 'run_log.json'}. Validation and analysis were NOT run.")
        return rc

    _banner("STEP 2/3  VALIDATION  (held-out fields only)")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "validation_output.txt", "w", encoding="utf-8") as f, \
            contextlib.redirect_stdout(_Tee(sys.stdout, f)):
        rc = validate.main([str(out)] + cfg_args)
    if rc != 0 and not a.force_analysis:
        _banner("STOPPED after step 2: VALIDATION FAILED. The analysis was NOT run.\n"
                f"Details: {out / 'validation_output.txt'}\n"
                "Use --force-analysis only to inspect the numbers, not to report them.")
        return rc
    validation_failed = rc != 0

    _banner("STEP 3/3  ANALYSIS AND FIGURES")
    args3 = [str(out)] + cfg_args
    args3 += ["--group", a.group] if a.group else []
    args3 += ["--no-plots"] if a.no_plots else []
    rc = analyse.main(args3)
    adir = out / ("analysis" + (f"_{a.group}" if a.group else ""))
    if validation_failed:
        s = adir / "summary.txt"
        if s.exists():
            s.write_text("!! VALIDATION FAILED FOR THIS RUN - numbers for inspection only, "
                         "not for reporting. See validation_output.txt.\n\n"
                         + s.read_text(encoding="utf-8"), encoding="utf-8")
    if rc != 0:
        _banner(f"STOPPED in step 3 (exit code {rc}).")
        return rc

    _banner(f"DONE in {time.perf_counter() - t0:.0f} s"
            + ("   (!! validation FAILED, analysis forced)" if validation_failed else "") + "\n"
            f"  cells and run log : {out}\n"
            f"  validation        : {out / 'validation_output.txt'}\n"
            f"  results summary   : {adir / 'summary.txt'}\n"
            f"  figures           : {_figure_dir(adir)}")
    return 1 if validation_failed else 0


if __name__ == "__main__":
    sys.exit(main())
