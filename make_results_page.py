"""
make_results_page.py - build a results page (Markdown, shown by GitHub) for one
group from a finished run. Every number on the page is read from the analysis
tables; nothing is typed in by hand, so rerunning this after a new analysis
keeps the page in step with the data.

Usage (from the pipeline folder):
    python make_results_page.py results/full --group G3

Writes, in the pipeline folder (or --dest):
    RESULTS_<group>.md          the page
    results_<group>/            summary.txt, validation_output.txt, the analysis
                                CSVs and the PNG figures the page shows
Large files (cells.csv, cache, images) are never copied.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = ["promoter_ratio", "clone_agreement", "expression", "ladder", "localisation",
          "bleedthrough", "background_strains", "noise", "settings_used"]
CHANNEL_NAME = {"green": "green (mNeonGreen)", "red": "red (mScarlet-I)", "bfp": "blue (TagBFP)"}
METRIC_NAME = {"mean": "raw", "bfp_ratio": "BFP-normalised"}

# Figure order and what each one shows. Findings are added from the data below.
FIGURES = [
    ("promoter_bars", "Synthetic promoter vs TEF1",
     "Left: mean fluorescence per cell of each construct (bar = mean of the two clones; "
     "circle and square = clone 1 and 2 with 95% CI). Green and red are on separate axes "
     "because their counts are not comparable. Right: synthetic / TEF ratio (unitless, so "
     "both colours share one axis); bar = pooled ratio, given only if the clones agree; "
     "dots = every clone-vs-clone ratio; dashed line = equal strength."),
    ("hist_expression", "Single-cell expression",
     "Distribution of mean fluorescence per cell for each clone, on a log axis (density, so "
     "clones with different n are comparable). Blue = synthetic, orange = TEF; solid = clone 1, "
     "dashed = clone 2. Cells at or below zero after background correction cannot be drawn "
     "on a log axis and are counted in the legend."),
    ("hist_normalised", "Cell-to-cell variation",
     "Each cell divided by its own clone's mean, so every curve is centred on 1 and the "
     "width shows the noise independent of brightness."),
    ("noise_cv2", "Expression noise per clone",
     "CV² (variance / mean²) per clone with 95% CI; filled = raw, open = BFP-normalised "
     "(TagBFP-positive cells only). n under each name."),
    ("cv2_vs_mean", "Noise vs expression level",
     "CV² against mean expression for every clone (coloured) and control strain (grey). "
     "Noise falls as expression rises, so a weaker promoter is expected to look noisier; "
     "compare promoters against this trend, not directly."),
    ("ladder", "Constructs vs the intensity ladder",
     "Total (integrated) fluorescence per cell, log axis, for the ladder strains (grey) and "
     "the constructs. No BFP normalisation (the controls carry no TagBFP). Saturated cells are "
     "excluded and counted on the bar."),
    ("localisation", "Nuclear localisation",
     "Median nuclear fraction per strain or clone with 95% CI; grey = references with their "
     "expected location, band = range of the nuclear references."),
]


def _f(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _ci(r, lo="ci_low", hi="ci_high", d=2):
    return f"{_f(r[lo], d)} – {_f(r[hi], d)}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _git_commit(repo: Path) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _unit(construct, clone) -> str:
    return f"{construct} #{clone}"


def load(run_dir: Path, group: str) -> dict:
    adir = run_dir / f"analysis_{group}"
    if not adir.is_dir():
        raise SystemExit(f"{adir} not found - run analyse.py (or run_all.py) with --group {group} first")
    t = {name: pd.read_csv(adir / f"{name}.csv") for name in TABLES if (adir / f"{name}.csv").exists()}
    for name in ("clone_agreement", "promoter_ratio", "expression", "localisation", "noise", "ladder"):
        if name in t and "clone" in t[name]:
            t[name]["clone"] = t[name]["clone"].astype("string").str.replace(r"\.0$", "", regex=True)
    for name in ("clone_agreement",):
        for c in ("clone_a", "clone_b"):
            t[name][c] = t[name][c].astype("string").str.replace(r"\.0$", "", regex=True)
    for name in ("promoter_ratio",):
        for c in ("test_clone", "reference_clone"):
            t[name][c] = t[name][c].astype("string").str.replace(r"\.0$", "", regex=True)

    def js(p):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {"adir": adir, "t": t, "alog": js(adir / "analysis_log.json"),
            "run": js(run_dir / "run_log.json"), "val": js(run_dir / "validation_report.json")}


# ---------------------------------------------------------------- sections --

def sec_provenance(d, group, repo) -> str:
    run, val, alog = d["run"], d["val"], d["alog"]
    code = (run.get("code_version") or {}).get("file_sha256_16", {}).get("combined", "–")
    v = ("**passed**" if val.get("passed") else "**FAILED**") if val else "not run"
    if val:
        v += (f" ({val.get('n_failed', 0)} failed, {val.get('n_unresolved', 0)} unresolved, "
              f"{val.get('n_report_only_not_met', 0)} report-only checks not met")
        miss = val.get("missing_reference_strains") or []
        v += f"; reference strains with no usable cells: {', '.join(miss)})" if miss else ")"
    rows = [
        ["Run finished", run.get("finished", "–").replace("T", " ")],
        ["Fields processed / failed", f"{run.get('n_fields_processed', '–')} / {len(run.get('failed_fields', []) or [])}"],
        ["Objects segmented / passing filters", f"{run.get('n_objects', '–')} / {run.get('n_passed_filters', '–')}"],
        ["Validation (held-out fields)", v],
        ["Pipeline code fingerprint", f"`{code}`"],
        ["Repository commit when this page was built", f"`{_git_commit(repo) or '–'}`"],
        ["cells.csv SHA-256", f"`{str(alog.get('cells_csv_sha256', '–'))[:16]}…`"],
    ]
    return "## About this run\n\n" + _table(["", ""], rows)


def sec_glance(d) -> str:
    """Three computed lines: promoter ratios, localisation, validation."""
    pr, loc, val = d["t"]["promoter_ratio"], d["t"]["localisation"], d["val"]
    lines = []
    pooled = pr[(pr["level"] == "pooled") & (pr["metric"] == "mean")]
    parts = [f"{r['channel']} **{_f(r['ratio'])}** ({_ci(r)})" for _, r in pooled.iterrows()
             if not pd.isna(r["ratio"])]
    if parts:
        lines.append("Synthetic / TEF1 expression (raw, pooled clones): " + ", ".join(parts) + ".")
    s = loc[loc["role"] == "sample"]
    if len(s):
        k = s["bracket"].astype(str).str.startswith("within/above").sum()
        lines.append(f"Nuclear localisation: {k} of {len(s)} clones lie within or above the nuclear references.")
    if val:
        lines.append("Validation on held-out fields: " + ("passed." if val.get("passed") else "**FAILED**."))
    return "**At a glance**\n\n" + "\n".join(f"- {x}" for x in lines)


def sec_promoter(d, group) -> tuple[str, list[str]]:
    pr, ag = d["t"]["promoter_ratio"], d["t"]["clone_agreement"]
    notes = []
    pooled = pr[pr["level"] == "pooled"]
    rows = []
    for _, r in pooled.iterrows():
        if pd.isna(r["ratio"]):
            val, ci = "not pooled", r["status"].replace("NOT POOLED: ", "")
        else:
            val, ci = f"**{_f(r['ratio'])}**", _ci(r)
        rows.append([CHANNEL_NAME.get(r["channel"], r["channel"]), METRIC_NAME.get(r["metric"], r["metric"]),
                     val, ci, f"{int(r['n_test'])} / {int(r['n_reference'])}"])
    out = ["## 1. Synthetic promoter vs TEF1\n",
           "Ratio = mean fluorescence per cell of the synthetic-promoter construct divided by "
           "the TEF1 construct, in the same colour. Clones are compared first; the ratio is "
           "pooled only when the two clones of every construct agree.\n",
           _table(["Colour", "Values", "Synthetic / TEF", "95% CI", "n cells (synthetic / TEF)"], rows)]

    pairs = pr[pr["level"] == "clone_pair"]
    if len(pairs):
        lo, hi = pairs["ratio"].min(), pairs["ratio"].max()
        out.append(f"\nAll {len(pairs)} clone-vs-clone ratios lie between {_f(lo)} and {_f(hi)}.")

    arows = []
    for _, r in ag.iterrows():
        flag = "**disagree**" if r["disagree"] else "agree"
        arows.append([r["construct"], METRIC_NAME.get(r["metric"], r["metric"]),
                      _f(r["ratio_a_over_b"]), _ci(r), f"{int(r['n_a'])} / {int(r['n_b'])}", flag])
        if r["disagree"]:
            notes.append(f"The two clones of {r['construct']} disagree in {METRIC_NAME.get(r['metric'])} "
                         f"values (clone {r['clone_a']} / clone {r['clone_b']} = {_f(r['ratio_a_over_b'])}, "
                         f"n {int(r['n_a'])} / {int(r['n_b'])}), so that ratio is not pooled.")
    out += ["\n<details><summary>Clone agreement (clone 1 / clone 2)</summary>\n",
            _table(["Construct", "Values", "Clone 1 / 2", "95% CI", "n", ""], arows),
            "\nClones count as disagreeing when the CI excludes 1 **and** they differ by more "
            "than the configured threshold.\n</details>"]
    return "\n".join(out), notes


def sec_ladder(d) -> tuple[str, list[str]]:
    lad = d["t"]["ladder"]
    notes, rows, saturated = [], [], []
    for _, r in lad.iterrows():
        name = r["name"] if r["kind"] == "ladder" else _unit(r["name"], r["clone"])
        sat = int(r["n_saturated_excluded"]) if not pd.isna(r["n_saturated_excluded"]) else 0
        order = "" if pd.isna(r["order_check"]) else str(r["order_check"])
        if "WRONG ORDER" in order:
            below = order.split(":")[0].lstrip("> ").strip()
            notes.append(f"**Intensity ladder, {r['channel']}:** {below} is brighter than {r['name']}, "
                         f"although the configured ladder expects {r['name']} > {below}.")
            order = "**" + order + "**"
        if sat:
            saturated.append(f"{r['name']} {sat}")
        rows.append([CHANNEL_NAME.get(r["channel"], r["channel"]), name,
                     f"{r['integrated_mean']:.3g}", f"{r['ci_low']:.3g} – {r['ci_high']:.3g}",
                     int(r["n"]), sat or "", order])
    if saturated:
        notes.append("Saturated cells were excluded (" + ", ".join(saturated)
                     + "), so these strains' ladder values are underestimates.")
    txt = ("## 2. Intensity ladder\n\nMean **total** fluorescence per cell (integrated, counts × pixels), "
           "compared within each colour.\n\n"
           + _table(["Colour", "Strain / clone", "Total per cell", "95% CI", "n", "Saturated excluded", "Order check"], rows))
    return txt, notes


def sec_localisation(d) -> str:
    loc = d["t"]["localisation"]
    s = loc[loc["role"] == "sample"]
    rows = [[CHANNEL_NAME.get(r["channel"], r["channel"]), r["unit"], _f(r["nuc_fraction_median"]),
             _ci(r), int(r["n"]), str(r["bracket"])] for _, r in s.iterrows()]
    refs = loc[loc["role"] != "sample"]
    rrows = [[CHANNEL_NAME.get(r["channel"], r["channel"]), r["strain"], r["expected_localisation"],
              _f(r["nuc_fraction_median"]), int(r["n"])] for _, r in refs.iterrows()]
    return ("## 3. Nuclear localisation\n\nMedian fraction of each cell's signal inside the nucleus, "
            "compared with reference strains of known location.\n\n"
            + _table(["Colour", "Clone", "Nuclear fraction", "95% CI", "n", "Compared with references"], rows)
            + "\n\n<details><summary>Reference strains</summary>\n\n"
            + _table(["Colour", "Strain", "Expected", "Nuclear fraction", "n"], rrows)
            + "\n</details>")


def sec_noise(d) -> tuple[str, list[str]]:
    nz = d["t"]["noise"]
    s = nz[nz["role"] == "sample"]
    notes, rows = [], []
    for _, r in s.iterrows():
        extra = []
        if int(r["n_nonpositive"]):
            extra.append(f"{int(r['n_nonpositive'])} cells ≤ 0")
        if int(r["n_bfp_negative_excluded"]):
            extra.append(f"{int(r['n_bfp_negative_excluded'])} BFP-negative left out")
        if bool(r["low_n"]):
            extra.append("**low n**")
        rows.append([CHANNEL_NAME.get(r["channel"], r["channel"]), r["unit"], METRIC_NAME.get(r["metric"], r["metric"]),
                     int(r["n"]), _f(r["cv"]), _ci(r, "cv_ci_low", "cv_ci_high"), _f(r["cv2"], 3), ", ".join(extra)])
    wide = s[(s["metric"] == "mean") & ((s["cv_ci_high"] - s["cv_ci_low"]) > 0.5)]
    for _, r in wide.iterrows():
        notes.append(f"{r['unit']} has only {int(r['n'])} usable cells; its noise estimate "
                     f"(CV {_f(r['cv'])}, CI {_ci(r, 'cv_ci_low', 'cv_ci_high')}) is too uncertain to interpret.")
    return ("## 4. Expression noise\n\nCV = SD / mean of per-cell fluorescence within a clone; "
            "CV² = variance / mean². n is given with every value.\n\n"
            + _table(["Colour", "Clone", "Values", "n", "CV", "CV 95% CI", "CV²", "Notes"], rows)), notes


def sec_controls(d) -> str:
    bt, bg = d["t"]["bleedthrough"], d["t"]["background_strains"]
    bt_rows = [[r["kind"], r["strain"], f"{r['from_channel']} → {r['to_channel']}",
                f"{100 * r['coefficient']:+.2f} %", "**warn**" if r["warn"] else "ok"] for _, r in bt.iterrows()]
    bg_rows = []
    names = [c[:-5] for c in bg.columns if c.endswith("_mean")]
    for _, r in bg.iterrows():
        bg_rows.append([CHANNEL_NAME.get(r["channel"], r["channel"])]
                       + [f"{_f(r[f'{n}_mean'], 1)} (n {int(r[f'{n}_n'])})" for n in names]
                       + [_f(r["z"], 1), "**disagree**" if r["disagree"] else "agree"])
    return ("## 5. Controls\n\n**Bleed-through** - signal appearing in another channel per unit of own signal "
            "(slope through the origin).\n\n"
            + _table(["Kind", "Strain", "Channels", "Coefficient", ""], bt_rows)
            + "\n\n**Background strains** - compared, not averaged "
            "(image-background-corrected, before autofluorescence subtraction).\n\n"
            + _table(["Colour"] + names + ["z", ""], bg_rows))


def sec_figures(d, group, rel: str) -> str:
    out = ["## Figures\n", "Each figure is also saved as an editable SVG in the analysis folder of the run."]
    for stem, title, text in FIGURES:
        png = f"{rel}/figures/{stem}_{group}.png"
        if not (d["adir"] / "figures" / f"{stem}_{group}.png").exists():
            continue
        out += [f"\n### {title}\n", f"![{title}]({png})\n", text]
    return "\n".join(out)


def sec_caveats(d, notes) -> str:
    val = d["val"]
    fixed = [
        "**Nuclear fraction is biased upward.** There is no nuclear stain; the nucleus is estimated as "
        "the brightest region of the reporter itself (capped at the expected nuclear size). Read nuclear "
        "fractions only against the reference strains, not as absolute percentages. For non-nuclear "
        "proteins the estimate is not meaningful.",
        "**BFP-normalised values use TagBFP-positive cells only** "
        f"(BFP above {_f(float(d['t']['settings_used'].iloc[0, 0]), 1)} counts, = 5 SD of the background strains). "
        "This rule was added after seeing the data, because cells without TagBFP gave meaningless ratios.",
        "**Noise depends on expression level.** A weaker promoter is expected to show a higher CV² "
        "for that reason alone; see *Noise vs expression level*.",
    ]
    if val and val.get("n_report_only_not_met"):
        fixed.append(f"Validation: {val['n_report_only_not_met']} report-only cytoplasm-vs-membrane checks "
                     "were not met - the method does not separate cytoplasm from membrane.")
    seen, uniq = set(), []
    for n in notes:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return "## Caveats\n\n" + "\n".join(f"- {n}" for n in uniq + fixed)


# ---------------------------------------------------------------------------

def build(run_dir: Path, group: str, dest: Path) -> Path:
    d = load(run_dir, group)
    rel = f"results_{group}"
    out_dir = dest / rel
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "figures").mkdir(parents=True)
    for p in sorted(d["adir"].glob("*.csv")) + [d["adir"] / "summary.txt"]:
        if p.exists():
            shutil.copy2(p, out_dir / p.name)
    if d["alog"]:  # local absolute paths are not published: keep only the file name
        alog = {**d["alog"], "cells_csv": Path(str(d["alog"].get("cells_csv", "cells.csv"))).name}
        (out_dir / "analysis_log.json").write_text(json.dumps(alog, indent=1), encoding="utf-8")
    if (run_dir / "validation_output.txt").exists():
        shutil.copy2(run_dir / "validation_output.txt", out_dir / "validation_output.txt")
    for p in sorted((d["adir"] / "figures").glob(f"*_{group}.png")):
        shutil.copy2(p, out_dir / "figures" / p.name)

    p_txt, n1 = sec_promoter(d, group)
    l_txt, n2 = sec_ladder(d)
    z_txt, n3 = sec_noise(d)
    page = "\n\n".join([
        f"# Results - {group}",
        "Generated by `make_results_page.py` from the analysis tables of one pipeline run; "
        "do not edit by hand - rerun the script after a new analysis. All CIs are 95% bootstrap "
        "intervals with cells resampled within each clone. Full numbers: "
        f"[`summary.txt`]({rel}/summary.txt) and the CSV tables in [`{rel}/`]({rel}/).",
        sec_glance(d),
        sec_provenance(d, group, dest),
        p_txt, l_txt, sec_localisation(d), z_txt, sec_controls(d),
        sec_caveats(d, n1 + n2 + n3),
        sec_figures(d, group, rel),
    ]) + "\n"
    md = dest / f"RESULTS_{group}.md"
    md.write_text(page, encoding="utf-8", newline="\n")
    return md


def main(argv=None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--group", required=True)
    ap.add_argument("--dest", type=Path, default=here, help="where RESULTS_<group>.md goes (default: pipeline folder)")
    a = ap.parse_args(argv)
    md = build(a.run_dir, a.group, a.dest)
    print(f"wrote {md} and {a.dest / ('results_' + a.group)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
