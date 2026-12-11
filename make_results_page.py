"""
make_results_page.py - build a results page (Markdown, shown by GitHub) from a
finished run, for one group or for all groups compared. Every number on the
page is read from the analysis tables; nothing is typed in by hand, so rerunning
this after a new analysis keeps the page in step with the data.

Usage (from the pipeline folder):
    python make_results_page.py results/full --group G3                 one group
    python make_results_page.py results/full --all [--highlight G3]     every group, compared

Writes, in the pipeline folder (or --dest):
    RESULTS_<group>.md / RESULTS_ALL.md     the page
    results_<group>/ / results_all/         summary.txt, validation_output.txt, the
                                            analysis CSVs and the PNG figures shown
The figures are box plots drawn by simple_plots.py from the run's cells.csv and the
analysis tables (the cells are checked against the tables first); the few listed in
RUN_FIGURES are copied from the run as plots.py drew them.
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

import analyse
import simple_plots

TABLES =["promoter_ratio", "clone_agreement", "expression", "ladder", "localisation",
          "bleedthrough", "background_strains", "noise", "settings_used"]
CHANNEL_NAME = {"green": "green (mNeonGreen)", "red": "red (mScarlet-I)", "bfp": "blue (TagBFP)"}
METRIC_NAME = {"mean": "raw", "bfp_ratio": "BFP-normalised"}

# Figure order and what each one shows. Findings are added from the data below. Every figure
# is drawn by simple_plots.py, except those in RUN_FIGURES, which are copied from the run.
FIGURES = [
    ("promoter_strength", "Synthetic promoter vs TEF1",
     "Every synthetic cell divided by the TEF1 average of the same colour, raw and with each cell "
     "divided by its own TagBFP first (TagBFP-positive cells only). Box = the middle half of the cells, "
     "line = the median cell, whiskers 10th-90th percentile; dots = each synthetic clone against each "
     "TEF1 clone. Number = both clones pooled, or the range of the clone-by-clone values where they "
     "cannot be pooled. Dashed line: TEF1 = 1."),
    ("brightness", "Brightness per clone",
     "Mean fluorescence of every cell, both clones of a construct together; dots = each clone's "
     "average, number = the average over the clones. Green and red counts are not comparable, so "
     "compare within one colour."),
    ("spread", "Cell-to-cell variation",
     "Every cell divided by its own clone's average, one box per clone, so a taller box means cells "
     "that differ more. Number = the spread (CV = SD / mean, as %). Unitless, so both colours compare."),
    ("noise_vs_brightness", "Noise vs brightness",
     "CV² of every clone against its average brightness, both on log axes, with the reference strains "
     "in grey. Dashed line = slope -1, the trend expected if expression level alone set the noise: "
     "dimmer clones vary more, so compare promoters against the line, not directly."),
    ("cv2_vs_mean", "Noise vs expression level",
     "CV² against mean expression for every clone (green or red, clone 2 darker; circle = synthetic, "
     "square = TEF) and control strain (grey). "
     "Noise falls as expression rises, so a weaker promoter is expected to look noisier; "
     "compare promoters against this trend, not directly."),
    ("reference_strains", "Constructs vs the intensity ladder",
     "Total (integrated) fluorescence of every cell of each construct next to the intensity-ladder "
     "strains (dashed), brightest first. No BFP normalisation (the ladder strains carry no TagBFP). "
     "Saturated cells are excluded; the caption counts them."),
    ("nucleus", "Nuclear localisation",
     "Nuclear fraction of every cell: the constructs (solid; dots = each clone's median) against the "
     "reference strains of known location (dashed); band = range of the nuclear references' medians."),
]
RUN_FIGURES = {"cv2_vs_mean", "overview", "compare_cv2_vs_mean"}   # copied, as plots.py drew them


def _f(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _ci(r, lo="ci_low", hi="ci_high", d=2):
    if pd.isna(r[lo]) and pd.isna(r[hi]):
        return "–"
    return f"{_f(r[lo], d)} – {_f(r[hi], d)}"


def _num(x) -> str:
    """Readable count: 13,234 / 491 / 87.1 / 0.38."""
    if x is None or pd.isna(x):
        return "–"
    a = abs(x)
    return f"{x:,.0f}" if a >= 100 else f"{x:.1f}" if a >= 1 else f"{x:.2f}"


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
    return _read(adir, run_dir)


def _read(adir: Path, run_dir: Path) -> dict:
    names = TABLES + ["expression_status"]
    t = {name: pd.read_csv(adir / f"{name}.csv") for name in names if (adir / f"{name}.csv").exists()}
    for df in t.values():
        for c in ("clone", "clone_a", "clone_b", "test_clone", "reference_clone"):
            if c in df:
                df[c] = df[c].astype("string").str.replace(r"\.0$", "", regex=True)
        for c in ("expressing", "disagree", "low_n", "warn"):
            if c in df:
                df[c] = df[c].astype(str).str.lower().eq("true")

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
    ]
    exc = run.get("excluded_fields") or []
    if exc:
        by_reason: dict[str, list[str]] = {}
        for e in exc:
            by_reason.setdefault(e["reason"], []).append(f"{e['well']} position {e['position_index']}")
        rows.append(["Fields left out (config `excluded_fields`)",
                     f"{len(exc)}: " + "; ".join(f"{', '.join(w)} - {why}" for why, w in by_reason.items())])
    if run.get("background_outliers"):
        keep = not (run.get("config", {}).get("qc", {}).get("bg_outlier", {}).get("affects_passed_filters", False))
        rows.append(["Fields with abnormal background",
                     f"{len(run['background_outliers'])} (flagged; left out of the autofluorescence estimate"
                     + (", cells otherwise kept)" if keep else " and of all analyses)")])
    rows += [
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


def _figures_note(rel: str, figures) -> str:
    copied = [f"*{title}*" for stem, title, _ in figures if stem in RUN_FIGURES]
    return ("Box plots drawn by `simple_plots.py` from the single cells of the run (`cells.csv`, too large "
            f"to publish) and the tables in [`{rel}/`]({rel}/); every clone's cell count and mean were checked "
            "against the tables first"
            + (f". Except {' and '.join(copied)}, the run's own figure{'s' if len(copied) > 1 else ''}" if copied else "")
            + ". The run's analysis folder also keeps the detailed figures of `plots.py`, as PNG and editable SVG.")


def sec_figures(fig_dir: Path, group, rel: str) -> str:
    shown = [(stem, title, text) for stem, title, text in FIGURES if (fig_dir / f"{stem}_{group}.png").exists()]
    out = ["## Figures\n", _figures_note(rel, shown)]
    for stem, title, text in shown:
        out += [f"\n### {title}\n", f"![{title}]({rel}/figures/{stem}_{group}.png)\n", text]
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


# ------------------------------------------------------ all groups compared --

COMPARE_FIGURES = [
    ("compare_overview", "Overview",
     "Green and red side by side, one box of single cells per construct or clone: synthetic ÷ TEF1 per "
     "group, brightness per cell, spread within each clone and nuclear fraction. The figures below give "
     "the details."),
    ("overview", "Overview, detailed",
     "A: synthetic / TEF1 per group (unitless; raw filled, BFP-normalised open; a grey triangle where "
     "a clone does not express, x where clones disagree). B-C: mean per cell of every clone, log axis, "
     "one colour per panel because green and red counts are not comparable. D-E: noise against "
     "expression level. F: nuclear fraction of every clone against the reference strains. B-F: green "
     "or red by reporter, clone 2 darker, synthetic filled, TEF hollow."),
    ("compare_promoter_strength", "Synthetic / TEF1 per group",
     "Every synthetic cell divided by the TEF1 average of the same group and colour, raw and ÷ TagBFP; "
     "dots = each synthetic clone against each TEF1 clone. Number = the pooled ratio where the clones can "
     "be pooled, else the range of the clone-by-clone values. Unitless, so groups and colours compare."),
    ("compare_brightness", "Expression per clone",
     "Mean fluorescence of every cell per construct and group (S = synthetic, T = TEF1, both clones "
     "together; dots = each clone's average). Dashed: not above background. Compare within one colour."),
    ("compare_spread", "Cell-to-cell variation",
     "Every cell divided by its clone's average, one box per clone (S1, S2, T1, T2); number = the spread "
     "(CV = SD / mean, as %). One scale for every group and colour."),
    ("compare_noise_vs_brightness", "Noise vs brightness",
     "CV² of every clone against its average brightness, both on log axes; the highlighted group ringed "
     "and named, the reference strains grey. Dashed line = slope -1, the trend expected if expression "
     "level alone set the noise."),
    ("compare_cv2_vs_mean", "Noise vs expression level",
     "Every clone (green or red, clone 2 darker; synthetic filled, TEF hollow; shape = group) and the "
     "control strains (grey). Noise falls as "
     "expression rises, so compare promoters against this trend."),
    ("compare_reference_strains", "Constructs vs the intensity ladder",
     "Total (integrated) fluorescence of every cell of each construct next to the intensity-ladder "
     "strains (dashed), brightest first."),
    ("compare_nucleus", "Nuclear localisation",
     "Nuclear fraction of every cell, constructs against the reference strains of known location "
     "(dashed); band = range of the nuclear references' medians."),
]


def load_all(run_dir: Path) -> dict:
    adir = run_dir / "analysis"
    if not (adir / "comparison").is_dir():
        raise SystemExit(f"{adir / 'comparison'} not found - run run_all.py (or analyse.py) without "
                         "--group on a run that holds every group first")
    d = _read(adir, run_dir)
    gs = adir / "comparison" / "groups_summary.csv"
    d["groups_summary"] = pd.read_csv(gs) if gs.exists() else pd.DataFrame()
    e = d["t"]["expression"]
    d["groups"] = sorted(e.loc[e["role"] == "sample", "group"].astype(str).unique())
    d["settings"] = d["alog"].get("analysis_settings", {})
    return d


def _why(status) -> str:
    s = "" if pd.isna(status) else str(status)
    return s.replace("NOT POOLED: ", "") or "–"


def _dark_set(d) -> set:
    st = d["t"].get("expression_status", pd.DataFrame())
    if st.empty:
        return set()
    return {(r["group"], r["construct"], r["clone"]) for _, r in st[~st["expressing"]].iterrows()}


def sec_glance_all(d) -> str:
    pr, val = d["t"]["promoter_ratio"], d["val"]
    pooled = pr[(pr["level"] == "pooled") & (pr["metric"] == "mean")]
    chans = [c for c in ("green", "red") if (pooled["channel"] == c).any()]
    rows = []
    for g in d["groups"]:
        row = [g]
        for ch in chans:
            p = pooled[(pooled["group"] == g) & (pooled["channel"] == ch)]
            if p.empty:
                row.append("–")
            elif pd.isna(p.iloc[0]["ratio"]):
                row.append(f"no ratio ({_why(p.iloc[0]['status'])})")
            else:
                row.append(f"**{_f(p.iloc[0]['ratio'], 3)}** ({_ci(p.iloc[0], d=3)})")
        rows.append(row)
    lines = ["Synthetic / TEF1 expression (raw, pooled clones, 95% CI):\n",
             _table(["Group"] + [CHANNEL_NAME[c] for c in chans], rows), ""]
    ok = pooled[pooled["ratio"].notna()]
    if len(ok):
        below = (ok["ci_high"] < 1).all()
        lines.append(f"- {len(ok)} pooled ratios could be measured, from {_f(ok['ratio'].min(), 3)} to "
                     f"{_f(ok['ratio'].max(), 3)}"
                     + ("; every one is below 1 with its whole CI, so the synthetic promoter is weaker "
                        "than TEF1 wherever both could be compared." if below else "."))
    st = d["t"].get("expression_status", pd.DataFrame())
    if len(st):
        dark = st[~st["expressing"]]
        lines.append(f"- {len(dark)} of {len(st)} clones are **not expressing** their reporter "
                     "(see section 2); no ratio, noise or localisation is given for them.")
    if val:
        lines.append("- Validation on held-out fields: " + ("passed." if val.get("passed") else "**FAILED**."))
    return "**At a glance**\n\n" + "\n".join(lines)


def sec_ratio_all(d) -> str:
    pr, ag = d["t"]["promoter_ratio"], d["t"]["clone_agreement"]
    rows = []
    for _, r in pr[pr["level"] == "pooled"].iterrows():
        if pd.isna(r["ratio"]):
            val, ci, st = "–", "–", _why(r["status"])
        else:
            val, ci, st = f"**{_f(r['ratio'], 3)}**", _ci(r, d=3), "pooled (clones agree)"
        rows.append([r["group"], CHANNEL_NAME.get(r["channel"], r["channel"]),
                     METRIC_NAME.get(r["metric"], r["metric"]), val, ci,
                     f"{int(r['n_test'])} / {int(r['n_reference'])}", st])
    arows = []
    for _, r in ag.iterrows():
        note = "" if pd.isna(r.get("note", np.nan)) else str(r.get("note", ""))
        flag = note or ("**disagree**" if r["disagree"] else "agree")
        arows.append([r["group"], r["construct"], METRIC_NAME.get(r["metric"], r["metric"]),
                      _f(r["ratio_a_over_b"]), _ci(r), f"{int(r['n_a'])} / {int(r['n_b'])}", flag])
    return ("## 1. Synthetic promoter vs TEF1, per group\n\n"
            "Ratio = mean fluorescence per cell of the synthetic-promoter construct divided by the TEF1 "
            "construct of the same group and colour. A ratio is unitless, so groups and colours compare "
            "directly. It is pooled over clones only when all four clones express and the two clones of "
            "each construct agree.\n\n"
            + _table(["Group", "Colour", "Values", "Synthetic / TEF", "95% CI", "n cells (synthetic / TEF)",
                      "Status"], rows)
            + "\n\n<details><summary>Clone agreement (clone 1 / clone 2)</summary>\n\n"
            + _table(["Group", "Construct", "Values", "Clone 1 / 2", "95% CI", "n", ""], arows)
            + "\n\nClones count as disagreeing when the CI excludes 1 **and** they differ by more than "
              "the configured threshold.\n</details>")


def sec_expression_all(d) -> tuple[str, list[str]]:
    e, dark, notes = d["t"]["expression"], _dark_set(d), []
    s = e[(e["role"] == "sample") & (e["metric"] == "mean")]
    rows = []
    for _, r in s.iterrows():
        note = []
        if (r["group"], r["construct"], r["clone"]) in dark:
            note.append("**not expressing**")
        if r["low_n"]:
            note.append("**low n**")
        rows.append([r["group"], CHANNEL_NAME.get(r["channel"], r["channel"]), r["promoter"], r["clone"],
                     int(r["n"]), _num(r["mean"]), f"{_num(r['ci_low'])} – {_num(r['ci_high'])}", ", ".join(note)])
    spread = []
    for ch in ("green", "red"):
        for prom in s["promoter"].dropna().unique():
            q = s[(s["channel"] == ch) & (s["promoter"] == prom)]
            q = q[np.array([(g, c, k) not in dark for g, c, k in zip(q["group"], q["construct"], q["clone"])],
                           dtype=bool)]
            per_group = q.groupby("group")["mean"].mean()
            if len(per_group) >= 2 and per_group.min() > 0:
                spread.append((ch, prom, per_group))
    between = []
    for ch, prom, pg in spread:
        k = pg.max() / pg.min()
        if k >= 3:
            between.append(f"**{prom}, {ch}: {k:.0f}-fold** between groups ("
                           + ", ".join(f"{g} {_num(v)}" for g, v in pg.items()) + ")")
    st = d["t"].get("expression_status", pd.DataFrame())
    k_sd = float(d["settings"].get("expressing_sd", float("nan")))
    bfp_min = float(d["t"]["settings_used"]["bfp_positive_min_bfp_mean"].iloc[0])
    dark_rows = []
    for _, r in st[~st["expressing"]].iterrows() if len(st) else []:
        why = (f"TagBFP also at background ({r['bfp_median']:.0f}): probably few or no real cells"
               if r["bfp_median"] < bfp_min else f"cells carry TagBFP ({r['bfp_median']:.0f}): the reporter is dark")
        dark_rows.append([r["group"], r["construct"], r["clone"], r["strain"], int(r["n"]),
                          _f(r["median"], 1), _f(r["threshold"], 1), why])
    txt = ("## 2. Expression per clone\n\nMean fluorescence per cell (background- and "
           "autofluorescence-corrected counts). Compare within a colour only: green and red counts are "
           "not on the same scale.\n\n"
           + _table(["Group", "Colour", "Promoter", "Clone", "n", "Mean per cell", "95% CI", ""], rows))
    if between:
        txt += ("\n\n**Same construct, different groups.** Mean per cell of the expressing clones differs "
                "far beyond the CIs between groups:\n\n" + "\n".join(f"- {b}" for b in between)
                + "\n\nEach ratio in section 1 divides by its own group's TEF1 construct, so a group with "
                  "an unusually bright or dim TEF1 gets a correspondingly lower or higher ratio.")
    if dark_rows:
        txt += ("\n\n**Not expressing.** A clone is called not expressing when its median is below "
                f"{k_sd:g} SD of the background strains' single cells in its colour (the same cut-off as for "
                "TagBFP-positive cells). This rule was added after the first whole-plate run showed clones "
                "with no signal at all.\n\n"
                + _table(["Group", "Construct", "Clone", "Strain", "n", "Median", "Threshold", ""], dark_rows))
    return txt, notes


def sec_localisation_all(d) -> tuple[str, list[str]]:
    loc, notes = d["t"]["localisation"], []
    s = loc[loc["role"] == "sample"]
    refs = loc[loc["role"] != "sample"]
    rows = []
    for g in d["groups"]:
        for ch in ("green", "red"):
            q = s[(s["group"] == g) & (s["channel"] == ch)]
            if q.empty:
                continue
            ok = q[q["expressing"]] if "expressing" in q else q
            k = ok["bracket"].astype(str).str.startswith("within/above").sum()
            rng = (f"{_f(ok['nuc_fraction_median'].min())} – {_f(ok['nuc_fraction_median'].max())}"
                   if len(ok) else "–")
            rows.append([g, CHANNEL_NAME[ch], f"{k} of {len(ok)}", rng])
    flagged, lim = [], {}
    for ch in ("green", "red"):
        non = refs.loc[(refs["channel"] == ch) & (refs["expected_localisation"] != "nucleus"), "nuc_fraction_median"]
        nuc = refs.loc[(refs["channel"] == ch) & (refs["expected_localisation"] == "nucleus"), "nuc_fraction_median"]
        if non.empty or nuc.empty:
            continue
        lim[ch] = (non.max(), nuc.min())
        q = s[(s["channel"] == ch) & s["nuc_fraction_median"].notna()]
        for (g, c), x in q.groupby(["group", "construct"]):
            m = x["nuc_fraction_median"].mean()
            if m < (non.max() + nuc.min()) / 2:
                flagged.append((g, c, m, ", ".join(sorted(x["expected_localisation"].astype(str).unique()))))
    note = ""
    if flagged:
        exp = sorted({f[3] for f in flagged})
        note = ("\n\n**Not nuclear: " + ", ".join(f"{g} {c} ({_f(m)})" for g, c, m, _ in flagged) + ".** "
                "These constructs' clones sit closer to the non-nuclear references ("
                + ", ".join(f"{ch} up to {_f(v[0])}" for ch, v in lim.items()) + ") than to the nuclear ones ("
                + ", ".join(f"{ch} from {_f(v[1])}" for ch, v in lim.items()) + "), although the sample sheet "
                f"lists them as '{', '.join(exp)}'. Either they are not nuclear-targeted (then the sample sheet "
                "should say so) or their nuclear signal is missing.")
        notes.append("Some constructs are not nuclear although the sample sheet expects it - see section 3: "
                     + ", ".join(f"{g} {c}" for g, c, _, _ in flagged) + ".")
    full = [[r["group"], CHANNEL_NAME.get(r["channel"], r["channel"]), r["unit"], _f(r["nuc_fraction_median"]),
             _ci(r), int(r["n"]), str(r["bracket"])] for _, r in s.iterrows()]
    rrows = [[CHANNEL_NAME.get(r["channel"], r["channel"]), r["strain"], r["expected_localisation"],
              _f(r["nuc_fraction_median"]), int(r["n"])] for _, r in refs.iterrows()]
    return ("## 3. Nuclear localisation\n\nExpressing clones whose median nuclear fraction lies within or "
            "above the nuclear reference strains of the same colour.\n\n"
            + _table(["Group", "Colour", "Nuclear clones", "Nuclear fraction (range)"], rows) + note
            + "\n\n<details><summary>Every clone</summary>\n\n"
            + _table(["Group", "Colour", "Clone", "Nuclear fraction", "95% CI", "n", "Compared with references"], full)
            + "\n</details>\n\n<details><summary>Reference strains</summary>\n\n"
            + _table(["Colour", "Strain", "Expected", "Nuclear fraction", "n"], rrows)
            + "\n</details>"), notes


def sec_noise_all(d) -> tuple[str, list[str]]:
    nz = d["t"]["noise"]
    s = nz[nz["role"] == "sample"]
    rows, notes = [], []
    for _, r in s.iterrows():
        if "expressing" in r and not r["expressing"]:
            rows.append([r["group"], CHANNEL_NAME.get(r["channel"], r["channel"]), r["unit"],
                         METRIC_NAME.get(r["metric"], r["metric"]), int(r["n"]), "–", "–", "not expressing"])
            continue
        extra = ["**low n**"] if r["low_n"] else []
        if int(r["n_bfp_negative_excluded"]):
            extra.append(f"{int(r['n_bfp_negative_excluded'])} BFP-negative left out")
        rows.append([r["group"], CHANNEL_NAME.get(r["channel"], r["channel"]), r["unit"],
                     METRIC_NAME.get(r["metric"], r["metric"]), int(r["n"]), _f(r["cv2"], 3),
                     _ci(r, "cv2_ci_low", "cv2_ci_high", 3), ", ".join(extra)])
    wide = s[(s["metric"] == "mean") & ((s["cv_ci_high"] - s["cv_ci_low"]) > 0.5)]
    for _, r in wide.iterrows():
        notes.append(f"{r['group']} {r['unit']} has only {int(r['n'])} usable cells; its noise estimate "
                     f"(CV² {_f(r['cv2'], 2)}) is too uncertain to interpret.")
    ok = s[(s["metric"] == "mean") & s["cv2"].notna()]
    too_few = set(zip(wide["group"], wide["unit"]))
    ok = ok[np.array([(g, u) not in too_few for g, u in zip(ok["group"], ok["unit"])], dtype=bool)]
    head = (f"Raw CV² of the expressing clones lies between {_f(ok['cv2'].min(), 3)} and {_f(ok['cv2'].max(), 3)}"
            " (clones with too few cells excluded from this range).\n\n" if len(ok) else "")
    return ("## 4. Expression noise\n\nCV² = variance / mean² of per-cell fluorescence within a clone; "
            "a weaker promoter is expected to look noisier for that reason alone.\n\n" + head
            + "<details><summary>Every clone</summary>\n\n"
            + _table(["Group", "Colour", "Clone", "Values", "n", "CV²", "95% CI", ""], rows)
            + "\n</details>"), notes


def sec_ladder_all(d) -> tuple[str, list[str]]:
    lad = d["t"]["ladder"]
    notes, rows, saturated = [], [], []
    for _, r in lad.iterrows():
        sample = r["kind"] != "ladder"
        name = _unit(r["name"], r["clone"]) if sample else r["name"]
        sat = int(r["n_saturated_excluded"]) if not pd.isna(r["n_saturated_excluded"]) else 0
        order = "" if pd.isna(r["order_check"]) else str(r["order_check"])
        if "WRONG ORDER" in order:
            below = order.split(":")[0].lstrip("> ").strip()
            notes.append(f"**Intensity ladder, {r['channel']}:** {below} is brighter than {r['name']}, "
                         f"although the configured ladder expects {r['name']} > {below}.")
            order = "**" + order + "**"
        if sat:
            saturated.append(f"{r['name']} {sat}")
        tag = "not expressing" if sample and not r.get("expressing", True) else ""
        rows.append([r["group"] if sample else "ladder", CHANNEL_NAME.get(r["channel"], r["channel"]), name,
                     _num(r["integrated_mean"]), f"{_num(r['ci_low'])} – {_num(r['ci_high'])}", int(r["n"]),
                     sat or "", " ".join(x for x in (order, tag) if x)])
    if saturated:
        notes.append("Saturated cells were excluded (" + ", ".join(saturated)
                     + "), so these strains' ladder values are underestimates.")
    return ("## 5. Intensity ladder\n\nMean **total** fluorescence per cell (integrated), compared within "
            "each colour.\n\n<details><summary>Every strain and clone</summary>\n\n"
            + _table(["Group", "Colour", "Strain / clone", "Total per cell", "95% CI", "n", "Saturated excluded", ""], rows)
            + "\n</details>"), notes


def sec_caveats_all(d, notes) -> str:
    e, run = d["t"]["expression"], d["run"]
    low = e[(e["role"] == "sample") & (e["metric"] == "mean") & e["low_n"]]
    extra = []
    if len(low):
        extra.append("Clones with fewer than "
                     f"{d['settings'].get('min_cells_per_clone', '?')} usable cells: "
                     + ", ".join(f"{r['group']} {r['construct']} #{r['clone']} (n = {int(r['n'])})" for _, r in low.iterrows())
                     + ".")
    exc = run.get("excluded_fields") or []
    if exc:
        extra.append(f"{len(exc)} fields were left out by the config (`excluded_fields`), each with its reason "
                     "in the run log: " + "; ".join(f"{x['well']} position {x['position_index']}" for x in exc)
                     + ". Their wells keep their other fields.")
    val = d["val"]
    miss = (val or {}).get("missing_reference_strains") or []
    if miss:
        extra.append(f"Reference strain(s) with no usable cells: {', '.join(miss)}; the validation checks "
                     "that need them could not be run.")
    if val and val.get("n_report_only_not_met"):
        extra.append(f"Validation: {val['n_report_only_not_met']} report-only cytoplasm-vs-membrane checks were "
                     "not met - the method does not separate cytoplasm from membrane.")
    fixed = [
        "**Not expressing** is a rule added after seeing the data (section 2); a clone just under the "
        "threshold may be weak rather than dark - check its histogram.",
        "**Nuclear fraction is biased upward.** There is no nuclear stain; the nucleus is estimated as the "
        "brightest region of the reporter itself. Read it only against the reference strains.",
        "**BFP-normalised values use TagBFP-positive cells only** "
        f"(BFP above {_f(float(d['t']['settings_used']['bfp_positive_min_bfp_mean'].iloc[0]), 1)} counts, "
        "= 5 SD of the background strains), a rule also added after seeing the data.",
        "**Noise depends on expression level**; compare promoters against the trend in *Noise vs expression level*.",
    ]
    seen, uniq = set(), []
    for n in notes + extra + fixed:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return "## Caveats\n\n" + "\n".join(f"- {n}" for n in uniq)


def sec_figures_all(fig_dir: Path, rel: str) -> str:
    shown = [(stem, title, text) for stem, title, text in COMPARE_FIGURES if (fig_dir / f"{stem}.png").exists()]
    out = ["## Figures\n", _figures_note(rel, shown)]
    for stem, title, text in shown:
        out += [f"\n### {title}\n", f"![{title}]({rel}/figures/{stem}.png)\n", text]
    return "\n".join(out)


def _copy_small_files(d, run_dir: Path, out_dir: Path, figure_dir: Path, figures: list[str]) -> None:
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
    for name in figures:                         # PNG only; the run's SVGs stay in the run
        if (figure_dir / name).exists():
            shutil.copy2(figure_dir / name, out_dir / "figures" / name)


def _cells(run_dir: Path, settings: dict) -> pd.DataFrame | None:
    """The run's cells that the analysis used (passed the filters, in its field sets), or None
    if the run has no cells.csv (then only the figures that need no single cells are drawn)."""
    csv = run_dir / "cells.csv"
    if not csv.exists():
        return None
    cells = analyse.load_cells(csv)
    if "field_sets" in settings:
        return analyse.usable(cells, settings)
    return cells[cells["passed_filters"].astype(bool)] if "passed_filters" in cells else cells


def build_all(run_dir: Path, dest: Path, highlight: str | None = None) -> Path:
    d = load_all(run_dir)
    if len(d["groups"]) < 2:
        raise SystemExit(f"{d['adir']} holds {d['groups'] or 'no'} group(s) only - use --group instead")
    if highlight and highlight not in d["groups"]:
        raise SystemExit(f"--highlight {highlight}: not one of {', '.join(d['groups'])}")
    rel = "results_all"
    out_dir = dest / rel
    _copy_small_files(d, run_dir, out_dir, d["adir"] / "comparison",
                      [f"{s}.png" for s, _, _ in COMPARE_FIGURES if s in RUN_FIGURES])
    simple_plots.draw_all(d["t"], d["settings"], d["groups"], out_dir / "figures",
                          cells=_cells(run_dir, d["settings"]), highlight=highlight)
    gs = d["adir"] / "comparison" / "groups_summary.csv"
    if gs.exists():
        shutil.copy2(gs, out_dir / gs.name)

    e_txt, n1 = sec_expression_all(d)
    l_txt, n2 = sec_localisation_all(d)
    z_txt, n3 = sec_noise_all(d)
    lad_txt, n4 = sec_ladder_all(d)
    page = "\n\n".join([
        f"# Results - all groups ({', '.join(d['groups'])})",
        "Generated by `make_results_page.py --all` from the analysis tables of one whole-plate pipeline "
        "run; do not edit by hand - rerun the script after a new analysis. All CIs are 95% bootstrap "
        "intervals with cells resampled within each clone. Full numbers: "
        f"[`summary.txt`]({rel}/summary.txt), [`groups_summary.csv`]({rel}/groups_summary.csv) and the CSV "
        f"tables in [`{rel}/`]({rel}/).",
        sec_glance_all(d),
        next((f"![Overview]({rel}/figures/{p})" for p in ("compare_overview.png", "overview.png")
              if (out_dir / "figures" / p).exists()), ""),
        sec_provenance(d, "all", dest),
        sec_ratio_all(d), e_txt, l_txt, z_txt, lad_txt, sec_controls(d).replace("## 5. Controls", "## 6. Controls"),
        sec_caveats_all(d, n1 + n2 + n3 + n4),
        sec_figures_all(out_dir / "figures", rel),
    ]) + "\n"
    md = dest / "RESULTS_ALL.md"
    md.write_text(page.replace("\n\n\n\n", "\n\n"), encoding="utf-8", newline="\n")
    return md


# ---------------------------------------------------------------------------

def build(run_dir: Path, group: str, dest: Path) -> Path:
    d = load(run_dir, group)
    rel = f"results_{group}"
    out_dir = dest / rel
    _copy_small_files(d, run_dir, out_dir, d["adir"] / "figures",
                      [f"{s}_{group}.png" for s, _, _ in FIGURES if s in RUN_FIGURES])
    settings = d["alog"].get("analysis_settings", {})
    simple_plots.draw_group(d["t"], settings, group, out_dir / "figures", cells=_cells(run_dir, settings))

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
        sec_figures(out_dir / "figures", group, rel),
    ]) + "\n"
    md = dest / f"RESULTS_{group}.md"
    md.write_text(page, encoding="utf-8", newline="\n")
    return md


def main(argv=None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--group", help="one group: RESULTS_<group>.md")
    which.add_argument("--all", action="store_true", help="every group compared: RESULTS_ALL.md")
    ap.add_argument("--dest", type=Path, default=here, help="where the page goes (default: pipeline folder)")
    ap.add_argument("--highlight", help="with --all: the group drawn heavier and named in the figures, e.g. G3")
    a = ap.parse_args(argv)
    if a.highlight and not a.all:
        ap.error("--highlight goes with --all")
    if a.all:
        md = build_all(a.run_dir, a.dest, highlight=a.highlight)
        print(f"wrote {md} and {a.dest / 'results_all'}")
    else:
        md = build(a.run_dir, a.group, a.dest)
        print(f"wrote {md} and {a.dest / ('results_' + a.group)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
