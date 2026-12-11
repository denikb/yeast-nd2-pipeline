"""
compare_groups.py - one figure per analysis with every group on the plate, plus a
table of the key numbers per group. Reads only what analyse.py wrote for the
whole plate (analyse.py run WITHOUT --group) and the same selected cells, so
every point matches the tables.

Usage (from the pipeline folder):
    python compare_groups.py results/full/analysis
Output: <analysis_dir>/comparison/  (PNG + SVG per figure, groups_summary.csv)

Encoding, the same in every figure:
  colour  = promoter (synthetic blue, TEF orange; controls grey)
  marker  = clone (circle #1, square #2) - or group, in noise-vs-expression
  green and red always on separate axes (their counts are not comparable);
  only unitless ratios share an axis across colours.
Clones with fewer than analysis.min_cells_per_clone cells are drawn hollow.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import analyse  # noqa: E402
import plots  # noqa: E402
import samples  # noqa: E402

CH = plots.CH_TITLE
MARKERS = plots.MARKERS
GROUP_MARKERS = ["o", "s", "^", "D", "v", "P"]
METRIC = {"mean": "raw", "bfp_ratio": "BFP-normalised"}


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("clone", "clone_a", "clone_b", "test_clone", "reference_clone"):
        if col in df:
            c = pd.to_numeric(df[col], errors="coerce")
            df[col] = ["" if pd.isna(v) else str(int(v)) for v in c]
    for col in ("promoter", "construct", "group", "strain", "unit", "order_check", "status", "bracket", "note"):
        if col in df:
            df[col] = df[col].astype(object).where(df[col].notna(), "").astype(str)
    if "expressing" in df:
        df["expressing"] = df["expressing"].astype(str).str.lower().ne("false")
    return df


def load_tables(adir: Path) -> dict[str, pd.DataFrame]:
    names = ("expression", "promoter_ratio", "clone_agreement", "ladder", "localisation", "noise",
             "expression_status")
    t = {n: _clean(pd.read_csv(adir / f"{n}.csv")) for n in names if (adir / f"{n}.csv").exists()}
    if "expression_status" not in t:
        t["expression_status"] = pd.DataFrame(columns=["group", "construct", "clone", "expressing"])
    groups = sorted(t["expression"].loc[t["expression"]["role"] == "sample", "group"].unique())
    if len(groups) < 2:
        raise SystemExit(f"{adir} holds samples of {groups or 'no group'} only - run analyse.py "
                         "without --group on a run that contains every group")
    if "group" not in t["ladder"]:
        raise SystemExit("ladder.csv has no group column - rerun analyse.py with the current code")
    return t


def _groups(t) -> list[str]:
    return sorted(t["expression"].loc[t["expression"]["role"] == "sample", "group"].unique())


def _chans(t) -> list[str]:
    """Reporter colours that have sample clones (a plate may have only green or only red)."""
    e = t["expression"]
    return [ch for ch in analyse.REPORTERS if ((e["role"] == "sample") & (e["channel"] == ch)).any()]


def _axes(n_cols, figsize, **kw):
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, squeeze=False, **kw)
    return fig, list(axes[0])


def _promoter_order(a):
    return [a["promoter_test"], a["promoter_reference"]]


def _err(ax, x, y, lo, hi, horizontal=False, **kw):
    e = [[max(y - lo, 0)], [max(hi - y, 0)]]
    if horizontal:
        ax.errorbar(y, x, xerr=e, **kw)
    else:
        ax.errorbar(x, y, yerr=e, **kw)


def _mfc(color, n, a):
    return "white" if n < a["min_cells_per_clone"] else color


def _clone_style(ch, promoter, clone, a):
    """(edge, face) of a clone marker, as on the results pages: green or red by reporter, clone 2
    darker; filled = test promoter, hollow = reference promoter."""
    col = plots._reporter_color(ch, clone)
    return col, (col if promoter == a["promoter_test"] else "white")


def _few_cells(ax, x, y, n, a):
    """Write n next to a clone with fewer cells than the configured minimum."""
    if n < a["min_cells_per_clone"]:
        ax.annotate(f"n={int(n)}", (x, y), xytext=(4, -7), textcoords="offset points", fontsize=5.5,
                    color="#666666")


def _style_key(a, ch):
    """Legend entries for _clone_style."""
    return [Line2D([], [], marker="o", ls="", color="#666666", label=f"{a['promoter_test']} (filled)"),
            Line2D([], [], marker="o", ls="", color="#666666", mfc="white", label=f"{a['promoter_reference']} (hollow)"),
            Line2D([], [], marker="o", ls="", color=plots._reporter_color(ch, "1"), label="clone 1"),
            Line2D([], [], marker="o", ls="", color=plots._reporter_color(ch, "2"), label="clone 2 (darker)")]


def _dark(t) -> set:
    """(group, construct, clone) of clones with no signal above background."""
    st = t["expression_status"]
    return {(r["group"], r["construct"], r["clone"]) for _, r in st[~st["expressing"]].iterrows()}


NE_COLOR = "#8c8c8c"


def _expression_panel(ax, t, a, ch, small=False):
    """Clone means on a log axis (dots, not bars: values span >2 orders of magnitude);
    short line = mean of the expressing clones; not-expressing clones as 'n.e.' at the bottom."""
    e, groups, dark = t["expression"], _groups(t), _dark(t)
    s = e[(e["role"] == "sample") & (e["metric"] == "mean") & (e["channel"] == ch)]
    pos = s.loc[s["mean"] > 0, "mean"]
    floor = pos.min() / 3 if len(pos) else 1
    ms = 3.8 if small else 4.6
    for gi, g in enumerate(groups):
        for pi, prom in enumerate(_promoter_order(a)):
            d = s[(s["group"] == g) & (s["promoter"] == prom)].sort_values("clone")
            if d.empty:
                continue
            x = gi + (pi - 0.5) * 0.4
            col = plots._reporter_color(ch)
            ok = [(_, r) for _, r in d.iterrows() if (g, r["construct"], r["clone"]) not in dark]
            if ok:
                ax.hlines(np.mean([r["mean"] for _, r in ok]), x - 0.13, x + 0.13, color=col, linewidth=2)
            ne_x = []
            for j, (_, r) in enumerate(d.iterrows()):
                xo = x + (j - (len(d) - 1) / 2) * 0.12
                if (g, r["construct"], r["clone"]) in dark:
                    ax.scatter(xo, floor, marker="x", s=22, color=NE_COLOR, zorder=3)
                    ne_x.append(xo)
                    continue
                edge, face = _clone_style(ch, prom, r["clone"], a)
                _err(ax, xo, r["mean"], r["ci_low"], r["ci_high"], fmt="o", ms=ms,
                     color=edge, mfc=face, elinewidth=1, zorder=3)
                _few_cells(ax, xo, r["mean"], r["n"], a)
            if ne_x:
                ax.annotate("n.e.", (np.mean(ne_x), floor), xytext=(0, 4), textcoords="offset points",
                            ha="center", fontsize=5.5, color="#666666")
    ax.set_yscale("log")
    ax.set_ylim(bottom=floor / 1.6)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel("mean per cell (counts, log)")
    ax.grid(axis="x", visible=False)
    return s


# --------------------------------------------------------------------------- #
def fig_promoter_ratio(t, a, out, made):
    """Synthetic / TEF per group: 4 values (colour x raw/BFP), clone-pair dots."""
    pr, groups = t["promoter_ratio"], _groups(t)
    chans = _chans(t)
    fig, axes = _axes(len(chans), (4.8 * len(chans), 3.6), sharey=True)
    for ax, ch in zip(axes, chans):
        for gi, g in enumerate(groups):
            for mi, m in enumerate(("mean", "bfp_ratio")):
                x = gi + (mi - 0.5) * 0.34
                d = pr[(pr["group"] == g) & (pr["channel"] == ch) & (pr["metric"] == m)]
                pooled = d[d["level"] == "pooled"]
                pairs = d[d["level"] == "clone_pair"]
                col = a["colors"]["test"]
                ax.scatter(x + np.linspace(-0.07, 0.07, max(len(pairs), 1))[:len(pairs)], pairs["ratio"],
                           s=9, color="#191919", zorder=3, linewidths=0)
                if not pooled.empty and np.isfinite(pooled.iloc[0]["ratio"]):
                    r = pooled.iloc[0]
                    ax.bar(x, r["ratio"], width=0.3, color=col if m == "mean" else "white",
                           alpha=0.35 if m == "mean" else 1, edgecolor=col, linewidth=1.1,
                           hatch=None if m == "mean" else "////")
                    _err(ax, x, r["ratio"], r["ci_low"], r["ci_high"], fmt="none", ecolor="#444444",
                         elinewidth=1.2)
                    ax.annotate(f"{r['ratio']:.2f}", (x, r["ci_high"]), xytext=(0, 2),
                                textcoords="offset points", ha="center", fontsize=6.5)
                elif not pooled.empty:
                    st = pooled.iloc[0]["status"]
                    y0 = float(np.nanmax(pairs["ratio"])) if pairs["ratio"].notna().any() else 0.0
                    ax.annotate("not\nexpr." if "not expressing" in st else "not\npooled", (x, y0),
                                xytext=(0, 5), textcoords="offset points",
                                ha="center", va="bottom", fontsize=6, color="#191919")
        ax.axhline(1, color="#999999", linewidth=0.8, linestyle="--")
        ax.set_xticks(range(len(groups)), groups)
        ax.set_title(f"Synthetic / TEF1, {CH[ch]}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(f"{a['promoter_test']} / {a['promoter_reference']} (unitless)")
    axes[0].set_ylim(bottom=0)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=a["colors"]["test"], alpha=0.35,
                             edgecolor=a["colors"]["test"], label="raw"),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", hatch="////",
                             edgecolor=a["colors"]["test"], label="BFP-normalised"),
               Line2D([], [], marker="o", ls="", ms=3.5, color="#191919", label="clone-vs-clone ratios")]
    axes[-1].legend(handles=handles, loc="upper right")
    plots._caption(fig, "Bars: ratio of the two clones' pooled means with 95% bootstrap CI, given only when the "
                        "clones of both constructs agree ('not pooled' otherwise) and all four clones express "
                        "('not expr.' otherwise); dots: clone-vs-clone ratios between expressing clones. Dashed "
                        "line: equal strength. A ratio is unitless, so groups and colours compare directly.")
    fig.tight_layout()
    plots._save(fig, out, "compare_promoter_ratio", a["figure_dpi"], made)


def fig_expression(t, a, out, made):
    """Mean fluorescence per clone, synthetic vs TEF, every group; one axis per colour."""
    groups, chans = _groups(t), _chans(t)
    fig, axes = _axes(len(chans), (5 * len(chans), 3.8))
    for ax, ch in zip(axes, chans):
        s = _expression_panel(ax, t, a, ch)
        o = s.assign(o=s["promoter"].map({a["promoter_test"]: 0}).fillna(1))
        ticks = [g + "\nn " + "/".join(str(int(v)) for v in
                                       o[o["group"] == g].sort_values(["o", "clone"])["n"]) for g in groups]
        ax.set_xticks(range(len(groups)), ticks, fontsize=7)
        ax.set_title(f"Expression per clone, {CH[ch]}")
    handles = _style_key(a, chans[0]) + [Line2D([], [], marker="x", ls="", color=NE_COLOR, label="n.e. = not expressing")]
    axes[-1].legend(handles=handles, loc="upper left", fontsize=6.5)
    plots._caption(fig, "Markers: each clone's mean with 95% bootstrap CI (green or red by reporter, darker = clone 2; "
                        f"filled = {a['promoter_test']}, hollow = {a['promoter_reference']}; n written next to clones "
                        f"with fewer than {a['min_cells_per_clone']} cells); short line: mean of the expressing clones. Log axis: "
                        "values span more than two orders of magnitude. n.e.: clone median below "
                        f"{a['expressing_sd']:g} SD of the background strains. n under each group: synthetic "
                        "#1/#2, TEF #1/#2. Green and red on separate axes: their counts are not comparable.")
    fig.tight_layout()
    plots._save(fig, out, "compare_expression", a["figure_dpi"], made)


def fig_histograms(cells, t, a, out, made):
    """Rows = groups, columns = colour; every clone's single-cell distribution."""
    groups, chans, dark = _groups(t), _chans(t), _dark(t)
    for kind in ("expression", "normalised"):
        fig, axes = plt.subplots(len(groups), len(chans), figsize=(4.8 * len(chans), 1.9 * len(groups) + 0.6),
                                 sharex="col", squeeze=False)
        for ci, ch in enumerate(chans):
            col = f"{ch}_mean"
            sm = cells[(cells["role"] == "sample") & (cells["reporter_channel"] == ch)]
            pooled = sm[col].dropna().to_numpy(float)
            if kind == "expression":
                pos = pooled[pooled > 0]
                lo, hi = np.quantile(pos, a["hist_log_range_quantiles"])
                edges = np.linspace(np.log10(lo), np.log10(hi), a["hist_bins"] + 1)
            else:
                rel = np.concatenate([d[col].dropna().to_numpy(float) / d[col].mean()
                                      for k, d in sm.groupby(["group", "construct", "clone"]) if k not in dark])
                edges = np.linspace(min(0.0, np.quantile(rel, 0.002)), np.quantile(rel, 0.998), a["hist_bins"] + 1)
            for gi, g in enumerate(groups):
                ax = axes[gi][ci]
                for prom, construct, clone, d in plots._sample_clones(cells, ch, g, a):
                    x = d[col].dropna().to_numpy(float)
                    ls = plots.LINESTYLES[(int(clone) - 1) % 4] if clone.isdigit() else "-"
                    is_dark = (g, construct, clone) in dark
                    if kind == "expression":
                        h, e = np.histogram(np.log10(x[x > 0]), bins=edges, density=True)
                        ax.stairs(h, 10 ** e, color=NE_COLOR if is_dark else plots._color(prom, a), linestyle=ls,
                                  linewidth=1.3, label=f"{prom} #{clone} n={len(x)}" + (" NOT EXPRESSING" if is_dark else ""))
                    elif is_dark:
                        ax.plot([], [], color=NE_COLOR, linestyle=ls, label=f"{prom} #{clone} not expressing (not shown)")
                    else:
                        h, e = np.histogram(x / x.mean(), bins=edges, density=True)
                        ax.stairs(h, e, color=plots._color(prom, a), linestyle=ls, linewidth=1.3,
                                  label=f"{prom} #{clone} CV={analyse.cv(x):.2f}")
                if kind == "expression":
                    ax.set_xscale("log")
                else:
                    ax.axvline(1, color="#999999", linewidth=0.8)
                ax.legend(loc="upper left", fontsize=6, handlelength=1.8, labelspacing=0.2)
                ax.set_ylabel(f"{g}\ndensity", fontsize=7.5)
                if gi == 0:
                    ax.set_title(("Single-cell expression, " if kind == "expression" else
                                  "Cell value ÷ clone mean, ") + CH[ch])
            axes[-1][ci].set_xlabel("mean fluorescence per cell (counts, background-corrected)"
                                    if kind == "expression" else "cell value ÷ clone mean")
        cap = ("One row per group; same bins within a column, so rows are directly comparable. Blue = synthetic, "
               "orange = TEF; solid = clone 1, dashed = clone 2; density, so clones with different n compare. ")
        cap += ("Log axis: cells at or below 0 are not drawn. Grey: clone not expressing (median below "
                f"{a['expressing_sd']:g} SD of the background strains)." if kind == "expression" else
                "Each cell divided by its clone mean: the width of a curve is its noise (CV in legend). "
                "Not-expressing clones are not shown (their mean is background).")
        plots._caption(fig, cap)
        fig.tight_layout()
        plots._save(fig, out, f"compare_hist_{kind}", a["figure_dpi"], made)


def fig_noise(t, a, out, made):
    """CV2 per clone, every group; raw filled, BFP-normalised open."""
    nz, groups = t["noise"], _groups(t)
    s = nz[nz["role"] == "sample"]
    chans = _chans(t)
    fig, axes = _axes(len(chans), (5 * len(chans), 3.6))
    for ax, ch in zip(axes, chans):
        d = s[s["channel"] == ch]
        top = np.nanquantile(d["cv2"], 0.9) * 1.8 if len(d) else 1
        off = []
        for gi, g in enumerate(groups):
            k = 0
            for prom in _promoter_order(a):
                for clone in sorted(d.loc[(d["group"] == g) & (d["promoter"] == prom), "clone"].unique()):
                    x0 = gi + (k - 1.5) * 0.19
                    k += 1
                    col = plots._color(prom, a)
                    for m, dx in (("mean", -0.035), ("bfp_ratio", 0.035)):
                        r = d[(d["group"] == g) & (d["promoter"] == prom) & (d["clone"] == clone) & (d["metric"] == m)]
                        if r.empty:
                            continue
                        r = r.iloc[0]
                        if not r["expressing"]:
                            if m == "mean":
                                ax.annotate("n.e.", (x0, 0), xytext=(0, 3), textcoords="offset points",
                                            ha="center", fontsize=5.5, color="#666666")
                            continue
                        y = min(r["cv2"], top)
                        if r["cv2"] > top:
                            ax.scatter(x0 + dx, top * 0.98, marker="^", s=22, color=col)
                            off.append(f"{g} {prom} #{clone} {METRIC[m]} {r['cv2']:.2f} (n={int(r['n'])})")
                            continue
                        _err(ax, x0 + dx, y, r["cv2_ci_low"], min(r["cv2_ci_high"], top), fmt=MARKERS[int(clone) - 1],
                             ms=4.2, color=col, mfc=col if m == "mean" else "white", elinewidth=0.9)
        ax.set_ylim(0, top)
        ax.set_xticks(range(len(groups)), groups)
        ax.set_ylabel("CV² (variance / mean²)")
        ax.set_title(f"Expression noise per clone, {CH[ch]}")
        ax.grid(axis="x", visible=False)
        if off:
            ax.annotate("off scale: " + "; ".join(off), (0.0, -0.17), xycoords="axes fraction",
                        fontsize=6, color="#666666", va="top")
    handles = [Line2D([], [], marker="o", ls="", color=plots._color(p, a), label=p) for p in _promoter_order(a)]
    handles += [Line2D([], [], marker="o", ls="", color="#666666", label="raw"),
                Line2D([], [], marker="o", ls="", color="#666666", mfc="white", label="BFP-normalised"),
                Line2D([], [], marker="s", ls="", color="#666666", label="square = clone 2")]
    axes[-1].legend(handles=handles, loc="upper left", fontsize=6.5)
    plots._caption(fig, "Per group, left to right: synthetic #1, #2, TEF #1, #2; each with raw (filled) and BFP-normalised "
                        "(open, TagBFP-positive cells only) CV² and 95% bootstrap CI. Triangles: off-scale values, listed "
                        "under the axis. n.e.: clone not expressing (no CV). Lower expression alone raises CV² - see compare_cv2_vs_mean.")
    fig.tight_layout()
    plots._save(fig, out, "compare_noise_cv2", a["figure_dpi"], made)


def fig_cv2_vs_mean(t, a, out, made):
    nz, groups = t["noise"], _groups(t)
    d = nz[nz["metric"] == "mean"]
    chans = _chans(t)
    fig, axes = _axes(len(chans), (5 * len(chans), 3.8))
    for ax, ch in zip(axes, chans):
        c = d[(d["channel"] == ch) & (d["role"] != "sample")]
        ax.scatter(c["mean"], c["cv2"], s=16, color=a["colors"]["control"], zorder=2)
        for _, r in c.iterrows():
            ax.annotate(r["strain"].split("-")[0], (r["mean"], r["cv2"]), xytext=(3, 2),
                        textcoords="offset points", fontsize=5.8, color="#666666")
        s = d[(d["channel"] == ch) & (d["role"] == "sample")]
        for _, r in s.iterrows():
            gi = groups.index(r["group"])
            edge, face = _clone_style(ch, r["promoter"], r["clone"], a)
            ax.scatter(r["mean"], r["cv2"], s=26, marker=GROUP_MARKERS[gi % len(GROUP_MARKERS)],
                       color=face, edgecolors=edge, linewidths=1.1, zorder=3)
            if np.isfinite(r["cv2"]):
                _few_cells(ax, r["mean"], r["cv2"], r["n"], a)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("mean fluorescence per cell (counts)")
        ax.set_ylabel("CV²")
        ax.set_title(f"Noise vs expression, {CH[ch]}")
    handles = _style_key(a, chans[0])
    handles += [Line2D([], [], marker=GROUP_MARKERS[i % len(GROUP_MARKERS)], ls="", color="#666666", mfc="#666666",
                       label=g) for i, g in enumerate(groups)]
    handles += [Line2D([], [], marker="o", ls="", color=a["colors"]["control"], label="control strains")]
    axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7)
    plots._caption(fig, "Each coloured point is one clone (green or red by reporter, darker = clone 2; filled = "
                        f"{a['promoter_test']}, hollow = {a['promoter_reference']}; shape = group; n written next to "
                        f"clones with fewer than {a['min_cells_per_clone']} cells); grey = control strains. Noise falls "
                        "as expression rises, so compare promoters against this trend rather than directly.")
    fig.tight_layout()
    plots._save(fig, out, "compare_cv2_vs_mean", a["figure_dpi"], made)


def fig_ladder(t, a, out, made):
    lad, groups = t["ladder"], _groups(t)
    chans = _chans(t)
    fig, axes = _axes(len(chans), (5.25 * len(chans), 0.2 * (len(groups) * 4 + 3) + 1.6))
    for ax, ch in zip(axes, chans):
        d = lad[lad["channel"] == ch]
        rows = [r for _, r in d[d["kind"] == "ladder"].sort_values("ladder_rank").iterrows()]
        smp = d[d["kind"] == "sample"].copy()
        smp["o"] = smp["name"].str.startswith(a["promoter_test"]).map({True: 0, False: 1})
        rows += [r for _, r in smp.sort_values(["group", "o", "clone"]).iterrows()]
        y = np.arange(len(rows))[::-1]
        labels = []
        vals = np.array([r["integrated_mean"] for r in rows], float)
        ax_lo = np.nanmin(vals[vals > 0]) / 3
        for yi, r in zip(y, rows):
            if r["kind"] == "ladder":
                col, lab = a["colors"]["control"], r["name"]
            else:
                prom = a["promoter_test"] if r["name"].startswith(a["promoter_test"]) else a["promoter_reference"]
                col, lab = plots._color(prom, a), f"{r['group']} {prom} #{r['clone']}"
                if not r["expressing"]:
                    col, lab = NE_COLOR, lab + " (n.e.)"
            ax.hlines(yi, ax_lo, r["integrated_mean"], color=col, linewidth=0.6, alpha=0.5)
            _err(ax, yi, r["integrated_mean"], r["ci_low"], r["ci_high"], horizontal=True, fmt="o", ms=4.5,
                 color=col, mfc=_mfc(col, r["n"], a), ecolor="#444444", elinewidth=0.9, zorder=3)
            note = f"n={int(r['n'])}"
            if r["n_saturated_excluded"]:
                note += f", {int(r['n_saturated_excluded'])} sat."
            if r["order_check"] and "yes" not in r["order_check"]:
                note += f" [{r['order_check']}]"
            ax.annotate(note, (r["ci_high"], yi), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=5.6, color="#666666")
            labels.append(lab)
        ax.set_yticks(y, labels, fontsize=6.5)
        ax.set_xscale("log")
        ax.set_xlim(ax_lo, ax.get_xlim()[1] * 30)
        ax.set_xlabel("total fluorescence per cell (integrated counts)")
        ax.set_title(f"Constructs vs intensity ladder, {CH[ch]}")
        ax.grid(axis="y", visible=False)
    plots._caption(fig, "Mean total (integrated) fluorescence per cell (dot) with 95% bootstrap CI, log axis; hollow = "
                        f"fewer than {a['min_cells_per_clone']} cells; (n.e.) = not expressing. Grey: ladder "
                        "strains (expected PGK1 > ENO2 > CDC19); colour: each group's clones. Saturated cells excluded "
                        "('sat.'), which lowers the brightest strains. No TagBFP normalisation (controls carry none).")
    fig.tight_layout()
    plots._save(fig, out, "compare_ladder", a["figure_dpi"], made)


def fig_localisation(t, a, out, made):
    loc, groups = t["localisation"], _groups(t)
    order = {"nucleus": 0, "cytoplasm": 1, "plasma_membrane": 2}
    chans = _chans(t)
    fig, axes = _axes(len(chans), (5 * len(chans), 0.17 * (len(groups) * 4 + 7) + 1.8), sharex=True)
    for ax, ch in zip(axes, chans):
        d = loc[loc["channel"] == ch].copy()
        refs = d[d["role"] != "sample"].assign(k=lambda z: z["expected_localisation"].map(order).fillna(3))
        refs = refs.sort_values(["k", "strain"])
        smp = d[d["role"] == "sample"].copy()
        smp["o"] = smp["construct"].str.startswith(a["promoter_test"]).map({True: 0, False: 1})
        smp = smp.sort_values(["group", "o", "clone"])
        rows = list(refs.iterrows()) + list(smp.iterrows())
        y = np.arange(len(rows))[::-1]
        nuc = refs.loc[refs["expected_localisation"] == "nucleus", "nuc_fraction_median"]
        if len(nuc):
            ax.axvspan(nuc.min(), nuc.max(), color=a["colors"]["control"], alpha=0.12, linewidth=0)
        labels = []
        for yi, (_, r) in zip(y, rows):
            if r["role"] == "sample":
                prom = r["construct"].split("_")[0]
                col = plots._color(prom, a)
                labels.append(f"{r['group']} {prom} #{r['clone']}" + ("" if r["expressing"] else " (n.e.)"))
            else:
                col = a["colors"]["control"]
                labels.append(f"{r['strain']} ({r['expected_localisation'].replace('plasma_membrane', 'membrane')})")
            _err(ax, yi, r["nuc_fraction_median"], r["ci_low"], r["ci_high"], horizontal=True, fmt="o", ms=4,
                 color=col, mfc=_mfc(col, r["n"], a), elinewidth=0.9)
        ax.set_yticks(y, labels, fontsize=6.3)
        ax.set_xlabel("nuclear fraction (median)")
        ax.set_title(f"Nuclear localisation, {CH[ch]}")
        ax.grid(axis="y", visible=False)
    plots._caption(fig, "Median with 95% bootstrap CI; grey band: range of the nuclear references. The nucleus is "
                        "found in the measured channel (no nuclear marker), so all values are biased upward: read the "
                        "groups' clones against the references, not as absolute fractions.")
    fig.tight_layout()
    plots._save(fig, out, "compare_localisation", a["figure_dpi"], made)


# --------------------------------------------------------------------------- #
# Overview: the key result of each analysis in one figure
# --------------------------------------------------------------------------- #
CH_SHORT = {"green": "green", "red": "red"}
CH_MARK = {"green": "o", "red": "s"}


def _panel_label(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", fontweight="bold", fontsize=9)


def ov_ratio(ax, t, a, chans):
    """Pooled synthetic/TEF per group; raw filled, BFP open; green circle, red square."""
    pr, groups = t["promoter_ratio"], _groups(t)
    pooled = pr[pr["level"] == "pooled"]
    pairs = pr[(pr["level"] == "clone_pair") & (pr["metric"] == "mean")]
    slots = [(ch, m) for ch in chans for m in ("mean", "bfp_ratio")]
    width = 0.8 / len(slots)
    for gi, g in enumerate(groups):
        for si, (ch, m) in enumerate(slots):
            x = gi - 0.4 + width * (si + 0.5)
            p = pooled[(pooled["group"] == g) & (pooled["channel"] == ch) & (pooled["metric"] == m)]
            if m == "mean":
                pp = pairs[(pairs["group"] == g) & (pairs["channel"] == ch)]
                ax.scatter(np.full(len(pp), x), pp["ratio"], s=6, color="#bbbbbb", zorder=2, linewidths=0)
            if p.empty:
                continue
            r = p.iloc[0]
            if np.isfinite(r["ratio"]):
                col = plots.REPORTER_COLOUR[ch]
                _err(ax, x, r["ratio"], r["ci_low"], r["ci_high"], fmt=CH_MARK[ch], ms=5,
                     color=col, mfc=col if m == "mean" else "white", elinewidth=1.1, zorder=3)
            elif "not expressing" in r["status"]:
                ax.scatter(x, 0.03, marker="v", s=18, color=NE_COLOR, zorder=3)
            else:
                ax.scatter(x, 0.03, marker="x", s=18, color="#191919", zorder=3)
    ax.axhline(1, color="#999999", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(f"{a['promoter_test']} / {a['promoter_reference']}")
    ax.grid(axis="x", visible=False)
    h = [Line2D([], [], marker=CH_MARK[ch], ls="", color=plots.REPORTER_COLOUR[ch], label=ch) for ch in chans]
    h += [Line2D([], [], marker="o", ls="", color="#666666", label="raw"),
          Line2D([], [], marker="o", ls="", color="#666666", mfc="white", label="BFP-norm."),
          Line2D([], [], marker="x", ls="", color="#191919", label="clones disagree"),
          Line2D([], [], marker="v", ls="", color=NE_COLOR, label="a clone not expr."),
          Line2D([], [], marker="o", ls="", ms=3, color="#bbbbbb", label="clone pairs (raw)")]
    ax.legend(handles=h, fontsize=6, loc="center right", ncol=2, handletextpad=0.2, columnspacing=0.6)
    _panel_label(ax, "A", "Synthetic / TEF1 per group (unitless)")


def ov_expression(ax, t, a, ch, letter):
    _expression_panel(ax, t, a, ch, small=True)
    _panel_label(ax, letter, f"Expression, {CH[ch]}")


def ov_cv2(ax, t, a, ch, letter):
    nz, groups = t["noise"], _groups(t)
    d = nz[(nz["metric"] == "mean") & (nz["channel"] == ch)]
    c = d[d["role"] != "sample"]
    ax.scatter(c["mean"], c["cv2"], s=10, color=a["colors"]["control"], zorder=2)
    s = d[d["role"] == "sample"]
    for _, r in s.iterrows():
        edge, face = _clone_style(ch, r["promoter"], r["clone"], a)
        ax.scatter(r["mean"], r["cv2"], s=20, marker=GROUP_MARKERS[groups.index(r["group"]) % len(GROUP_MARKERS)],
                   color=face, edgecolors=edge, linewidths=1, zorder=3)
        if np.isfinite(r["cv2"]):
            _few_cells(ax, r["mean"], r["cv2"], r["n"], a)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mean per cell (counts)")
    ax.set_ylabel("CV²")
    _panel_label(ax, letter, f"Noise vs expression, {CH[ch]}")


def ov_localisation(ax, t, a, chans):
    """Nuclear fraction per clone (x = group), against the reference ranges of each colour."""
    loc, groups = t["localisation"], _groups(t)
    for ch in chans:
        refs = loc[(loc["channel"] == ch) & (loc["role"] != "sample")]
        non = refs.loc[refs["expected_localisation"] != "nucleus", "nuc_fraction_median"]
        if len(non):
            ax.hlines(non.max(), -0.5, len(groups) - 0.5, color="#666666", linewidth=0.8,
                      linestyle=(0, (4, 2)) if ch == "green" else (0, (1, 2)))
    s = loc[loc["role"] == "sample"].copy()
    s["o"] = s["construct"].str.startswith(a["promoter_test"]).map({True: 0, False: 1})
    for gi, g in enumerate(groups):
        d = s[s["group"] == g].sort_values(["channel", "o", "clone"]).reset_index(drop=True)
        for k, (_, r) in enumerate(d.iterrows()):
            x = gi - 0.36 + 0.72 * (k + 0.5) / max(len(d), 1)
            edge, face = _clone_style(r["channel"], r["construct"].split("_")[0], r["clone"], a)
            _err(ax, x, r["nuc_fraction_median"], r["ci_low"], r["ci_high"], fmt=CH_MARK[r["channel"]], ms=3.8,
                 color=edge, mfc=face, elinewidth=0.8)
            if np.isfinite(r["nuc_fraction_median"]):
                _few_cells(ax, x, r["nuc_fraction_median"], r["n"], a)
    allref = loc[loc["role"] != "sample"]
    nuc_all = allref.loc[allref["expected_localisation"] == "nucleus", "nuc_fraction_median"]
    if len(nuc_all):
        ax.axhspan(nuc_all.min(), nuc_all.max(), color=a["colors"]["control"], alpha=0.14, linewidth=0)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel("nuclear fraction (median)")
    ax.grid(axis="x", visible=False)
    h = [Line2D([], [], marker=CH_MARK[ch], ls="", color=plots.REPORTER_COLOUR[ch], label=f"{ch} clone") for ch in chans]
    h += [plt.Rectangle((0, 0), 1, 1, color=a["colors"]["control"], alpha=0.3, label="nuclear refs (range)"),
          Line2D([], [], color="#666666", ls=(0, (4, 2)), label="top non-nuclear ref, green"),
          Line2D([], [], color="#666666", ls=(0, (1, 2)), label="top non-nuclear ref, red")]
    lo = np.nanmin(np.r_[s["ci_low"].to_numpy(float), allref["nuc_fraction_median"].to_numpy(float)])
    hi = np.nanmax(np.r_[s["ci_high"].to_numpy(float), allref["nuc_fraction_median"].to_numpy(float)])
    span = max(hi - lo, 0.05)
    ax.set_ylim(lo - 0.35 * span, hi + 0.04 * span)
    ax.legend(handles=h, fontsize=5.6, loc="lower center", ncol=3, handletextpad=0.3, columnspacing=0.8)
    _panel_label(ax, "F", "Nuclear localisation of every clone")


def fig_overview(t, a, out, made):
    chans = _chans(t)
    groups = _groups(t)
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.28)
    ov_ratio(fig.add_subplot(gs[0, 0]), t, a, chans)
    for k, ch in enumerate(chans[:2]):
        ov_expression(fig.add_subplot(gs[0, 1 + k]), t, a, ch, "BC"[k])
        ov_cv2(fig.add_subplot(gs[1, k]), t, a, ch, "DE"[k])
    ov_localisation(fig.add_subplot(gs[1, 2]), t, a, chans)
    st = t["expression_status"]
    ne = st[~st["expressing"]]
    key = ([Line2D([], [], marker="s", ls="", ms=7, color=plots.REPORTER_COLOUR[ch], label=f"{ch} reporter")
            for ch in chans]
           + [Line2D([], [], marker="o", ls="", color="#666666", label=f"{a['promoter_test']} (filled, B-F)"),
              Line2D([], [], marker="o", ls="", color="#666666", mfc="white",
                     label=f"{a['promoter_reference']} (hollow, B-F)")]
           + [Line2D([], [], marker=GROUP_MARKERS[i % len(GROUP_MARKERS)], ls="", color="#666666",
                     label=f"{g} (D, E)") for i, g in enumerate(groups)]
           + [Line2D([], [], marker="o", ls="", color=a["colors"]["control"], label="control strains"),
              Line2D([], [], marker="x", ls="", color=NE_COLOR, label="n.e.: not expressing")])
    fig.legend(handles=key, loc="upper center", ncol=len(key), fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005,
             "All values: mean or median with 95% bootstrap CI, cells resampled within clone. Colour = reporter "
             f"(green / red), darker = clone 2; B-F: filled = {a['promoter_test']}, hollow = {a['promoter_reference']}; "
             f"n written next to clones with fewer than {a['min_cells_per_clone']} cells. "
             "A: pooled ratio only where all four clones express (grey triangle otherwise) and agree (x otherwise). B-C: counts are not comparable "
             "between green and red. D-E: weaker expression alone raises CV². F: nucleus estimated from the reporter "
             "itself (no nuclear marker), so read clones against the reference ranges, not as absolute fractions. "
             + (f"NOT EXPRESSING (median < {a['expressing_sd']:g} SD of background strains; left out of A, D-F): "
                + ", ".join(f"{r['group']} {r['construct']} #{r['clone']}" for _, r in ne.iterrows()) + "."
                if len(ne) else ""),
             fontsize=6.8, color="#666666", wrap=True, va="bottom")
    fig.subplots_adjust(top=0.9, bottom=0.12, left=0.05, right=0.99)
    plots._save(fig, out, "overview", a["figure_dpi"], made)


# --------------------------------------------------------------------------- #
def groups_summary(t, a) -> pd.DataFrame:
    """One row per group: the key numbers of every analysis, read from the tables."""
    rows = []
    pr, ag, nz, loc, e = (t["promoter_ratio"], t["clone_agreement"], t["noise"], t["localisation"], t["expression"])
    for g in _groups(t):
        row = {"group": g}
        for ch in _chans(t):
            for m in ("mean", "bfp_ratio"):
                p = pr[(pr["group"] == g) & (pr["channel"] == ch) & (pr["metric"] == m) & (pr["level"] == "pooled")]
                key = f"ratio_{ch}_{METRIC[m].replace('-', '_')}"
                if len(p):
                    r = p.iloc[0]
                    row[key] = (round(r["ratio"], 3) if np.isfinite(r["ratio"]) else
                                "not expressing" if "not expressing" in r["status"] else "not pooled")
                    row[key + "_ci"] = (f"{r['ci_low']:.3f}-{r['ci_high']:.3f}" if np.isfinite(r["ratio"]) else "")
            s = nz[(nz["group"] == g) & (nz["channel"] == ch) & (nz["metric"] == "mean") & (nz["role"] == "sample")]
            for prom in _promoter_order(a):
                q = s[s["promoter"] == prom]
                row[f"cv2_{ch}_{prom}"] = "/".join(f"{v:.3f}" for v in q.sort_values("clone")["cv2"])
            l = loc[(loc["group"] == g) & (loc["channel"] == ch) & (loc["role"] == "sample")]
            l = l[l["expressing"]] if "expressing" in l else l
            row[f"nuclear_{ch}"] = f"{(l['bracket'].str.startswith('within/above')).sum()}/{len(l)} expressing clones"
        st = t["expression_status"]
        ne = st[(st["group"] == g) & ~st["expressing"]]
        row["not_expressing"] = "; ".join(f"{r['construct']} #{r['clone']}" for _, r in ne.iterrows()) or "none"
        dis = ag[(ag["group"] == g) & ag["disagree"].astype(str).str.lower().eq("true")
                 & (ag["note"] == "" if "note" in ag else True)]
        row["clones_disagree"] = "; ".join(f"{r['construct']} {METRIC[r['metric']]}" for _, r in dis.iterrows()) or "none"
        n = e[(e["group"] == g) & (e["role"] == "sample") & (e["metric"] == "mean")]
        low = n[n["n"] < a["min_cells_per_clone"]]
        row["min_cells_per_clone"] = int(n["n"].min()) if len(n) else 0
        row["low_n_clones"] = "; ".join(f"{r['construct']} #{r['clone']} (n={int(r['n'])})" for _, r in low.iterrows()) or "none"
        rows.append(row)
    return pd.DataFrame(rows)


def make_all(adir: Path, cells_all: pd.DataFrame, cfg: dict) -> list[Path]:
    plots._style()
    a = cfg["analysis"]
    out = adir / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    t = load_tables(adir)
    cells = analyse.usable(cells_all, a)
    made: list[Path] = []
    fig_overview(t, a, out, made)
    fig_promoter_ratio(t, a, out, made)
    fig_expression(t, a, out, made)
    fig_histograms(cells, t, a, out, made)
    fig_noise(t, a, out, made)
    fig_cv2_vs_mean(t, a, out, made)
    fig_ladder(t, a, out, made)
    fig_localisation(t, a, out, made)
    p = out / "groups_summary.csv"
    groups_summary(t, a).to_csv(p, index=False)
    made.append(p)
    return made


def main(argv=None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis_dir", type=Path, help="analysis folder of a whole-plate analyse.py run")
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    a = ap.parse_args(argv)
    cfg = samples.load_config(a.config)
    cells = analyse.load_cells(a.analysis_dir.parent / "cells.csv")
    made = make_all(a.analysis_dir, cells, cfg)
    print(f"{len(made)} file(s) in {a.analysis_dir / 'comparison'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
