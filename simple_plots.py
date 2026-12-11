"""
simple_plots.py - the figures shown on the results pages, drawn from the analysis tables in a
plain style: one question per figure, green constructs in green and red constructs in red
(clone 2 darker), the numbers written on the chart and a short caption under it. Every number,
and every remark in a caption about this particular run, is read from the tables.

Called by make_results_page.py:
    draw_group(tables, settings, "G3", figdir)     one group        -> <name>_G3.png
    draw_all(tables, settings, groups, figdir)     groups compared  -> compare_<name>.png
`tables` maps a table name (expression, noise, promoter_ratio, ladder, localisation) to its
DataFrame and `settings` is the run's analysis settings (analysis_log.json). A figure whose
table is missing is skipped. The run's own, detailed figures (plots.py) are not changed.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

import plots  # noqa: E402  (shared base style and caption)

TEXT, MUTED, GREY, WHISKER = "#191919", "#555555", "#9a9a9a", "#333333"
NOTE_BOX = dict(boxstyle="round,pad=0.25", fc="#f2f2f2", ec="none")
CHANS = ("green", "red")
CH_NAME = {"green": "green reporter (mNeonGreen)", "red": "red reporter (mScarlet-I)"}
REPORTER_COLOUR = {"green": "#008a17", "red": "#ec4647"}
FONTS = {"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5}
XPOS = [0.0, 1.0, 2.6, 3.6]                  # test clone 1, 2 | gap | reference clone 1, 2
PCT = FuncFormatter(lambda v, _: f"{v:.0f} %")
COUNTS = FuncFormatter(lambda v, _: f"{v:,.0f}")
LOC_ORDER = {"nucleus": 0, "cytoplasm": 1, "plasma_membrane": 2}
LOC_WORD = {"nucleus": "nucleus", "cytoplasm": "cytoplasm", "plasma_membrane": "membrane"}
WIDE_CV_CI = 0.5   # as on the results page: a CV interval wider than this is too uncertain to read


# ------------------------------------------------------------------- data --

def _clone_text(v) -> str:
    return "" if pd.isna(v) else str(v).removesuffix(".0")


class _Run:
    """The tables the figures need, tidied: clones as '1'/'2', groups as text and `expressing`
    filled in (a single-group analysis has no such column; every clone counts as expressing)."""

    def __init__(self, tables: dict, settings: dict, group: str | None = None):
        self.test = settings.get("promoter_test", "synthetic")
        self.ref = settings.get("promoter_reference", "TEF")
        self.order = [(self.test, "1"), (self.test, "2"), (self.ref, "1"), (self.ref, "2")]
        self.dpi = int(settings.get("figure_dpi", 200))
        self.expr = self._tidy(tables.get("expression"), group, "mean")
        self.noise = self._tidy(tables.get("noise"), group, "mean")
        self.ratio = self._tidy(tables.get("promoter_ratio"), group)
        self.ladder = self._tidy(tables.get("ladder"), group)
        self.loc = self._tidy(tables.get("localisation"), group)
        prom = {}
        for d in (self.expr, self.noise):
            if {"construct", "promoter"} <= set(d.columns):
                prom.update(zip(d["construct"].astype(str), d["promoter"].astype(str)))

        def promoter(c):
            return prom.get(str(c), str(c).split("_")[0])
        if len(self.ladder):
            self.ladder["promoter"] = self.ladder["name"].map(promoter)
        if len(self.loc):
            self.loc["promoter"] = self.loc["construct"].map(promoter)

    @staticmethod
    def _tidy(df, group, metric=None) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        d = df.copy()
        if metric is not None and "metric" in d:
            d = d[d["metric"] == metric].copy()
        if "group" not in d:                      # a single-group ladder table has no group column
            d["group"] = group or ""
        d["group"] = d["group"].astype(str)
        for c in ("clone", "test_clone", "reference_clone"):
            if c in d:
                d[c] = d[c].map(_clone_text)
        d["expressing"] = (~d["expressing"].astype(str).str.strip().str.lower().isin(["false", "0"])
                           if "expressing" in d else True)
        return d

    @staticmethod
    def samples(d: pd.DataFrame, groups) -> pd.DataFrame:
        if d.empty:
            return d
        is_sample = d["role"] == "sample" if "role" in d else d["kind"] == "sample"
        return d[is_sample & d["group"].isin(list(groups))]

    @staticmethod
    def channels(d: pd.DataFrame) -> list[str]:
        return [] if d.empty else [c for c in CHANS if (d["channel"] == c).any()]

    def off(self, g, ch) -> dict:
        """{promoter: [clones not expressing]} for one group and colour, test promoter first."""
        if self.expr.empty:
            return {}
        e = self.expr[(self.expr["group"] == g) & (self.expr["channel"] == ch) & ~self.expr["expressing"]]
        out = {p: sorted(e.loc[e["promoter"] == p, "clone"]) for p in (self.test, self.ref)}
        return {p: c for p, c in out.items() if c}


# ---------------------------------------------------------------- helpers --

def _shade(c, k=0.6):
    return to_hex([x * k for x in to_rgb(c)])


def _tint(c, k=0.5):
    return to_hex([1 - (1 - x) * k for x in to_rgb(c)])


def _clone_colour(ch, clone):
    return _shade(REPORTER_COLOUR[ch]) if clone == "2" else REPORTER_COLOUR[ch]


def _gname(g):
    return f"Group {g[1:]}" if g[1:].isdigit() else g


def _cap(s):
    return s[:1].upper() + s[1:]


def _pct(v, ref=None):
    """Percent; one decimal when the reference value (default v) is under 20 %, so a whole label
    (estimate, CI, range) uses one precision."""
    ref = v if ref is None else ref
    return f"{v * 100:.1f} %" if round(ref * 100) < 20 else f"{v * 100:.0f} %"


def _span(lo, hi):
    return _pct(lo) if np.isclose(lo, hi) else f"{_pct(lo).removesuffix(' %')}–{_pct(hi, lo)}"


def _under(ax, x, text, pts, **kw):
    """Text centred on data x, `pts` points below the bottom of the axes."""
    ax.annotate(text, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -pts),
                textcoords="offset points", ha="center", va="top", annotation_clip=False, **kw)


def _not_expressing(ax, x, y=0.0, horizontal=False):
    kw = dict(textcoords="offset points", fontsize=7.5, color=MUTED, linespacing=1.0, zorder=4, bbox=NOTE_BOX)
    if horizontal:
        ax.annotate("not expressing", (0, y), xytext=(3, 0), ha="left", va="center", **kw)
    else:
        ax.annotate("not\nexpressing", (x, 0), xytext=(0, 2), ha="center", va="bottom", **kw)


def _caption(fig, parts):
    width = int(fig.get_figwidth() * 16.5)    # characters that fit at the caption's 7 pt
    plots._caption(fig, textwrap.fill(" ".join(p for p in parts if p), width))


def _title(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontsize=12.5, fontweight="bold")


def _save(fig, run, figdir: Path, name: str) -> Path:
    p = figdir / f"{name}.png"
    fig.savefig(p, dpi=run.dpi, bbox_inches="tight")
    plt.close(fig)
    return p


def _uncertain(run, groups, one) -> str:
    """Clones whose spread interval is too wide to read (few cells), named for the caption."""
    n = run.samples(run.noise, groups)
    if n.empty:
        return ""
    w = n[n["expressing"] & ((n["cv_ci_high"] - n["cv_ci_low"]) > WIDE_CV_CI)]
    w = w.assign(_p=w["promoter"].map({run.test: 0, run.ref: 1})).sort_values(["group", "channel", "_p", "clone"])
    names =[("" if one else _gname(r["group"]) + " ") + f"{r['promoter']} {r['channel']} clone {r['clone']} "
             f"({int(r['n']):,} cells)" for _, r in w.iterrows()]
    return f"Few cells, so very uncertain: {', '.join(names)}." if names else ""


# ------------------------------------------------- promoter ratio, in words --

def _ratio_state(run, g, ch, metric):
    """('pooled', est, lo, hi, why) | ('range', lo, hi, clones, why) | ('none', .., why)."""
    none = ("none", np.nan, np.nan, None, "")
    if run.ratio.empty:
        return none
    r = run.ratio[(run.ratio["group"] == g) & (run.ratio["channel"] == ch) & (run.ratio["metric"] == metric)]
    pooled = r[r["level"] == "pooled"]
    if pooled.empty:
        return none
    p = pooled.iloc[0]
    status = str(p["status"])
    if status.startswith("pooled") and np.isfinite(p["ratio"]):
        return "pooled", p["ratio"], p["ci_low"], p["ci_high"], ""
    why = "clones disagree" if "disagree" in status else ""
    pairs = r[(r["level"] == "clone_pair") & r["ratio"].notna()]
    if pairs.empty:
        return "none", np.nan, np.nan, None, why
    return "range", pairs["ratio"].min(), pairs["ratio"].max(), sorted(set(pairs["test_clone"])), why


def _off_words(run, g, ch) -> list[str]:
    return [f"{p} not expressing" if len(c) >= 2 else f"{p} clone {c[0]} not expressing"
            for p, c in run.off(g, ch).items()]


def _ratio_words(run, g, ch) -> str:
    """'synthetic = 20 % of TEF (95 % CI 19–21 %)', a clone-by-clone range, or 'no ratio: ...'."""
    kind, a, b, c, why = _ratio_state(run, g, ch, "mean")
    if kind == "pooled":
        return (f"{run.test} = {_pct(a)} of {run.ref} "                # one precision: the estimate's
                f"(95 % CI {_pct(b, a).removesuffix(' %')}–{_pct(c, a)})")
    off = run.off(g, ch)
    if kind == "range":
        if off.get(run.test):
            because = f"clone {', '.join(off[run.test])} not expressing"
        else:
            because = "; ".join(_off_words(run, g, ch)) or why
        return f"{run.test} clone {'+'.join(c)} = {_span(a, b)} of {run.ref}" + (f" ({because})" if because else "")
    return "no ratio: " + ("; ".join(_off_words(run, g, ch)) or why or "not pooled")


# ------------------------------------------------------ vertical bar charts --

def _bars(ax, run, d, ch, value, lo, hi, fmt, colmax):
    """One bar per clone, whisker = 95 % CI, value above the whisker. Returns the top drawn."""
    top = 0.0
    for x, (prom, clone) in zip(XPOS, run.order):
        r = d[(d["promoter"] == prom) & (d["clone"] == clone)]
        if r.empty:
            continue
        r = r.iloc[0]
        v = r[value]
        if r["expressing"] and np.isfinite(v):
            ax.bar(x, v, width=0.82, color=_clone_colour(ch, clone), zorder=2)
            ax.errorbar(x, v, yerr=[[v - r[lo]], [r[hi] - v]], fmt="none", ecolor=WHISKER,
                        elinewidth=1.0, capsize=3.5, zorder=3)
            ax.annotate(fmt(v), (x, r[hi]), xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8.5, color=TEXT, zorder=4)
            top = max(top, r[hi])
        else:                                     # not expressing: no bar, a grey note at the baseline
            _not_expressing(ax, x)
            top = max(top, 0.09 * colmax)
    ticks = []
    for p, c in run.order:
        n = d[(d["promoter"] == p) & (d["clone"] == c)]["n"]
        ticks.append(f"clone {c}\n{int(n.iloc[0]):,} cells" if len(n) else f"clone {c}")
    ax.set_xticks(XPOS, ticks)
    ax.tick_params(axis="x", length=0)
    for prom, xs in ((run.test, XPOS[:2]), (run.ref, XPOS[2:])):
        _under(ax, sum(xs) / 2, f"{prom} promoter", 30, fontsize=9, fontweight="bold", color=TEXT)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlim(XPOS[0] - 0.7, XPOS[-1] + 0.7)
    return top


def _grid(groups, chans, one, row_h):
    w = (4.5 if one else 5.0) * len(chans)
    return plt.subplots(len(groups), len(chans), figsize=(w, 4.0 if one else row_h * len(groups) + 0.4),
                        squeeze=False)


def fig_brightness(run, groups, title):
    e = run.samples(run.expr, groups)
    e = e[e["promoter"].isin([run.test, run.ref])] if len(e) else e
    chans, one = run.channels(e), len(groups) == 1
    if not chans:
        return None
    fig, axes = _grid(groups, chans, one, 2.75)
    ranges = False
    for ci, ch in enumerate(chans):
        on = e[(e["channel"] == ch) & e["expressing"]]
        colmax = float(on["ci_high"].max()) if len(on) else 1.0   # one scale for every group in a column
        for gi, g in enumerate(groups):
            ax = axes[gi][ci]
            d = e[(e["group"] == g) & (e["channel"] == ch)]
            top = _bars(ax, run, d, ch, "mean", "ci_low", "ci_high", lambda v: f"{v:,.0f}", colmax)
            words = _ratio_words(run, g, ch)
            ranges |= _ratio_state(run, g, ch, "mean")[0] == "range"
            if one:
                words = words.replace(" (", "\n(", 1)
            y = top + (0.2 if one else 0.22) * colmax     # clear of the value labels
            if not words.startswith("no ratio"):
                x0, x1 = sum(XPOS[:2]) / 2, sum(XPOS[2:]) / 2
                ax.plot([x0, x0, x1, x1], [y - 0.04 * colmax, y, y, y - 0.04 * colmax], color=MUTED,
                        linewidth=0.9, zorder=3)
            ax.text(sum(XPOS) / 4, y + 0.02 * colmax, words, ha="center", va="bottom",
                    fontsize=9 if one else 8.5, color=TEXT)
            ax.set_ylim(0, colmax * (1.6 if one else 1.55))
            ax.yaxis.set_major_formatter(COUNTS)
            ax.set_title(_cap(CH_NAME[ch]) if one else f"{_gname(g)}, {CH_NAME[ch]}", loc="left")
            if ci == 0:
                ax.set_ylabel("average brightness per cell\n(camera counts, background removed)" if one
                              else "average brightness\nper cell (counts)")
    _title(fig, title)
    _caption(fig, [
        "Each bar is one clone: the average over all its cells that passed the quality filters (all fields), "
        "background removed. Whiskers: 95 % confidence interval. Darker bar = clone 2.",
        '"Not expressing" = signal at background level, no bar.' if (~e["expressing"]).any() else "",
        "Green and red are measured in different units, so compare bars within one panel only." if one else
        "Same scale for every group in a column, so groups can be compared directly; green and red are "
        "measured in different units.",
        f"The % compares the two promoters{'' if one else ' within one group'}, both clones pooled"
        + (f"; when a {run.test} clone is not expressing, the expressing clone is compared with each "
           f"{run.ref} clone (range)." if ranges else "."),
        _uncertain(run, groups, one)])
    fig.tight_layout(h_pad=2.2)
    return fig


def fig_spread(run, groups, title):
    n = run.samples(run.noise, groups)
    n = n[n["promoter"].isin([run.test, run.ref])].copy() if len(n) else n
    chans, one = run.channels(n), len(groups) == 1
    if not chans:
        return None
    for c in ("cv", "cv_ci_low", "cv_ci_high"):
        n[c] = n[c] * 100
    fig, axes = _grid(groups, chans, one, 2.6)
    colmax = float(n.loc[n["expressing"], "cv_ci_high"].max())   # unitless: one scale for every panel
    colmax = colmax if np.isfinite(colmax) else 100.0
    for ci, ch in enumerate(chans):
        for gi, g in enumerate(groups):
            ax = axes[gi][ci]
            _bars(ax, run, n[(n["group"] == g) & (n["channel"] == ch)], ch, "cv", "cv_ci_low", "cv_ci_high",
                  lambda v: f"{v:.0f} %", colmax)
            ax.set_ylim(0, colmax * 1.15)
            ax.yaxis.set_major_formatter(PCT)
            ax.set_title(_cap(CH_NAME[ch]) if one else f"{_gname(g)}, {CH_NAME[ch]}", loc="left")
            if ci == 0:
                ax.set_ylabel("spread between cells of one clone\n(SD as % of the clone's average)" if one
                              else "spread between cells\n(SD as % of average)")
    _title(fig, title)
    _caption(fig, [
        "Spread = standard deviation of a clone's cells divided by their average (CV): 35 % means a typical "
        "cell lies about 35 % above or below its clone's average. Whiskers: 95 % confidence interval. "
        "Darker bar = clone 2.",
        "Unitless, so green and red can be compared." if one else "Unitless, so every panel uses the same scale.",
        "Not-expressing clones have no spread (their signal is background)." if (~n["expressing"]).any() else "",
        _uncertain(run, groups, one)])
    fig.tight_layout(h_pad=2.2)
    return fig


# ------------------------------------------- promoter strength (% of TEF) --

def _ratio_mark(ax, run, x, g, ch, metric, colour):
    """Draw one promoter-ratio mark at x; returns the top (in % units) used."""
    kind, v1, v2, v3, why = _ratio_state(run, g, ch, metric)
    if kind == "pooled":
        v, lo, hi = v1 * 100, v2 * 100, v3 * 100
        ax.bar(x, v, width=0.82, color=colour, zorder=2)
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=WHISKER, elinewidth=1.0,
                    capsize=3.5, zorder=3)
        ax.annotate(_pct(v1), (x, hi), xytext=(0, 2), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, color=TEXT)
        return hi
    if kind == "range":                           # no pooled value: span of the clone-vs-clone ratios
        lo, hi, line = v1 * 100, v2 * 100, _shade(colour, 0.8)
        ax.plot([x, x], [lo, hi], color=line, linewidth=2.2, solid_capstyle="butt", zorder=3)
        for yy in (lo, hi):
            ax.plot([x - 0.18, x + 0.18], [yy, yy], color=line, linewidth=1.2, zorder=3)
        label = (f"{_pct(v1)}" if np.isclose(v1, v2) else f"{_pct(v1).removesuffix(' %')}–\n{_pct(v2, v1)}")
        ax.annotate(label + (f"\n{why.replace(' ', chr(10))}" if why else ""), (x, hi), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, color=TEXT,
                    linespacing=1.05)
        return hi
    ax.annotate("no\nratio", (x, 0), xytext=(0, 2), textcoords="offset points", ha="center",
                va="bottom", fontsize=7.5, color=MUTED, linespacing=1.0, bbox=NOTE_BOX)
    return 0


def _metrics(run):
    m = [] if run.ratio.empty else list(run.ratio["metric"].unique())
    return [x for x in ("mean", "bfp_ratio") if x in m]


def _ratio_caption(run):
    return [f"Bar: the {run.test} promoter's brightness as % of {run.ref}'s in the same group and colour, both "
            "clones of each pooled, with 95 % confidence interval.",
            '"÷ TagBFP" = each cell\'s signal divided by its own TagBFP first (corrects for cells that make '
            "more of everything).",
            "A line without a bar = no pooled value (a clone not expressing, or the two clones disagree); the "
            "line spans the clone-by-clone values.",
            "A percentage has no unit, so green and red and all groups can be compared directly."]


def _metric_colour(ch, metric):
    return REPORTER_COLOUR[ch] if metric == "mean" else _tint(REPORTER_COLOUR[ch], 0.5)


def _metric_word(metric):
    return "raw" if metric == "mean" else "÷ TagBFP"


def fig_promoter_group(run, g, title):
    chans, metrics = run.channels(run.ratio), _metrics(run)
    if not chans or not metrics:
        return None
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    xs, ticks, top = [], [], 0.0
    for ci, ch in enumerate(chans):
        x0 = ci * 2.6
        for mi, metric in enumerate(metrics):
            top = max(top, _ratio_mark(ax, run, x0 + mi, g, ch, metric, _metric_colour(ch, metric)))
            xs.append(x0 + mi)
            ticks.append(_metric_word(metric))
        xc = x0 + (len(metrics) - 1) / 2
        _under(ax, xc, f"{ch} reporter", 22, fontsize=9.5, fontweight="bold", color=TEXT)
        why = "; ".join(_off_words(run, g, ch))
        if why:
            _under(ax, xc, why, 38, fontsize=8, color=MUTED)
    ax.set_xticks(xs, ticks)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.7, xs[-1] + 0.7)
    ax.set_ylim(0, max(top * 1.3, 10))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel(f"{run.test} promoter as % of {run.ref}")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    _caption(fig, _ratio_caption(run))
    fig.tight_layout()
    return fig


def fig_promoter_all(run, groups, title):
    chans, metrics = run.channels(run.ratio), _metrics(run)
    if not chans or not metrics:
        return None
    fig, axes = plt.subplots(1, len(chans), figsize=(5.5 * len(chans), 4.6), sharey=True, squeeze=False)
    top, step = 0.0, len(metrics) + 0.6
    for ax, ch in zip(axes[0], chans):
        xs, ticks = [], []
        for gi, g in enumerate(groups):
            x0 = gi * step
            for mi, metric in enumerate(metrics):
                top = max(top, _ratio_mark(ax, run, x0 + mi, g, ch, metric, _metric_colour(ch, metric)))
                xs.append(x0 + mi)
                ticks.append(_metric_word(metric))
            xc = x0 + (len(metrics) - 1) / 2
            _under(ax, xc, _gname(g), 20, fontsize=9.5, fontweight="bold", color=TEXT)
            why = "\n".join(w.replace(" not expressing", "\nnot expressing") for w in _off_words(run, g, ch))
            if why:
                _under(ax, xc, why, 35, fontsize=7.5, color=MUTED, linespacing=1.05)
        ax.set_xticks(xs, ticks, fontsize=7.5)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.7, xs[-1] + 0.7)
        ax.set_title(_cap(CH_NAME[ch]), loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
    axes[0][0].set_ylim(0, max(top * 1.3, 10))
    axes[0][0].yaxis.set_major_formatter(PCT)
    axes[0][0].set_ylabel(f"{run.test} promoter as % of {run.ref}")
    _title(fig, title)
    _caption(fig, _ratio_caption(run))
    fig.tight_layout()
    return fig


# ---------------------------------------------------- horizontal bar charts --

def _hbars(ax, rows, fmt, xmax, xlabel, band=None):
    """rows: dicts {label, v, lo, hi, colour, expressing, gap_before}, top row first."""
    y, ys = 0.0, []
    for r in rows:
        y -= 1.0 + (0.6 if r.get("gap_before") else 0.0)
        ys.append(y)
    if band:
        ax.axvspan(band[0], band[1], color="#ececec", zorder=0)
        ax.text((band[0] + band[1]) / 2, ys[0] + 0.85, band[2], ha="center", va="bottom", fontsize=7.5,
                color=MUTED)
    for yy, r in zip(ys, rows):
        if not r["expressing"] or not np.isfinite(r["v"]):
            _not_expressing(ax, 0, yy, horizontal=True)
            continue
        ax.barh(yy, r["v"], height=0.72, color=r["colour"], zorder=2)
        ax.errorbar(r["v"], yy, xerr=[[r["v"] - r["lo"]], [r["hi"] - r["v"]]], fmt="none", ecolor=WHISKER,
                    elinewidth=1.0, capsize=2.5, zorder=3)
        ax.annotate(fmt(r), (r["hi"], yy), xytext=(4, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=8, color=TEXT)
    ax.set_yticks(ys, [r["label"] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(ys[-1] - 0.8, ys[0] + (1.6 if band else 0.8))
    ax.set_xlim(0, xmax)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)


def _clone_rows(run, d, ch, groups, value, lo, hi, one):
    rows = []
    for g in groups:
        first = True
        for prom, clone in run.order:
            r = d[(d["group"] == g) & (d["promoter"] == prom) & (d["clone"] == clone)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append({"label": f"{prom} clone {clone}" if one else f"{_gname(g)} · {prom} {clone}",
                         "v": r[value], "lo": r[lo], "hi": r[hi], "colour": _clone_colour(ch, clone),
                         "expressing": bool(r["expressing"]), "gap_before": first})
            first = False
    return rows


def _short(name):
    return str(name).split("-")[0]


def _millions(v):
    m = v / 1e6
    return f"{m:.0f} M" if m >= 10 else f"{m:.1f} M" if m >= 1 else f"{m:.2f} M"


def _ladder_caption(run, refs, chans, groups, one):
    first = refs[refs["channel"] == chans[0]].sort_values("ladder_rank")
    names = [_short(n) for n in first["name"]]
    listed = ", ".join(names[:-1]) + f" and {names[-1]}" if len(names) > 1 else "".join(names)
    wrong = {}
    for _, r in refs.iterrows():
        oc = "" if pd.isna(r["order_check"]) else str(r["order_check"])
        if "WRONG ORDER" in oc:
            below = _short(oc.split(":")[0].lstrip("> ").strip())
            wrong.setdefault((_short(r["name"]), below), []).append(r["channel"])
    found = [f"{a} came out dimmer than {b} " + ("in both colours" if len(chs) == 2 else f"in {chs[0]}")
             for (a, b), chs in wrong.items()]
    order = (f"They were expected strongest to weakest ({' > '.join(names)})"
             + ("; here " + "; ".join(found) + "." if found else ", and they came out in that order."))
    sat = {}
    lad = run.ladder[run.ladder["kind"] == "ladder"]
    lad = pd.concat([lad, run.samples(run.ladder, groups)])
    for _, r in lad.iterrows():
        k = 0 if pd.isna(r["n_saturated_excluded"]) else int(r["n_saturated_excluded"])
        if k:
            who = _short(r["name"]) if r["kind"] == "ladder" else \
                ("" if one else _gname(r["group"]) + " ") + f"{r['promoter']} clone {r['clone']}"
            sat.setdefault(who, []).append(f"{k} {r['channel']}")
    saturated = ("Cells with saturated pixels are left out (" + "; ".join(f"{w}: {', '.join(v)}" for w, v in sat.items())
                 + "), so these read a little low." if sat else "")
    return [f"Total brightness = the sum over the whole cell (not the average), so clones can be put next to "
            f"the reference strains {listed} (grey).", order, saturated,
            "Whiskers: 95 % confidence interval. Darker bar = clone 2. Green and red use different units."]


def fig_reference_strains(run, groups, title):
    if run.ladder.empty:
        return None
    refs = run.ladder[run.ladder["kind"] == "ladder"]
    samp = run.samples(run.ladder, groups)
    chans, one = run.channels(refs), len(groups) == 1
    if not chans or samp.empty:
        return None
    built, any_clone = [], False
    for ch in chans:
        r = refs[refs["channel"] == ch].sort_values("ladder_rank")
        rows = [{"label": f"{_short(x['name'])} (reference)", "v": x["integrated_mean"], "lo": x["ci_low"],
                 "hi": x["ci_high"], "colour": GREY, "expressing": True} for _, x in r.iterrows()]
        clones = _clone_rows(run, samp[samp["channel"] == ch], ch, groups, "integrated_mean", "ci_low", "ci_high", one)
        any_clone |= bool(clones)
        built.append((ch, rows + clones, float(r.iloc[0]["integrated_mean"]), _short(r.iloc[0]["name"])))
    if not any_clone:                                  # no clone of these groups to put on the ladder
        return None
    nrows = max(len(b[1]) for b in built)
    fig, axes = plt.subplots(1, len(chans), figsize=(6 * len(chans), 1.2 + 0.3 * nrows + 0.35 * len(groups)),
                             squeeze=False)
    xmax = float(pd.concat([refs, samp])["ci_high"].max()) * 1.45
    for ax, (ch, rows, top_v, top_name) in zip(axes[0], built):
        def label(r, top_v=top_v, top_name=top_name):
            f = r["v"] / top_v
            if np.isclose(f, 1):
                return _millions(r["v"])
            return f"{_millions(r['v'])}  ({f * 100:.1f} % of {top_name})" if f < 0.1 else \
                f"{_millions(r['v'])}  ({f * 100:.0f} % of {top_name})"
        _hbars(ax, rows, label, xmax, "total brightness per cell (millions of counts)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:.0f}"))
        ax.set_title(_cap(CH_NAME[ch]), loc="left")
    _title(fig, title)
    _caption(fig, _ladder_caption(run, refs, chans, groups, one))
    fig.tight_layout()
    return fig


def fig_nucleus(run, groups, title):
    if run.loc.empty:
        return None
    refs = run.loc[run.loc["role"] != "sample"].copy()
    samp = run.samples(run.loc, groups).copy()
    chans, one = run.channels(samp), len(groups) == 1
    if not chans:
        return None
    for d in (refs, samp):
        for c in ("nuc_fraction_median", "ci_low", "ci_high"):
            d[c] = d[c] * 100
    refs["o"] = refs["expected_localisation"].map(LOC_ORDER)
    refs = refs.sort_values(["o", "unit"])
    built = []
    for ch in chans:
        r = refs[refs["channel"] == ch]
        rows = [{"label": f"{_short(x['unit'])} ({LOC_WORD.get(x['expected_localisation'], x['expected_localisation'])} ref.)",
                 "v": x["nuc_fraction_median"], "lo": x["ci_low"], "hi": x["ci_high"], "colour": GREY,
                 "expressing": True} for _, x in r.iterrows()]
        rows += _clone_rows(run, samp[samp["channel"] == ch], ch, groups, "nuc_fraction_median", "ci_low",
                            "ci_high", one)
        nuc = r.loc[r["expected_localisation"] == "nucleus", "nuc_fraction_median"]
        band = (float(nuc.min()), float(nuc.max()), "range of the\nnuclear references") if len(nuc) else None
        built.append((ch, rows, band))
    nrows = max(len(b[1]) for b in built)
    if not all(b[1] for b in built):
        return None
    fig, axes = plt.subplots(1, len(chans), figsize=(6 * len(chans), 1.4 + 0.3 * nrows + 0.35 * len(groups)),
                             squeeze=False)
    xmax = float(pd.concat([refs, samp])["ci_high"].max()) * 1.3
    for ax, (ch, rows, band) in zip(axes[0], built):
        _hbars(ax, rows, lambda r: f"{r['v']:.0f} %", xmax, "share of the cell's signal inside the nucleus",
               band=band)
        ax.xaxis.set_major_formatter(PCT)
        ax.set_title(_cap(CH_NAME[ch]), loc="left")
    cyto = refs.loc[refs["expected_localisation"] == "cytoplasm", "nuc_fraction_median"]
    even = (f", so even a protein spread evenly (the cytoplasm references) reads about "
            f"{cyto.min():.0f}–{cyto.max():.0f} %" if len(cyto) else "")
    _title(fig, title)
    _caption(fig, [
        "Median over the cells, with 95 % confidence interval. There is no nuclear stain: the nucleus is taken "
        f"as the brightest part of each cell{even}.",
        "Read the clones against the reference strains (grey), not as absolute values"
        + (": inside the shaded range = as nuclear as the nuclear references." if any(b[2] for b in built) else "."),
        "Darker bar = clone 2."])
    fig.tight_layout()
    return fig


# ------------------------------------------------- spread vs brightness --

def _crowded(cx, cy, x, y, right):
    """Is there a grey point just right (or left) of (x, y), where a label would go?"""
    k = np.log10(cx / x)
    near = ((k > 0) & (k < 0.55)) if right else ((k < 0) & (k > -0.55))
    return bool(np.any(near & (np.abs(cy - y) < 8)))


def _scatter_panel(ax, run, ctrl, samp, g, ch, xlim, ymax):
    c = ctrl[ctrl["channel"] == ch]
    cx, cy = c["mean"].to_numpy(float), c["cv"].to_numpy(float) * 100
    ax.errorbar(cx, cy, yerr=[cy - c["cv_ci_low"] * 100, c["cv_ci_high"] * 100 - cy], fmt="o", color=GREY,
                ecolor="#d4d4d4", elinewidth=1.0, markersize=5, zorder=2)
    s = samp[(samp["group"] == g) & (samp["channel"] == ch)]
    for prom in (run.test, run.ref):
        d = s[s["promoter"] == prom]
        if d.empty:
            continue
        for _, r in d.iterrows():
            col = _clone_colour(ch, r["clone"])
            ax.errorbar(r["mean"], r["cv"] * 100, yerr=[[(r["cv"] - r["cv_ci_low"]) * 100],
                                                        [(r["cv_ci_high"] - r["cv"]) * 100]],
                        fmt="o" if prom == run.test else "s", color=col, ecolor=col, elinewidth=1.2,
                        markersize=8, markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        # test promoter labelled to the left, reference to the right; one label when the clones sit together
        left = prom == run.test
        close = (len(d) == 2 and abs(np.log10(d["mean"].iloc[0] / d["mean"].iloc[1])) < 0.25
                 and abs(d["cv"].iloc[0] - d["cv"].iloc[1]) * 100 < 12)
        if close:
            spots = [(prom, d["mean"].min() if left else d["mean"].max(), d["cv"].mean() * 100)]
        else:
            spots = [(f"{prom} {r['clone']}", r["mean"], r["cv"] * 100) for _, r in d.iterrows()]
        for text, x, y in spots:
            side_left = left
            if left and np.log10(x / xlim[0]) < 0.6:          # too close to the axis
                side_left = False
            if not left and _crowded(cx, cy, x, y, right=True):   # keep clear of the grey points
                side_left = True
            ax.annotate(text, (x, y), xytext=(-9 if side_left else 9, 0), textcoords="offset points",
                        ha="right" if side_left else "left", va="center", fontsize=8.5, color=TEXT, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_formatter(PCT)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def fig_noise_vs_brightness(run, groups, title):
    if run.noise.empty:
        return None
    ok = run.noise["cv"].notna() & (run.noise["mean"] > 0)
    ctrl = run.noise[ok & (run.noise["role"] != "sample")]
    samp = run.samples(run.noise[ok], groups)
    samp = samp[samp["expressing"] & samp["promoter"].isin([run.test, run.ref])]
    chans, one = run.channels(samp), len(groups) == 1
    if not chans:
        return None
    shown = pd.concat([ctrl, samp])                    # not-expressing clones have no spread: not drawn
    xlim = (float(shown["mean"].min()) * 0.5, float(shown["mean"].max()) * 2.2)
    ymax = float(shown["cv_ci_high"].max()) * 100 * 1.08
    fig, axes = plt.subplots(len(groups), len(chans), sharey=True, squeeze=False,
                             figsize=(5.25 * len(chans), 4.2 if one else 3.0 * len(groups) + 0.4))
    for ci, ch in enumerate(chans):
        for gi, g in enumerate(groups):
            ax = axes[gi][ci]
            _scatter_panel(ax, run, ctrl, samp, g, ch, xlim, ymax)
            ax.set_title(_cap(CH_NAME[ch]) if one else f"{_gname(g)}, {CH_NAME[ch]}", loc="left")
            if gi == len(groups) - 1:
                ax.set_xlabel("average brightness per cell (counts, log scale)")
            if ci == 0:
                ax.set_ylabel("spread between cells\n(SD as % of average)")
    names = list(dict.fromkeys(_short(u) for u in ctrl["unit"]))
    dark = run.samples(run.noise, groups)
    _title(fig, title)
    _caption(fig, [
        f"Each coloured point is one clone (circle = {run.test}, square = {run.ref}, darker = clone 2; one label "
        "when both clones sit together). Bars: 95 % confidence interval.",
        f"Grey points: the reference strains ({', '.join(names)}), for context." if names else "",
        "Spread = standard deviation of a clone's cells as % of their average. Brightness on a log scale. "
        "Dimmer strains tend to vary more, so compare promoters at similar brightness.",
        "Not-expressing clones are left out (no spread)." if len(dark) and (~dark["expressing"]).any() else "",
        "Green and red brightness use different units."])
    fig.tight_layout(h_pad=1.6)
    return fig


# ------------------------------------------------------ overview (all groups) --

OV_POS = [0.0, 0.9, 2.1, 3.0]      # the four clone bars of one group
OV_STEP = 4.4                      # from one group to the next


def _abbr(run):
    a, b = run.test[:1].upper(), run.ref[:1].upper()
    return (a, b) if a != b else (run.test[:3], run.ref[:3])


def _ov_clones(ax, run, d, ch, groups, value, lo, hi, top):
    """Every clone of every group as a thin bar, labelled S1 S2 T1 T2 under each group."""
    abbr = dict(zip((run.test, run.ref), _abbr(run)))
    xs, labels = [], []
    for gi, g in enumerate(groups):
        for dx, (prom, clone) in zip(OV_POS, run.order):
            x = gi * OV_STEP + dx
            xs.append(x)
            labels.append(f"{abbr[prom]}{clone}")
            r = d[(d["group"] == g) & (d["promoter"] == prom) & (d["clone"] == clone)]
            if r.empty:
                continue
            r = r.iloc[0]
            v = r[value]
            if r["expressing"] and np.isfinite(v):
                ax.bar(x, v, width=0.8, color=_clone_colour(ch, clone), zorder=2)
                ax.errorbar(x, v, yerr=[[v - r[lo]], [r[hi] - v]], fmt="none", ecolor=WHISKER, elinewidth=0.8,
                            capsize=2, zorder=3)
            else:
                ax.annotate("n.e.", (x, 0), xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7, color=MUTED)
        _under(ax, gi * OV_STEP + (OV_POS[0] + OV_POS[-1]) / 2, _gname(g), 14, fontsize=8.5,
               fontweight="bold", color=TEXT)
    ax.set_xticks(xs, labels, fontsize=7)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.7, (len(groups) - 1) * OV_STEP + OV_POS[-1] + 0.7)
    ax.set_ylim(0, top * 1.12)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)


def fig_overview(run, groups, title):
    e = run.samples(run.expr, groups)
    chans = run.channels(e)
    if not chans or run.noise.empty or run.loc.empty or not _metrics(run):
        return None
    n = run.samples(run.noise, groups).copy()
    s = run.samples(run.loc, groups).copy()
    refs = run.loc[(run.loc["role"] != "sample") & (run.loc["expected_localisation"] == "nucleus")]
    for c in ("cv", "cv_ci_low", "cv_ci_high"):
        n[c] = n[c] * 100
    for c in ("nuc_fraction_median", "ci_low", "ci_high"):
        s[c] = s[c] * 100
    fig, axes = plt.subplots(4, len(chans), figsize=(5.6 * len(chans), 11.5), squeeze=False)
    on_n = n[n["expressing"]]
    spread_top = float(on_n["cv_ci_high"].max()) if len(on_n) else 100.0
    nuc_top = max(float(s["ci_high"].max()), float(refs["nuc_fraction_median"].max()) * 100 if len(refs) else 0)
    ratio_top, band = 0.0, False
    for ci, ch in enumerate(chans):
        ax = axes[0][ci]
        for gi, g in enumerate(groups):
            ratio_top = max(ratio_top, _ratio_mark(ax, run, gi, g, ch, "mean", REPORTER_COLOUR[ch]))
        ax.set_xticks(range(len(groups)), [_gname(g) for g in groups])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PCT)
        ax.set_title(f"{_cap(run.test)} as % of {run.ref}, {CH_NAME[ch].split(' (')[0]}", loc="left")

        on = e[(e["channel"] == ch) & e["expressing"]]
        _ov_clones(axes[1][ci], run, e[e["channel"] == ch], ch, groups, "mean", "ci_low", "ci_high",
                   float(on["ci_high"].max()) if len(on) else 1.0)
        axes[1][ci].yaxis.set_major_formatter(COUNTS)
        axes[1][ci].set_title(f"Average brightness per cell, {CH_NAME[ch].split(' (')[0]}", loc="left")

        _ov_clones(axes[2][ci], run, n[n["channel"] == ch], ch, groups, "cv", "cv_ci_low", "cv_ci_high", spread_top)
        axes[2][ci].yaxis.set_major_formatter(PCT)
        axes[2][ci].set_title(f"Spread between cells, {CH_NAME[ch].split(' (')[0]}", loc="left")

        ax = axes[3][ci]
        nuc = refs.loc[refs["channel"] == ch, "nuc_fraction_median"] * 100
        if len(nuc):
            ax.axhspan(float(nuc.min()), float(nuc.max()), color="#ececec", zorder=0)
            band = True
        _ov_clones(ax, run, s[s["channel"] == ch], ch, groups, "nuc_fraction_median", "ci_low", "ci_high", nuc_top)
        ax.yaxis.set_major_formatter(PCT)
        ax.set_title(f"Share of the signal in the nucleus, {CH_NAME[ch].split(' (')[0]}", loc="left")
    for ci in range(len(chans)):
        axes[0][ci].set_ylim(0, max(ratio_top * 1.3, 10))
    for ri, label in enumerate((f"% of {run.ref}", "counts", "SD as % of average", "% inside the nucleus")):
        axes[ri][0].set_ylabel(label)
    a, b = _abbr(run)
    _title(fig, title)
    _caption(fig, [
        "A summary of the figures below, which give every number.",
        f"Top row: {run.test} brightness as % of {run.ref} in the same group, both clones pooled; a line "
        'instead of a bar spans the clone-by-clone values where there is no pooled value, and "no ratio" means '
        "no expressing pair to compare.",
        f"Other rows: {a}1, {a}2 = {run.test} clone 1 and 2, {b}1, {b}2 = {run.ref} clone 1 and 2 (darker = "
        "clone 2); n.e. = not expressing. Whiskers: 95 % confidence interval.",
        "Grey band: range of the nuclear reference strains." if band else "",
        "Green and red brightness use different units; the other rows are unitless."])
    fig.tight_layout(h_pad=2.0)
    return fig


# --------------------------------------------------------------------- api --

def _draw(run, groups, figdir: Path, prefix: str, suffix: str, who: str) -> dict[str, Path]:
    figdir.mkdir(parents=True, exist_ok=True)
    one = len(groups) == 1
    made = {}
    with plt.rc_context():
        plots._style()
        plt.rcParams.update(FONTS)
        figures = {
            "promoter_strength": (lambda: fig_promoter_group(run, groups[0], f"{who}: how strong is the {run.test} "
                                                             f"promoter compared with {run.ref}?")) if one else
                                 (lambda: fig_promoter_all(run, groups, f"{who}: how strong is the {run.test} "
                                                           f"promoter compared with {run.ref}?")),
            "brightness": lambda: fig_brightness(run, groups, f"{who}: how bright are the cells of each clone?"),
            "spread": lambda: fig_spread(run, groups, f"{who}: how much do cells of the same clone differ?"),
            "reference_strains": lambda: fig_reference_strains(
                run, groups, f"{who}: how bright are the clones compared with the reference strains?"),
            "nucleus": lambda: fig_nucleus(run, groups, f"{who}: how much of each protein sits in the nucleus?"),
            "noise_vs_brightness": lambda: fig_noise_vs_brightness(run, groups,
                                                                   f"{who}: are dimmer clones more variable?"),
        }
        if not one:
            figures["overview"] = lambda: fig_overview(run, groups, f"{who} at a glance")
        for stem, make in figures.items():
            fig = make()
            if fig is not None:
                made[stem] = _save(fig, run, figdir, f"{prefix}{stem}{suffix}")
    return made


def draw_group(tables: dict, settings: dict, group: str, figdir: Path) -> dict[str, Path]:
    """One group's figures as <stem>_<group>.png; returns {stem: path} for those drawn."""
    return _draw(_Run(tables, settings, group), [group], Path(figdir), "", f"_{group}", _gname(group))


def draw_all(tables: dict, settings: dict, groups: list[str], figdir: Path) -> dict[str, Path]:
    """Every group compared as compare_<stem>.png; returns {stem: path} for those drawn."""
    return _draw(_Run(tables, settings), list(groups), Path(figdir), "compare_", "", "All groups")
