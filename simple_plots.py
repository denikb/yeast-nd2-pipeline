"""
simple_plots.py - the figures shown on the results pages, in the style of the course website's
flow-cytometry figures: box plots of the single cells on one axis per figure, the green
constructs on the left and the red ones on the right, the key number written above each box and
a short note under the figure.

    box       the middle half of the cells (25th-75th percentile); thick line = the median cell
    whiskers  10th-90th percentile
    dots      each clone's own value, beside its box
    dashed    a reference strain, or a construct whose signal is not above background

The boxes are drawn from the single cells the analysis used (cells.csv: the cells that passed the
filters, in the analysed field sets), checked first against the tables; every number written on
a figure is read from the analysis tables. Called by make_results_page.py:

    draw_group(tables, settings, "G3", figdir, cells)                one group      -> <name>_G3.png
    draw_all(tables, settings, groups, figdir, cells, highlight)     groups compared -> compare_<name>.png

`tables` maps a table name (expression, noise, promoter_ratio, ladder, localisation,
settings_used) to its DataFrame, `settings` is the run's analysis settings (analysis_log.json) and
`highlight` an optional group drawn with a heavier outline (and ringed in the noise figure). A
figure whose table or cells are missing is skipped. The run's own, detailed figures (plots.py)
are not changed.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator  # noqa: E402

import plots  # noqa: E402  (reporter colours, shared with the run's detailed figures)

INK, MUTED, AXIS, DIVIDER, TEAL, REF = "#142024", "#6f7b80", "#5a6d75", "#d8e2e4", "#17666e", "#a3aeb2"
BAND = "#eef2f3"
COLOUR = plots.REPORTER_COLOUR
CHANS = ("green", "red")
CH_HEAD = {"green": "green reporter · mNeonGreen", "red": "red reporter · mScarlet-I"}
LOC_ORDER = {"nucleus": 0, "cytoplasm": 1, "plasma_membrane": 2}
LOC_WORD = {"nucleus": "nucleus", "cytoplasm": "cytoplasm", "plasma_membrane": "membrane"}
WIDE_CV_CI = 0.5   # as on the results page: a CV interval wider than this is too uncertain to read
PCTL = (10, 25, 50, 75, 90)
BOX_W, CAP, DOT_DX = 0.46, 0.11, 0.40          # in box slots
GROUP_GAP, CHAN_GAP = 0.7, 1.8
FILL = {"solid": 0.45, "light": 0.2, "ref": 0.2, "dark": 0.14}
COUNTS = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def _rc() -> dict:
    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ("IBM Plex Sans", "Helvetica Neue", "Arial") if f in have] + ["DejaVu Sans"]
    return {"font.family": "sans-serif", "font.sans-serif": fonts, "font.size": 8.0, "text.color": INK,
            "axes.edgecolor": AXIS, "axes.linewidth": 1.1, "axes.labelcolor": INK, "axes.labelsize": 8.6,
            "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
            "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
            "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
            "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "xtick.major.size": 4, "ytick.major.size": 4,
            "xtick.minor.size": 0, "ytick.minor.size": 0, "legend.frameon": False, "svg.fonttype": "none",
            "lines.solid_capstyle": "butt"}


# ------------------------------------------------------------------- data --

def _clone_text(v) -> str:
    return "" if pd.isna(v) else str(v).removesuffix(".0")


class _Run:
    """The tables and cells the figures need, tidied: clones as '1'/'2', groups as text and
    `expressing` filled in (a single-group analysis has no such column; every clone counts as
    expressing). The cells are checked against the expression table."""

    def __init__(self, tables: dict, settings: dict, cells: pd.DataFrame | None = None,
                 group: str | None = None, highlight: str | None = None):
        self.test = settings.get("promoter_test", "synthetic")
        self.ref = settings.get("promoter_reference", "TEF")
        self.order = [(self.test, "1"), (self.test, "2"), (self.ref, "1"), (self.ref, "2")]
        self.dpi = int(settings.get("figure_dpi", 200))
        self.highlight = highlight
        self.expr = self._tidy(tables.get("expression"), group, "mean")
        self.noise = self._tidy(tables.get("noise"), group, "mean")
        self.ratio = self._tidy(tables.get("promoter_ratio"), group)
        self.ladder = self._tidy(tables.get("ladder"), group)
        self.loc = self._tidy(tables.get("localisation"), group)
        used = tables.get("settings_used")
        self.bfp_min = (float(used["bfp_positive_min_bfp_mean"].iloc[0])
                        if used is not None and "bfp_positive_min_bfp_mean" in used and len(used) else np.nan)
        self._prom = {}
        for d in (self.expr, self.noise):
            if {"construct", "promoter"} <= set(d.columns):
                self._prom.update(zip(d["construct"].astype(str), d["promoter"].astype(str)))
        if len(self.ladder):
            self.ladder["promoter"] = self.ladder["name"].map(self.promoter)
        if len(self.loc):
            self.loc["promoter"] = self.loc["construct"].map(self.promoter)
        self._clone_cells, self._strain_cells = {}, {}
        if cells is not None and len(cells):
            c = cells.assign(clone=cells["clone"].map(_clone_text), group=cells["group"].fillna("").astype(str))
            for k, d in c[c["role"] == "sample"].groupby(["group", "construct", "clone"]):
                self._clone_cells[tuple(map(str, k))] = d
            for k, d in c[c["role"] != "sample"].groupby(["strain", "reporter_channel"]):
                self._strain_cells[tuple(map(str, k))] = d
        self.has_cells = bool(self._clone_cells)
        self._check()

    def promoter(self, construct) -> str:
        return self._prom.get(str(construct), str(construct).split("_")[0])

    @staticmethod
    def _tidy(df, group, metric=None) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        d = df.copy()
        if metric is not None and "metric" in d:
            d = d[d["metric"] == metric].copy()
        if "group" not in d:                      # a single-group ladder table has no group column
            d["group"] = group or ""
        d["group"] = d["group"].fillna("").astype(str)
        for c in ("clone", "test_clone", "reference_clone"):
            if c in d:
                d[c] = d[c].map(_clone_text)
        d["expressing"] = (~d["expressing"].astype(str).str.strip().str.lower().isin(["false", "0"])
                           if "expressing" in d else True)
        return d

    def _check(self) -> None:
        """The boxes must show the cells the tables were computed from."""
        if not self.has_cells or self.expr.empty:
            return
        bad = []
        for _, r in self.expr[self.expr["role"] == "sample"].iterrows():
            x = self.values(r["group"], r["construct"], r["clone"], r["channel"], "mean")
            if len(x) != int(r["n"]) or not np.isclose(x.mean() if len(x) else np.nan, r["mean"], rtol=1e-6):
                bad.append(f"{r['group']} {r['construct']} #{r['clone']}: {int(r['n'])} cells in the table, "
                           f"{len(x)} in cells.csv")
        if bad:
            raise ValueError("cells.csv does not hold the cells these tables were computed from ("
                             + "; ".join(bad[:3]) + ") - rerun the analysis on it")

    # single cells
    def _pick(self, d, ch, what) -> np.ndarray:
        if d is None or d.empty:
            return np.array([])
        if what == "bfp_ratio":                   # as the analysis: TagBFP-positive cells only
            d = d[d["bfp_mean"] >= self.bfp_min]
        col = f"{ch}_{what}"
        return d[col].dropna().to_numpy(float) if col in d else np.array([])

    def values(self, g, construct, clone, ch, what) -> np.ndarray:
        return self._pick(self._clone_cells.get((str(g), str(construct), str(clone))), ch, what)

    def ref_values(self, strain, ch, what) -> np.ndarray:
        return self._pick(self._strain_cells.get((str(strain), str(ch))), ch, what)

    def clones(self, g, ch, prom, fallback=False) -> list[dict]:
        """The clones of one promoter in one group and colour: construct, clone, value (mean per
        cell, from the expression table), expressing. With fallback, a run without an expression
        table takes the constructs from the promoter-ratio table and the clones from the cells."""
        if len(self.expr):
            d = self.expr[(self.expr["role"] == "sample") & (self.expr["group"] == g)
                          & (self.expr["channel"] == ch) & (self.expr["promoter"] == prom)].sort_values("clone")
            return [dict(construct=r["construct"], clone=r["clone"], value=r["mean"], expressing=bool(r["expressing"]))
                    for _, r in d.iterrows()]
        if not fallback or self.ratio.empty:
            return []
        r = self.ratio[(self.ratio["group"] == g) & (self.ratio["channel"] == ch)]
        col = "test_construct" if prom == self.test else "reference_construct"
        out = []
        for k in sorted(set(r[col].dropna().astype(str))):
            for (gg, kk, cl), d in sorted(self._clone_cells.items()):
                x = self._pick(d, ch, "mean")
                if gg == g and kk == k and len(x):
                    out.append(dict(construct=k, clone=cl, value=float(x.mean()), expressing=True))
        return out

    @staticmethod
    def samples(d: pd.DataFrame, groups) -> pd.DataFrame:
        if d.empty:
            return d
        is_sample = d["role"] == "sample" if "role" in d else d["kind"] == "sample"
        return d[is_sample & d["group"].isin(list(groups))]

    @staticmethod
    def channels(d: pd.DataFrame) -> list[str]:
        return [] if d.empty else [c for c in CHANS if (d["channel"] == c).any()]


# ---------------------------------------------------------------- helpers --

def _gname(g):
    return f"Group {g[1:]}" if g[1:].isdigit() else g


def _short(name):
    return str(name).split("-")[0]


def _sig(v) -> str:
    """Two significant figures, trailing zeros kept: 0.20, 0.048, 0.14."""
    return f"{v:#.2g}".rstrip(".")


def _abbr(run):
    a, b = run.test[:1].upper(), run.ref[:1].upper()
    return (a, b) if a != b else (run.test[:3], run.ref[:3])


def _caption(fig, parts):
    width = int(fig.get_figwidth() * 18)        # characters that fit at 7 pt
    fig.text(0.01, -0.01, textwrap.fill(" ".join(p for p in parts if p), width), ha="left", va="top",
             fontsize=7, color=MUTED)


def _save(fig, run, figdir: Path, name: str) -> Path:
    p = figdir / f"{name}.png"
    fig.savefig(p, dpi=run.dpi, bbox_inches="tight")
    plt.close(fig)
    return p


def _uncertain(run, groups, one) -> str:
    """Clones whose spread interval is too wide to read (few cells), named for the note."""
    n = run.samples(run.noise, groups)
    if n.empty:
        return ""
    w = n[n["expressing"] & ((n["cv_ci_high"] - n["cv_ci_low"]) > WIDE_CV_CI)]
    w = w.assign(_p=w["promoter"].map({run.test: 0, run.ref: 1})).sort_values(["group", "channel", "_p", "clone"])
    names = [("" if one else r["group"] + " ") + f"{r['promoter']} {r['channel']} #{r['clone']} "
             f"({int(r['n']):,} cells)" for _, r in w.iterrows()]
    return f"Few cells, so very uncertain: {', '.join(names)}." if names else ""


# ------------------------------------------------------------------ boxes --

@dataclass
class Slot:
    """One box (or a note where there is none) at x."""
    x: float
    colour: str
    values: np.ndarray | None = None
    style: str = "solid"      # solid | light (÷ TagBFP) | ref (reference strain) | dark (not above background)
    dots: list = field(default_factory=list)
    label: str = ""
    note: str = ""
    flag: str = ""            # written at the bottom when there is no box
    flag_strong: bool = False
    flag_x: float | None = None   # where the flag is centred (default: x)
    heavy: bool = False
    tick: str = ""
    bold: bool = False
    q: np.ndarray | None = None

    def __post_init__(self):
        v = np.asarray(self.values if self.values is not None else [], float)
        v = v[np.isfinite(v)]
        self.q = np.percentile(v, PCTL) if len(v) else None
        self.dots = [float(d) for d in self.dots if np.isfinite(d)]


def _limits(slots, log, zero=False, extra=()) -> tuple[float, float]:
    """y range of everything drawn, with room above for the numbers. Not-above-background boxes
    do not set the range (near zero they would stretch a log axis over decades of nothing; they
    sit at the bottom under their note instead)."""
    lo_v, hi_v = list(extra), list(extra)
    for s in slots:
        if s.q is not None and s.style != "dark":
            lo_v.append(s.q[0])
            hi_v.append(s.q[4])
        lo_v += s.dots
        hi_v += s.dots
    if log:
        lo_v, hi_v = [v for v in lo_v if v > 0], [v for v in hi_v if v > 0]
        if not lo_v:
            return 1.0, 10.0
        lo, hi = min(lo_v) / 1.8, max(hi_v)
        return lo, hi * (hi / lo) ** 0.22
    if not lo_v:
        return 0.0, 1.0
    lo, hi = min(lo_v), max(hi_v)
    pad = (hi - lo) or abs(hi) or 1.0
    return (min(0.0, lo) if zero else lo - 0.08 * pad), hi + 0.26 * pad


def _draw(ax, s: Slot, lo, log, size=7.4):
    c = s.colour
    top = None
    if s.q is not None:
        q = [max(v, lo) for v in s.q] if log else list(s.q)
        ls = (0, (4, 3)) if s.style in ("ref", "dark") else "solid"
        ax.plot([s.x, s.x], [q[0], q[1]], color=c, lw=1.2, ls=ls, zorder=2)
        ax.plot([s.x, s.x], [q[3], q[4]], color=c, lw=1.2, ls=ls, zorder=2)
        for y in (q[0], q[4]):
            ax.plot([s.x - CAP, s.x + CAP], [y, y], color=c, lw=1.2, zorder=2)
        ax.add_patch(Rectangle((s.x - BOX_W / 2, q[1]), BOX_W, q[3] - q[1], facecolor=to_rgba(c, FILL[s.style]),
                               edgecolor=c, lw=2.4 if s.heavy else 1.2, ls=ls, zorder=3))
        ax.plot([s.x - BOX_W / 2, s.x + BOX_W / 2], [q[2], q[2]], color=c, lw=2.4, zorder=4)
        top = q[4]
    dots = [d for d in s.dots if d > 0 or not log]
    if dots:
        ax.plot([s.x - DOT_DX] * len(dots), dots, "o", ms=4.6, color=c, alpha=0.9, mec="none", zorder=4)
        top = max(dots) if top is None else max(top, max(dots))
    if top is not None and (s.label or s.note):
        strong = s.style == "dark"
        lines = s.label.count("\n") + 1 if s.label else 0
        if s.label:
            ax.annotate(s.label, (s.x, top), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=size, color=c if strong else INK, fontweight="bold" if strong else "normal",
                        linespacing=1.05, zorder=5)
        if s.note:
            ax.annotate(s.note, (s.x, top), xytext=(0, 4 + lines * size * 1.2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=size - 0.8, color=MUTED, linespacing=1.05, zorder=5)
    if s.q is None and s.flag:
        ax.annotate(s.flag, (s.x if s.flag_x is None else s.flag_x, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size - 0.6, color=c if s.flag_strong else MUTED,
                    fontweight="bold" if s.flag_strong else "normal", linespacing=1.05, zorder=5)


def _panel(ax, slots, log, lo, hi, size=7.4, rotate=False, tick_size=7.8):
    for s in slots:
        _draw(ax, s, lo, log, size)
    xs = [s.x for s in slots]
    ax.set_xticks(xs, [s.tick for s in slots], fontsize=tick_size, rotation=90 if rotate else 0)
    for t, s in zip(ax.get_xticklabels(), slots):
        if s.bold:
            t.set_fontweight("bold")
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(min(xs) - 0.5 - DOT_DX, max(xs) + 0.6)
    if log:
        ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    if log:
        ax.yaxis.set_minor_locator(NullLocator())


def _log_ticks(ax, subs=(1.0,), fmt=COUNTS):
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(fmt)


def _layout(n_chans, n_groups, k):
    """x of box j of group gi in colour ci, the centre of each group, each colour's span and the
    dividers between colours."""
    pos, centre, spans, divs = {}, {}, [], []
    x = 0.0
    for ci in range(n_chans):
        first = x
        for gi in range(n_groups):
            for j in range(k):
                pos[ci, gi, j] = x
                x += 1.0
            centre[ci, gi] = (pos[ci, gi, 0] + pos[ci, gi, k - 1]) / 2
            x += GROUP_GAP
        last = x - GROUP_GAP - 1.0
        spans.append((first, last))
        if ci < n_chans - 1:
            divs.append(last + (1.0 + CHAN_GAP) / 2)
        x = last + 1.0 + CHAN_GAP
    return pos, centre, spans, divs


def _frame(ax, spans, divs, chans, headers=True):
    for x in divs:
        ax.axvline(x, color=DIVIDER, lw=1.5, zorder=0)
    if headers:
        for (x0, x1), ch in zip(spans, chans):
            ax.annotate(CH_HEAD[ch], ((x0 + x1) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, 8),
                        textcoords="offset points", ha="center", va="bottom", color=COLOUR[ch],
                        fontweight="bold", fontsize=8.6, annotation_clip=False)


def _group_names(ax, run, groups, chans, centre, pts=16):
    for ci in range(len(chans)):
        for gi, g in enumerate(groups):
            ax.annotate(g, (centre[ci, gi], 0), xycoords=("data", "axes fraction"), xytext=(0, -pts),
                        textcoords="offset points", ha="center", va="top", fontsize=8.2, annotation_clip=False,
                        fontweight="bold" if g == run.highlight else "normal")


def _width(slots, per_unit, base=1.5, least=5.2):
    xs = [s.x for s in slots]
    return max(least, base + per_unit * (max(xs) - min(xs) + 1.5))


def _band(ax, x0, x1, lo, hi):
    ax.fill_between([x0 - 0.75, x1 + 0.75], lo, hi, color=BAND, lw=0, zorder=0)


def _ref_line(ax, y, text, lw=1.6, outside=False):
    """A dashed teal line at y, named at the right end (outside the axes where boxes sit on it)."""
    ax.axhline(y, color=TEAL, lw=lw, ls=(0, (5, 4)), zorder=1)
    if outside:
        ax.annotate(text, (1, y), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center", color=TEAL, fontsize=7.4, linespacing=1.05, annotation_clip=False)
    else:
        ax.annotate(text, (1, y), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                    ha="right", va="bottom", color=TEAL, fontsize=7.4)


def _heavy_note(run, groups) -> str:
    return (f"Heavier outline: {_gname(run.highlight)}." if run.highlight and run.highlight in groups
            and len(groups) > 1 else "")


# ------------------------------------------------- promoter strength (÷ TEF) --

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


def _metrics(run):
    m = [] if run.ratio.empty else list(run.ratio["metric"].unique())
    return [x for x in ("mean", "bfp_ratio") if x in m]


def _ratio_slot(run, g, ch, metric, x, dense=False) -> Slot:
    """Every cell of the expressing test clones divided by the average of the expressing
    reference clones (as the analysis: mean of the clone means); dots = the table's clone-pair
    ratios; number = the table's pooled ratio, or the range of its clone-pair ratios. Dense: the
    longer texts broken over lines, to fit between close boxes."""
    col = COLOUR[ch]
    test, ref = run.clones(g, ch, run.test, fallback=True), run.clones(g, ch, run.ref, fallback=True)
    t_on, r_on = [c for c in test if c["expressing"]], [c for c in ref if c["expressing"]]
    if not test or not ref:
        return Slot(x, col)
    if not t_on or not r_on:
        who = run.ref if not r_on else run.test
        return Slot(x, col, flag=f"no ratio:\n{who} not\nexpressing", flag_strong=True)
    den = [run.values(g, c["construct"], c["clone"], ch, metric) for c in r_on]
    num = [run.values(g, c["construct"], c["clone"], ch, metric) for c in t_on]
    if any(len(v) == 0 for v in den + num):
        return Slot(x, col, flag="no cells\nto compare")
    vals = np.concatenate(num) / np.mean([v.mean() for v in den])
    kind, a, b, _, why = _ratio_state(run, g, ch, metric)
    pairs = run.ratio[(run.ratio["group"] == g) & (run.ratio["channel"] == ch) & (run.ratio["metric"] == metric)
                      & (run.ratio["level"] == "clone_pair")]["ratio"] if len(run.ratio) else []
    br = "\n" if dense else " "
    if kind == "pooled" or (kind == "range" and np.isclose(a, b)):
        label = _sig(a)
    elif kind == "range":
        label = f"{_sig(a)}–\n{_sig(b)}" if dense else f"{_sig(a)}–{_sig(b)}"
    else:
        label = ""
    notes = []
    if len(t_on) < len(test):
        notes.append(f"{len(t_on)} of {len(test)}{br}clones")
    if len(r_on) < len(ref):
        notes.append(f"{len(r_on)} of {len(ref)}{br}{run.ref} clones")
    if why:
        notes.append(f"not pooled:\n{why.replace(' ', br)}")
    return Slot(x, col, vals, style="solid" if metric == "mean" else "light", dots=list(pairs), label=label,
                note="\n".join(notes), heavy=g == run.highlight)


def _metric_word(metric, one):
    return "raw" if metric == "mean" else ("÷ TagBFP" if one else "÷ BFP")


def _promoter_panel(ax, run, groups, chans, metrics, headers=True, size=7.4):
    one, k = len(groups) == 1, len(metrics)
    pos, centre, spans, divs = _layout(len(chans), len(groups), k)
    slots = []
    for ci, ch in enumerate(chans):
        for gi, g in enumerate(groups):
            group = [_ratio_slot(run, g, ch, m, pos[ci, gi, j], dense=not one and k > 1) for j, m in enumerate(metrics)]
            for s, m in zip(group, metrics):
                s.tick = _metric_word(m, one) if (one or k > 1) else g
                s.bold = k == 1 and g == run.highlight
            if k > 1 and all(s.q is None and s.flag and s.flag == group[0].flag for s in group):
                group[0].flag_x = centre[ci, gi]          # one note for the group, not one per box
                for s in group[1:]:
                    s.flag = ""
            slots += group
    lo, hi = _limits(slots, log=True, extra=[1.0])
    hi = max(hi, 1.0 * (1.0 / lo) ** 0.12)
    _panel(ax, slots, True, lo, hi, size)
    _log_ticks(ax, subs=(1.0, 3.0), fmt=PLAIN)
    _ref_line(ax, 1.0, f"{run.ref} = 1")
    _frame(ax, spans, divs, chans, headers)
    if not one and k > 1:
        _group_names(ax, run, groups, chans, centre)
    ax.set_ylabel(f"{run.test} ÷ {run.ref}, same group and colour (log)")
    return slots


def fig_promoter(run, groups):
    chans, metrics = run.channels(run.ratio), _metrics(run)
    if not chans or not metrics or not run.has_cells:
        return None
    one = len(groups) == 1
    fig = plt.figure(figsize=(1, 4.3))
    ax = fig.add_subplot()
    slots = _promoter_panel(ax, run, groups, chans, metrics, size=7.4 if one else 6.8)
    fig.set_figwidth(_width(slots, 0.62 if one else 0.4))
    ranges = any(_ratio_state(run, g, ch, "mean")[0] == "range" for g in groups for ch in chans)
    _caption(fig, [
        f"Box: every cell of the {run.test} clones divided by the {run.ref} average of the same "
        f"{'colour' if one else 'group and colour'} (middle half of the cells; line = the median cell; whiskers "
        f"10th–90th percentile). Dots: each {run.test} clone against each {run.ref} clone. Number: both clones "
        "pooled (ratio of the averages)" + ("; a range of the clone-by-clone values where they cannot be pooled."
                                            if ranges or any("not pooled" in s.note for s in slots) else "."),
        "÷ TagBFP: each cell's signal divided by its own TagBFP first (TagBFP-positive cells only)."
        if "bfp_ratio" in metrics else "",
        "Unitless, so green and red compare." if one else "Unitless, so groups and colours compare.",
        _heavy_note(run, groups)])
    fig.tight_layout()
    return fig


# -------------------------------------------------------------- brightness --

def _construct_slot(run, g, ch, prom, x, abbr=None) -> Slot | None:
    cl = run.clones(g, ch, prom)
    if not cl:
        return None
    col, on = COLOUR[ch], [c for c in cl if c["expressing"]]
    use = on or cl
    vals = np.concatenate([run.values(g, c["construct"], c["clone"], ch, "mean") for c in use])
    tick = abbr or f"{prom}\n{len(vals):,} cells"
    if not on:
        return Slot(x, col, vals, style="dark", label="not above\nbackground", tick=tick, heavy=g == run.highlight)
    dots = [c["value"] for c in on]
    return Slot(x, col, vals, dots=dots, label=f"{np.mean(dots):,.0f}",
                note=f"{len(on)} of {len(cl)} clones" if len(on) < len(cl) else "", tick=tick,
                heavy=g == run.highlight)


def _brightness_panel(ax, run, groups, chans, headers=True, size=7.4):
    one = len(groups) == 1
    abbr = dict(zip((run.test, run.ref), _abbr(run)))
    pos, centre, spans, divs = _layout(len(chans), len(groups), 2)
    slots = []
    for ci, ch in enumerate(chans):
        for gi, g in enumerate(groups):
            for j, prom in enumerate((run.test, run.ref)):
                s = _construct_slot(run, g, ch, prom, pos[ci, gi, j], None if one else abbr[prom])
                slots.append(s or Slot(pos[ci, gi, j], COLOUR[ch], tick="" if one else abbr[prom]))
    lo, hi = _limits(slots, log=True)
    _panel(ax, slots, True, lo, hi, size)
    _log_ticks(ax)
    _frame(ax, spans, divs, chans, headers)
    if not one:
        _group_names(ax, run, groups, chans, centre)
    ax.set_ylabel("average fluorescence per cell\n(counts, background removed, log)")
    return slots


def fig_brightness(run, groups):
    e = run.samples(run.expr, groups)
    chans, one = run.channels(e), len(groups) == 1
    if not chans or not run.has_cells:
        return None
    fig = plt.figure(figsize=(1, 4.3))
    ax = fig.add_subplot()
    slots = _brightness_panel(ax, run, groups, chans)
    fig.set_figwidth(_width(slots, 0.62 if one else 0.4))
    a, b = _abbr(run)
    _caption(fig, [
        "Box: every cell of a construct, both clones together (middle half of the cells; line = the median cell; "
        "whiskers 10th–90th percentile). Dots: each clone's average. Number: the average over the clones.",
        "" if one else f"{a} = {run.test}, {b} = {run.ref}.",
        "Dashed: not above background (no dots, no number)." if any(s.style == "dark" for s in slots) else "",
        "Where only one clone expresses, its box and number are that clone's."
        if any(s.note for s in slots) else "",
        "Green and red are measured in different units: compare within one colour.",
        _heavy_note(run, groups)])
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ spread --

def _spread_slot(run, n, g, ch, prom, clone, x, tick) -> Slot:
    col = COLOUR[ch]
    r = n[(n["group"] == g) & (n["channel"] == ch) & (n["promoter"] == prom) & (n["clone"] == clone)]
    if r.empty:
        return Slot(x, col, tick=tick)
    r = r.iloc[0]
    if not r["expressing"] or not np.isfinite(r["cv"]):
        return Slot(x, col, flag="not\nexpr.", tick=tick)
    v = run.values(g, r["construct"], clone, ch, "mean")
    wide = (r["cv_ci_high"] - r["cv_ci_low"]) > WIDE_CV_CI
    return Slot(x, col, v / v.mean() if len(v) else None, label=f"{r['cv'] * 100:.0f} %",
                note=f"{int(r['n'])} cells" if wide else "", tick=tick, heavy=g == run.highlight)


def _spread_panel(ax, run, groups, chans, headers=True, size=7.4):
    one = len(groups) == 1
    n = run.samples(run.noise, groups)
    abbr = dict(zip((run.test, run.ref), _abbr(run)))
    pos, centre, spans, divs = _layout(len(chans), len(groups), 4)
    slots = []
    for ci, ch in enumerate(chans):
        for gi, g in enumerate(groups):
            for j, (prom, clone) in enumerate(run.order):
                tick = f"{prom}\n#{clone}" if one else f"{abbr[prom]}{clone}"
                slots.append(_spread_slot(run, n, g, ch, prom, clone, pos[ci, gi, j], tick))
    lo, hi = _limits(slots, log=False, zero=True, extra=[1.0])
    _panel(ax, slots, False, lo, hi, size, tick_size=7.8 if one else 7.0)
    _ref_line(ax, 1.0, "clone\naverage", lw=1.2, outside=True)
    ax.yaxis.set_major_formatter(PLAIN)
    _frame(ax, spans, divs, chans, headers)
    if not one:
        _group_names(ax, run, groups, chans, centre)
    ax.set_ylabel("each cell ÷ its clone's average")
    return slots


def fig_spread(run, groups):
    n = run.samples(run.noise, groups)
    chans, one = run.channels(n), len(groups) == 1
    if not chans or not run.has_cells:
        return None
    fig = plt.figure(figsize=(1, 4.3))
    ax = fig.add_subplot()
    slots = _spread_panel(ax, run, groups, chans, size=7.4 if one else 6.4)
    fig.set_figwidth(_width(slots, 0.62 if one else 0.3))
    a, b = _abbr(run)
    _caption(fig, [
        "Box: every cell of one clone divided by that clone's average, so a taller box means cells that differ "
        "more (middle half of the cells; whiskers 10th–90th percentile). Number: the spread, SD as % of the "
        "average (CV).",
        "" if one else f"{a}1, {a}2 = {run.test} clone 1 and 2, {b}1, {b}2 = {run.ref} clone 1 and 2.",
        "Not expr.: not expressing, so no spread." if any(s.flag for s in slots) else "",
        "Cells written above a box: so few that its spread is very uncertain." if any(s.note for s in slots) else "",
        "Unitless, so green and red compare." if one else "Unitless, so every group and colour compares.",
        _heavy_note(run, groups)])
    fig.tight_layout()
    return fig


# ------------------------------------------------ reference strains (ladder) --

def _ladder_caption(run, refs, groups, one):
    first = refs[refs["channel"] == refs["channel"].iloc[0]].sort_values("ladder_rank")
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
    order = (f"They were expected brightest to dimmest ({' > '.join(names)})"
             + ("; here " + "; ".join(found) + "." if found else ", and they came out in that order."))
    sat = {}
    lad = pd.concat([run.ladder[run.ladder["kind"] == "ladder"], run.samples(run.ladder, groups)])
    for _, r in lad.iterrows():
        k = 0 if pd.isna(r["n_saturated_excluded"]) else int(r["n_saturated_excluded"])
        if k:
            who = _short(r["name"]) if r["kind"] == "ladder" else \
                ("" if one else r["group"] + " ") + f"{r['promoter']} #{r['clone']}"
            sat.setdefault(who, []).append(f"{k} {r['channel']}")
    saturated = ("Cells with saturated pixels are left out (" + "; ".join(f"{w}: {', '.join(v)}" for w, v in sat.items())
                 + "), so these read a little low." if sat else "")
    return [f"Total fluorescence = the sum over the whole cell (not the average), so constructs can be put next to "
            f"the intensity-ladder strains {listed} (dashed). Brightest first.", order, saturated]


def _ladder_slots(run, groups, ch, x0, one):
    refs = run.ladder[(run.ladder["kind"] == "ladder") & (run.ladder["channel"] == ch)]
    samp = run.samples(run.ladder, groups)
    samp = samp[samp["channel"] == ch]
    items = []
    for _, r in refs.iterrows():
        items.append((r["integrated_mean"], Slot(0, COLOUR[ch], run.ref_values(r["name"], ch, "integrated"),
                                                 style="ref", tick=r["name"])))
    for (g, name), d in samp.groupby(["group", "name"], sort=True):
        on = d[d["expressing"]]
        use = on if len(on) else d
        vals = np.concatenate([run.values(g, name, c, ch, "integrated") for c in use["clone"]])
        prom = run.promoter(name)
        tick = prom if one else f"{g} {prom}"
        if len(on):
            items.append((on["integrated_mean"].mean(),
                          Slot(0, COLOUR[ch], vals, dots=list(on["integrated_mean"]), tick=tick, bold=g == run.highlight,
                               heavy=g == run.highlight,
                               note=f"{len(on)} of {len(d)}\nclones" if len(on) < len(d) else "")))
        else:
            items.append((-np.inf, Slot(0, COLOUR[ch], vals, style="dark", label="n.e.", tick=tick,
                                        bold=g == run.highlight)))
    items.sort(key=lambda it: -it[0])
    slots = [s for _, s in items]
    for i, s in enumerate(slots):
        s.x = x0 + i
    return slots


def fig_reference_strains(run, groups):
    if run.ladder.empty or not run.has_cells:
        return None
    refs = run.ladder[run.ladder["kind"] == "ladder"]
    one = len(groups) == 1
    chans = run.channels(refs)
    if not chans or run.samples(run.ladder, groups).empty:
        return None
    slots, spans, divs, shown, x = [], [], [], [], 0.0
    for ch in chans:
        s = _ladder_slots(run, groups, ch, x, one)
        if not s:
            continue
        slots += s
        shown.append(ch)
        spans.append((s[0].x, s[-1].x))
        x = s[-1].x + 1.0 + CHAN_GAP
        divs.append(s[-1].x + (1.0 + CHAN_GAP) / 2)
    if not shown:
        return None
    chans, divs = shown, divs[:-1]
    fig = plt.figure(figsize=(1, 4.8))
    ax = fig.add_subplot()
    lo, hi = _limits(slots, log=True)
    _panel(ax, slots, True, lo, hi, 7.0, rotate=True, tick_size=7.4)
    _log_ticks(ax)
    _frame(ax, spans, divs, chans)
    ax.set_ylabel("total fluorescence per cell (counts, log)")
    fig.set_figwidth(_width(slots, 0.36 if not one else 0.5))
    _caption(fig, _ladder_caption(run, refs, groups, one) + [
        "Solid: constructs, both clones together; dots = each clone's average." + (
            " n.e.: not expressing." if any(s.style == "dark" for s in slots) else ""),
        "Box: middle half of the cells, line = the median cell, whiskers 10th–90th percentile. Green and red use "
        "different units.", _heavy_note(run, groups)])
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------- nucleus --

def _loc_construct_slots(run, groups, ch, one, abbr=None):
    """[(group, promoter, Slot)] of the constructs: every cell's nuclear fraction, both clones together;
    dots = the clone medians."""
    s = run.samples(run.loc, groups)
    s = s[s["channel"] == ch]
    out = []
    for g in groups:
        for prom in (run.test, run.ref):
            d = s[(s["group"] == g) & (s["promoter"] == prom)]
            for name, dd in d.groupby("construct", sort=True):
                on = dd[dd["expressing"] & dd["nuc_fraction_median"].notna()]
                tick = abbr[prom] if abbr else (prom if one else f"{g} {prom}")
                if on.empty:
                    out.append((g, prom, Slot(0, COLOUR[ch], flag="not\nexpr.", tick=tick, bold=g == run.highlight)))
                    continue
                vals = np.concatenate([run.values(g, name, c, ch, "nuc_fraction") for c in on["clone"]])
                out.append((g, prom, Slot(0, COLOUR[ch], vals, dots=list(on["nuc_fraction_median"]), tick=tick,
                                          heavy=g == run.highlight, bold=g == run.highlight and not abbr,
                                          note=f"{len(on)} of {len(dd)}\nclones" if len(on) < len(dd) else "")))
    return out


def _nuclear_range(run, ch):
    r = run.loc[(run.loc["role"] != "sample") & (run.loc["channel"] == ch)
                & (run.loc["expected_localisation"] == "nucleus")]["nuc_fraction_median"].dropna()
    return (float(r.min()), float(r.max())) if len(r) else None


def fig_nucleus(run, groups):
    if run.loc.empty or not run.has_cells:
        return None
    one = len(groups) == 1
    chans = run.channels(run.samples(run.loc, groups))
    if not chans:
        return None
    refs = run.loc[run.loc["role"] != "sample"].copy()
    refs["o"] = refs["expected_localisation"].map(LOC_ORDER).fillna(9)
    refs = refs.sort_values(["o", "strain"])
    slots, spans, divs, bands, shown, x = [], [], [], [], [], 0.0
    for ch in chans:
        constructs = [s for _, _, s in _loc_construct_slots(run, groups, ch, one)]
        if not constructs:                       # promoters named otherwise than in the settings
            continue
        chs = [Slot(0, COLOUR[ch], run.ref_values(r["strain"], ch, "nuc_fraction"), style="ref",
                    tick=f"{_short(r['strain'])} · {LOC_WORD.get(r['expected_localisation'], r['expected_localisation'])}")
               for _, r in refs[refs["channel"] == ch].iterrows()] + constructs
        for i, s in enumerate(chs):
            s.x = x + i
        slots += chs
        shown.append(ch)
        spans.append((chs[0].x, chs[-1].x))
        bands.append(_nuclear_range(run, ch))
        divs.append(chs[-1].x + (1.0 + CHAN_GAP) / 2)
        x = chs[-1].x + 1.0 + CHAN_GAP
    if not shown:
        return None
    chans, divs = shown, divs[:-1]
    fig = plt.figure(figsize=(1, 4.8))
    ax = fig.add_subplot()
    lo, hi = _limits(slots, log=False)
    for (x0, x1), b in zip(spans, bands):
        if b:
            _band(ax, x0, x1, *b)
    _panel(ax, slots, False, lo, hi, 7.0, rotate=True, tick_size=7.4)
    ax.yaxis.set_major_formatter(PLAIN)
    _frame(ax, spans, divs, chans)
    ax.set_ylabel("nuclear fraction of each cell")
    fig.set_figwidth(_width(slots, 0.36 if not one else 0.42))
    cyto = refs.loc[refs["expected_localisation"] == "cytoplasm", "nuc_fraction_median"].dropna()
    even = (f", so even a protein spread evenly (the cytoplasm references) reads {cyto.min():.2f}–{cyto.max():.2f}"
            if len(cyto) else "")
    _caption(fig, [
        "Share of each cell's signal inside its nucleus. Dashed: reference strains of known location; solid: "
        "constructs, both clones together, dots = each clone's median."
        + (" Grey band: range of the nuclear references' medians." if any(bands) else ""),
        f"There is no nuclear stain: the nucleus is taken as the brightest part of each cell{even}. Read the "
        "constructs against the references, not as absolute values.",
        "Not expr.: not expressing, nothing to localise." if any(s.flag for s in slots) else "",
        "Box: middle half of the cells, line = the median cell, whiskers 10th–90th percentile.",
        _heavy_note(run, groups)])
    fig.tight_layout()
    return fig


def _nucleus_panel(ax, run, groups, chans, headers=True, size=7.4):
    """Constructs only (overview): every cell's nuclear fraction, band = the nuclear references."""
    abbr = dict(zip((run.test, run.ref), _abbr(run)))
    pos, centre, spans, divs = _layout(len(chans), len(groups), 2)
    slots, bands = [], []
    for ci, ch in enumerate(chans):
        got = {(g, p): s for g, p, s in _loc_construct_slots(run, groups, ch, False, abbr)}
        for gi, g in enumerate(groups):
            for j, prom in enumerate((run.test, run.ref)):
                s = got.get((g, prom)) or Slot(0, COLOUR[ch], tick=abbr[prom])
                s.x = pos[ci, gi, j]
                slots.append(s)
        bands.append(_nuclear_range(run, ch))
    lo, hi = _limits(slots, log=False, extra=[v for b in bands if b for v in b])
    for (x0, x1), b in zip(spans, bands):
        if b:
            _band(ax, x0, x1, *b)
    _panel(ax, slots, False, lo, hi, size)
    ax.yaxis.set_major_formatter(PLAIN)
    _frame(ax, spans, divs, chans, headers)
    _group_names(ax, run, groups, chans, centre)
    ax.set_ylabel("nuclear fraction\nof each cell")
    return slots


# ------------------------------------------------------ noise vs brightness --

LABEL_SPOTS = [(9, 0, "left", "center"), (-9, 0, "right", "center"), (6, 8, "left", "bottom"),
               (6, -8, "left", "top"), (-6, 8, "right", "bottom"), (-6, -8, "right", "top"),
               (0, 10, "center", "bottom"), (0, -10, "center", "top"), (24, 12, "left", "bottom"),
               (24, -12, "left", "top"), (-24, 12, "right", "bottom"), (-24, -12, "right", "top"),
               (34, 0, "left", "center"), (-34, 0, "right", "center")]   # offset (points), alignment


def _overlap(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _place_labels(ax, pts, points, avoid=(), size=7.4):
    """Name each point of pts [(x, y, text)] next to it: the first spot around the point (right,
    left, above, below, then further out with a leader line) whose label covers no point of
    `points` [(x, y, radius in points)], no label already placed and nothing in `avoid` (artists),
    else the spot that covers least."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    tr, k = ax.transData, fig.dpi / 72
    frame = ax.get_window_extent(r)
    obstacles = []
    for x, y, rad in points:
        xd, yd = tr.transform((x, y))
        obstacles.append((xd - rad * k, yd - rad * k, xd + rad * k, yd + rad * k))
    placed = [tuple(a.get_window_extent(r).extents) for a in avoid]
    for x, y, text in sorted(pts, key=lambda p: -p[1]):
        xd, yd = tr.transform((x, y))
        probe = ax.text(0, 0, text, fontsize=size)
        bb = probe.get_window_extent(r)
        probe.remove()
        w, h = bb.width, bb.height
        best = None
        for dx, dy, ha, va in LABEL_SPOTS:
            x0 = xd + dx * k - {"left": 0, "center": w / 2, "right": w}[ha]
            y0 = yd + dy * k - {"bottom": 0, "center": h / 2, "top": h}[va]
            rect = (x0, y0, x0 + w, y0 + h)
            if rect[0] < frame.x0 or rect[2] > frame.x1 or rect[1] < frame.y0 or rect[3] > frame.y1:
                continue
            cost = sum(_overlap(rect, o) for o in obstacles) + sum(_overlap(rect, p) for p in placed)
            if best is None or cost < best[0]:
                best = (cost, dx, dy, ha, va, rect)
            if cost == 0:
                break
        if best is None:
            best = (0, *LABEL_SPOTS[0], (xd, yd, xd + w, yd + h))
        _, dx, dy, ha, va, rect = best
        far = abs(dx) > 12 or abs(dy) > 11
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size,
                    color=INK, zorder=6,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6, shrinkA=0, shrinkB=6) if far else None)
        placed.append(rect)


def fig_noise_vs_brightness(run, groups):
    if run.noise.empty:
        return None
    ok = run.noise["cv2"].notna() & (run.noise["cv2"] > 0) & (run.noise["mean"] > 0)
    ctrl = run.noise[ok & (run.noise["role"] != "sample")]
    samp = run.samples(run.noise[ok], groups)
    samp = samp[samp["expressing"] & samp["promoter"].isin([run.test, run.ref])]
    if samp.empty:
        return None
    one = len(groups) == 1
    ringed = samp if one else samp[samp["group"] == run.highlight]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(ctrl["mean"], ctrl["cv2"], "o", ms=5.0, color=REF, alpha=0.85, mec="none", zorder=2)
    rest = samp.drop(ringed.index)
    for ch in CHANS:
        d = rest[rest["channel"] == ch]
        ax.plot(d["mean"], d["cv2"], "o", ms=5.6, color=COLOUR[ch], alpha=0.55, mec="none", zorder=3)
        d = ringed[ringed["channel"] == ch]
        ax.plot(d["mean"], d["cv2"], "o", ms=8.6, color=COLOUR[ch], mec=INK, mew=1.6, zorder=4)
    allx, ally = pd.concat([ctrl["mean"], samp["mean"]]), pd.concat([ctrl["cv2"], samp["cv2"]])
    ax.set_xscale("log")
    ax.set_yscale("log")
    xlo, xhi = float(allx.min()) / 1.8, float(allx.max()) * 1.8
    ylo, yhi = float(ally.min()) / 1.6, float(ally.max()) * 1.8
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(COUNTS)
    _log_ticks(ax, fmt=PLAIN)
    gx = float(np.exp(np.log(samp["mean"]).mean()))
    gy = float(np.exp(np.log(samp["cv2"]).mean()))
    xs = np.array([xlo, xhi])
    ax.plot(xs, gy * gx / xs, color=DIVIDER, lw=1.4, ls=(0, (5, 4)), zorder=1)
    x_lab = min(xhi / 1.15, gx * gy / ylo / 1.15)
    slope = ax.annotate("slope −1 (CV² $\\propto$ 1/mean)", (x_lab, gy * gx / x_lab), xytext=(-2, 4),
                        textcoords="offset points", ha="right", va="bottom", fontsize=7.2, color=MUTED)
    ax.set_xlabel("average fluorescence per cell (counts, log)")
    ax.set_ylabel("CV² (variance ÷ mean², log)")
    name = _gname(groups[0]) if one else _gname(run.highlight or "")
    key = ([f"ringed: {name} clones"] + ([] if one else ["unringed: other groups' clones"])
           if len(ringed) else ["every group's clones"])
    key += ["grey: reference strains"] if len(ctrl) else []
    legend = ax.text(0.99, 0.98, "\n".join(key), transform=ax.transAxes, ha="right", va="top", fontsize=7.4,
                     color=MUTED, linespacing=1.5)
    fig.tight_layout()
    if len(ringed):
        pts = [(r["mean"], r["cv2"], ("" if one else r["group"] + " ") + f"{r['promoter']} {r['channel']} #{r['clone']}")
               for _, r in ringed.iterrows()]
        points = ([(x, y, 3.0) for x, y in zip(ctrl["mean"], ctrl["cv2"])]
                  + [(x, y, 3.2) for x, y in zip(rest["mean"], rest["cv2"])]
                  + [(x, y, 5.6) for x, y in zip(ringed["mean"], ringed["cv2"])])
        _place_labels(ax, pts, points, avoid=[legend, slope])
    names = list(dict.fromkeys(_short(u) for u in ctrl["unit"])) if "unit" in ctrl else []
    _caption(fig, [
        "Each point is one clone: CV² (cell-to-cell variance ÷ mean²) against its average brightness, both on log "
        "axes; green and red by reporter." + (f" Grey: the reference strains ({', '.join(names)})." if names else ""),
        "Dashed: slope −1, the trend expected if expression level alone set the noise (drawn through the middle of "
        "the clones); compare promoters against it, not directly.",
        "Not-expressing clones are left out (no spread)."
        if len(run.samples(run.noise, groups)) and (~run.samples(run.noise, groups)["expressing"]).any() else "",
        _uncertain(run, groups, one), "Green and red brightness use different units."])
    return fig


# ------------------------------------------------------ overview (all groups) --

def fig_overview(run, groups):
    e = run.samples(run.expr, groups)
    chans = run.channels(e)
    if not chans or run.noise.empty or run.loc.empty or not _metrics(run) or not run.has_cells:
        return None
    fig, axes = plt.subplots(4, 1, figsize=(12.0, 12.4))
    _promoter_panel(axes[0], run, groups, chans, ["mean"], size=7.0)
    axes[0].set_ylabel(f"{run.test} ÷ {run.ref}\n(log)")
    _brightness_panel(axes[1], run, groups, chans, headers=False, size=7.0)
    axes[1].set_ylabel("average per cell\n(counts, log)")
    _spread_panel(axes[2], run, groups, chans, headers=False, size=6.2)
    axes[2].set_ylabel("each cell ÷ its\nclone's average")
    _nucleus_panel(axes[3], run, groups, chans, headers=False, size=7.0)
    a, b = _abbr(run)
    _caption(fig, [
        "A summary of the figures below, which give the details. Boxes: the middle half of the cells, line = the "
        "median cell, whiskers 10th–90th percentile; dots: each clone.",
        f"Row 1: every {run.test} cell divided by the {run.ref} average of the same group and colour; number = both "
        "clones pooled, or the range of the clone-by-clone values. Row 2: average brightness per cell, "
        f"{a} = {run.test}, {b} = {run.ref}; number = average over the expressing clones; dashed = not above "
        f"background. Row 3: every cell ÷ its clone's average, one box per clone ({a}1, {a}2, {b}1, {b}2); "
        "number = the spread (CV). Row 4: nuclear fraction of each cell; grey band = the nuclear references.",
        "Green and red brightness use different units; the other rows are unitless.", _heavy_note(run, groups)])
    fig.tight_layout(h_pad=3.2)
    return fig


# --------------------------------------------------------------------- api --

def _draw_all(run, groups, figdir: Path, prefix: str, suffix: str) -> dict[str, Path]:
    figdir.mkdir(parents=True, exist_ok=True)
    one = len(groups) == 1
    made = {}
    with plt.rc_context(_rc()):
        figures = {
            "promoter_strength": lambda: fig_promoter(run, groups),
            "brightness": lambda: fig_brightness(run, groups),
            "spread": lambda: fig_spread(run, groups),
            "reference_strains": lambda: fig_reference_strains(run, groups),
            "nucleus": lambda: fig_nucleus(run, groups),
            "noise_vs_brightness": lambda: fig_noise_vs_brightness(run, groups),
        }
        if not one:
            figures["overview"] = lambda: fig_overview(run, groups)
        for stem, make in figures.items():
            fig = make()
            if fig is not None:
                made[stem] = _save(fig, run, figdir, f"{prefix}{stem}{suffix}")
    return made


def draw_group(tables: dict, settings: dict, group: str, figdir: Path,
               cells: pd.DataFrame | None = None) -> dict[str, Path]:
    """One group's figures as <stem>_<group>.png; returns {stem: path} for those drawn."""
    return _draw_all(_Run(tables, settings, cells, group), [group], Path(figdir), "", f"_{group}")


def draw_all(tables: dict, settings: dict, groups: list[str], figdir: Path, cells: pd.DataFrame | None = None,
             highlight: str | None = None) -> dict[str, Path]:
    """Every group compared as compare_<stem>.png; returns {stem: path} for those drawn."""
    return _draw_all(_Run(tables, settings, cells, None, highlight), list(groups), Path(figdir), "compare_", "")
