"""
simple_plots.py - the three figures on the results pages, laid out as in a journal: one figure per
question the course asks of the constructs, green and red in separate panels (a, b) because their
counts are not comparable, and the explanations in the page's figure legends, not in the image.

    expression   mean fluorescence per cell of every cell of each construct (log axis); filled box
                 = synthetic promoter, open = TEF1, dots = each clone's mean. Above each group:
                 synthetic / TEF1 with its 95% CI (clones pooled), or the range of the
                 clone-by-clone ratios where the clones cannot be pooled.
    nucleus      the share of each cell's fluorescence that is in the nucleus, constructs against
                 the ranges of the nuclear and non-nuclear reference strains (shaded bands).
    noise        CV2 against mean fluorescence per cell for every clone (95% CI) and every
                 reference strain (grey, named), log axes; dashed: CV2 proportional to 1/mean.

    box       25th-75th percentile of the cells; thick line = the median cell
    whiskers  10th-90th percentile
    dagger    one of the two clones does not express; its cells are left out of the box
    n.e.      not expressing

The boxes are drawn from the single cells the analysis used (cells.csv: the cells that passed the
filters, in the analysed field sets), checked first against the tables; every number written on a
figure is read from the analysis tables. Called by make_results_page.py:

    draw_group(tables, settings, "G3", figdir, cells)                one group      -> <name>_G3.png
    draw_all(tables, settings, groups, figdir, cells, highlight)     groups compared -> compare_<name>.png

`tables` maps a table name (expression, noise, promoter_ratio, localisation) to its DataFrame,
`settings` is the run's analysis settings (analysis_log.json) and `highlight` an optional group
marked on the all-groups figures (name in bold, shaded; its clones named in the noise figure). A
figure whose table or cells are missing is skipped. The run's own, detailed figures (plots.py)
are not changed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import to_rgb, to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

import plots  # noqa: E402  (reporter colours, shared with the run's detailed figures)

INK, MUTED, GREY, AXIS, NEUTRAL = "#142024", "#6f7b80", "#a3aeb2", "#5a6d75", "#7d8a8f"
BAND, NUC_BAND, NON_BAND = "#eef2f3", "#dde6e9", "#eef1f2"
COLOUR = plots.REPORTER_COLOUR
CHANS = ("green", "red")
NAME = {"green": "mNeonGreen", "red": "mScarlet-I"}
LOC_WORD = {"nucleus": "nucleus", "cytoplasm": "cytoplasm", "plasma_membrane": "membrane"}
PCTL = (10, 25, 50, 75, 90)
STEP = 2.5                 # x distance between groups; a group's two boxes sit at x and x + 1
DPI = 300
LABEL_PT = 6.3             # numbers and notes written in the plots


def _rc() -> dict:
    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ("Arial", "Helvetica") if f in have] + ["DejaVu Sans"]
    return {"font.family": "sans-serif", "font.sans-serif": fonts, "font.size": 7.5, "text.color": INK,
            "axes.linewidth": 0.8, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.labelsize": 8,
            "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
            "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
            "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
            "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
            "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
            "xtick.minor.width": 0.6, "ytick.minor.width": 0.6, "legend.frameon": False, "legend.fontsize": 7,
            "svg.fonttype": "none", "lines.solid_capstyle": "butt"}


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
        self.dpi = max(int(settings.get("figure_dpi", DPI)), DPI)
        self.highlight = highlight
        self.expr = self._tidy(tables.get("expression"), group, "mean")
        self.noise = self._tidy(tables.get("noise"), group, "mean")
        self.ratio = self._tidy(tables.get("promoter_ratio"), group)
        self.loc = self._tidy(tables.get("localisation"), group)
        self._prom = {}
        for d in (self.expr, self.noise):
            if {"construct", "promoter"} <= set(d.columns):
                self._prom.update(zip(d["construct"].astype(str), d["promoter"].astype(str)))
        if len(self.loc):
            self.loc["promoter"] = self.loc["construct"].map(self.promoter)
        self._clone_cells = {}
        if cells is not None and len(cells):
            c = cells.assign(clone=cells["clone"].map(_clone_text), group=cells["group"].fillna("").astype(str))
            for k, d in c[c["role"] == "sample"].groupby(["group", "construct", "clone"]):
                self._clone_cells[tuple(map(str, k))] = d
        self.has_cells = bool(self._clone_cells)
        self._check()

    def promoter(self, construct) -> str:
        return self._prom.get(str(construct), str(construct).split("_")[0])

    def label(self, prom, short=False) -> str:
        """How a promoter is named in the figures: Synthetic / Syn, TEF1."""
        if prom == self.test:
            return "Syn" if short else "Synthetic"
        return "TEF1" if prom == "TEF" else str(prom)

    @staticmethod
    def _tidy(df, group, metric=None) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        d = df.copy()
        if metric is not None and "metric" in d:
            d = d[d["metric"] == metric].copy()
        if "group" not in d:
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

    def values(self, g, construct, clone, ch, what) -> np.ndarray:
        """One clone's single-cell values of <ch>_<what> (mean, nuc_fraction)."""
        d = self._clone_cells.get((str(g), str(construct), str(clone)))
        col = f"{ch}_{what}"
        if d is None or col not in d:
            return np.array([])
        return d[col].dropna().to_numpy(float)

    def clones(self, g, ch, prom) -> list[dict]:
        """The clones of one promoter in one group and colour: construct, clone, value (mean per
        cell, from the expression table), expressing. A run without an expression table takes the
        constructs from the promoter-ratio table and the clones from the cells."""
        if len(self.expr):
            d = self.expr[(self.expr["role"] == "sample") & (self.expr["group"] == g)
                          & (self.expr["channel"] == ch) & (self.expr["promoter"] == prom)].sort_values("clone")
            return [dict(construct=r["construct"], clone=r["clone"], value=r["mean"], expressing=bool(r["expressing"]))
                    for _, r in d.iterrows()]
        if self.ratio.empty:
            return []
        r = self.ratio[(self.ratio["group"] == g) & (self.ratio["channel"] == ch)]
        col = "test_construct" if prom == self.test else "reference_construct"
        out = []
        for k in sorted(set(r[col].dropna().astype(str))):
            for (gg, kk, cl), _ in sorted(self._clone_cells.items()):
                x = self.values(gg, kk, cl, ch, "mean")
                if gg == g and kk == k and len(x):
                    out.append(dict(construct=k, clone=cl, value=float(x.mean()), expressing=True))
        return out

    def construct(self, g, ch, prom, what) -> tuple[np.ndarray, list[dict], int]:
        """The cells of a construct's expressing clones, those clones, and how many clones it has."""
        cl = self.clones(g, ch, prom)
        on = [c for c in cl if c["expressing"]]
        parts = [self.values(g, c["construct"], c["clone"], ch, what) for c in on]
        return (np.concatenate(parts) if parts else np.array([])), on, len(cl)

    def ratio_text(self, g, ch) -> str:
        """Synthetic / TEF1 as written above a group: the pooled ratio and its 95% CI, or the range
        of the clone-by-clone ratios where the clones cannot be pooled; '' where there is none."""
        if self.ratio.empty:
            return ""
        r = self.ratio[(self.ratio["group"] == g) & (self.ratio["channel"] == ch) & (self.ratio["metric"] == "mean")]
        pooled = r[r["level"] == "pooled"]
        if pooled.empty:
            return ""
        p = pooled.iloc[0]
        if str(p["status"]).startswith("pooled") and np.isfinite(p["ratio"]):
            if not (np.isfinite(p["ci_low"]) and np.isfinite(p["ci_high"])):
                return f"{_sig(p['ratio'])}×"
            d = 2                                 # a digit more while the CI's ends would read the same
            while d < 4 and _sig(p["ci_low"], d) == _sig(p["ci_high"], d):
                d += 1
            return f"{_sig(p['ratio'], d)}×\n({_sig(p['ci_low'], d)}–{_sig(p['ci_high'], d)})"
        pairs = r[(r["level"] == "clone_pair") & r["ratio"].notna()]["ratio"]
        if pairs.empty:
            return ""
        a, b = pairs.min(), pairs.max()
        return (f"{_sig(a)}×" if _sig(a) == _sig(b) else f"{_sig(a)}–{_sig(b)}×") + "\n(not pooled)"


# ---------------------------------------------------------------- helpers --

def _gname(g):
    return f"Group {g[1:]}" if g[1:].isdigit() else g


def _short(name):
    return str(name).split("-")[0]


def _sig(v, d=2) -> str:
    """d significant figures, trailing zeros kept: 0.20, 0.048, 0.14."""
    return f"{v:#.{d}g}".rstrip(".")


def _dark(c, f=0.62):
    return tuple(v * f for v in to_rgb(c))


def _counts(v, _=None):
    return "" if v <= 0 else (f"{v:,.0f}" if v >= 1 else f"{v:g}")


def _log_axis(ax, which="y"):
    axis = ax.yaxis if which == "y" else ax.xaxis
    (ax.set_yscale if which == "y" else ax.set_xscale)("log")
    axis.set_major_locator(LogLocator(base=10))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    axis.set_major_formatter(FuncFormatter(_counts))
    axis.set_minor_formatter(NullFormatter())


def _figure(n, panel_w, h, left, gap, right, bottom, top):
    """A figure of n panels side by side; all sizes in inches, so the panels keep their size
    whatever their number."""
    w = left + n * panel_w + (n - 1) * gap + right
    fig = plt.figure(figsize=(w, h))
    axes = [fig.add_axes(((left + i * (panel_w + gap)) / w, bottom / h, panel_w / w, (h - bottom - top) / h))
            for i in range(n)]
    return fig, axes, (h - bottom - top) * 72


def _head(ax, ch, letter, dx):
    ax.set_title(NAME.get(ch, ch), color=COLOUR.get(ch, INK), fontsize=8, fontweight="bold", pad=6)
    ax.text(dx, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def _box(ax, x, v, colour, filled, floor=None, w=0.62):
    q = np.percentile(v, PCTL)
    if floor is not None:
        q = np.maximum(q, floor)
    for a, b in ((q[0], q[1]), (q[3], q[4])):
        ax.plot([x, x], [a, b], color=colour, lw=0.9, zorder=2)
    for y in (q[0], q[4]):
        ax.plot([x - w * 0.18, x + w * 0.18], [y, y], color=colour, lw=0.9, zorder=2)
    ax.add_patch(Rectangle((x - w / 2, q[1]), w, q[3] - q[1], facecolor=to_rgba(colour, 0.5) if filled else "white",
                           edgecolor=colour, lw=0.9, zorder=3))
    ax.plot([x - w / 2, x + w / 2], [q[2], q[2]], color=_dark(colour), lw=1.7, zorder=4)
    return q


def _dots(ax, x, ys):
    off = [0.0] if len(ys) == 1 else list(np.linspace(-0.12, 0.12, len(ys)))
    ax.plot([x + o for o in off], ys, "o", ms=3.4, mfc="white", mec=INK, mew=0.7, zorder=6)


def _dagger(ax, x, y):
    ax.annotate("†", (x, y), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                fontsize=7, color=MUTED, zorder=6)


def _note(ax, x, text):
    ax.annotate(text, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=LABEL_PT, color=MUTED)


def _side_labels(ax, ys, texts, gap_pt=16):
    """Names just right of the axes at heights ys (data), pushed apart where they would overlap."""
    lo, hi = ax.get_ylim()
    h_pt = ax.get_position().height * ax.figure.get_figheight() * 72
    want = sorted(((y - lo) / (hi - lo), t) for y, t in zip(ys, texts))
    placed = []
    for fy, t in want:
        placed.append((max(fy, placed[-1][0] + gap_pt / h_pt) if placed else fy, t))
    shift = (np.mean([p for p, _ in placed]) - np.mean([w for w, _ in want])) if len(placed) > 1 else 0
    for fy, t in placed:
        ax.text(1.02, fy - shift, t, transform=ax.transAxes, ha="left", va="center", fontsize=LABEL_PT,
                color=MUTED, linespacing=1.0, clip_on=False)


def _x(groups):
    """x of each group's synthetic and TEF1 box."""
    return {g: (i * STEP, i * STEP + 1.0) for i, g in enumerate(groups)}


def _x_axis(ax, run, groups, pos, highlight):
    ax.set_xlim(-0.75, pos[groups[-1]][1] + 0.75)
    if len(groups) == 1:
        ax.set_xticks([0, 1], [run.label(run.test), run.label(run.ref)])
        return
    ax.set_xticks([(a + b) / 2 for a, b in pos.values()], groups)
    for t, g in zip(ax.get_xticklabels(), groups):
        if g == highlight:
            t.set_fontweight("bold")
            a, b = pos[g]
            ax.axvspan(a - 0.62, b + 0.62, color=BAND, zorder=0, lw=0)
    ax.tick_params(axis="x", length=0, pad=4)


def _promoter_keys(one, extra):
    keys = [] if one else [Patch(facecolor=to_rgba(NEUTRAL, 0.5), edgecolor=NEUTRAL, label="synthetic promoter"),
                           Patch(facecolor="white", edgecolor=NEUTRAL, label="TEF1")]
    return keys + extra


def _legend(fig, handles, ncol=None):
    fig.legend(handles=handles, loc="lower center", ncol=ncol or len(handles), bbox_to_anchor=(0.5, 0.0),
               handlelength=1.6, columnspacing=1.3)


def _save(fig, run, figdir: Path, name: str) -> Path:
    p = figdir / f"{name}.png"
    fig.savefig(p, dpi=run.dpi, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return p


# ------------------------------------------------------ label placement --

LABEL_SPOTS = [(9, 0, "left", "center"), (-9, 0, "right", "center"), (6, 8, "left", "bottom"),
               (6, -8, "left", "top"), (-6, 8, "right", "bottom"), (-6, -8, "right", "top"),
               (0, 10, "center", "bottom"), (0, -10, "center", "top"), (24, 12, "left", "bottom"),
               (24, -12, "left", "top"), (-24, 12, "right", "bottom"), (-24, -12, "right", "top"),
               (34, 0, "left", "center"), (-34, 0, "right", "center")]   # offset (points), alignment


def _overlap(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def _cross(p1, p2, p3, p4) -> bool:
    return _ccw(p1, p3, p4) != _ccw(p2, p3, p4) and _ccw(p1, p2, p3) != _ccw(p1, p2, p4)


def _hits(p1, p2, r) -> bool:
    """Whether the segment p1-p2 enters the rectangle r."""
    x0, y0, x1, y1 = r
    if x0 <= p2[0] <= x1 and y0 <= p2[1] <= y1:
        return True
    edges = (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)))
    return any(_cross(p1, p2, a, b) for a, b in edges)


def _place_labels(ax, pts, points, lines=()):
    """Name each point of pts [(x, y, text, colour, size)] next to it, at the first spot around it
    (right, left, above, below, then further out) that covers no point of `points` [(x, y, radius in
    points)], no line of `lines` [(xs, ys)] and no label already placed, else at the spot that covers
    least. A short leader line wherever a label is not level with its point; leader lines cross
    neither each other nor a label. Labels are placed in the order of their colours as given, top
    point first within a colour, so the first get the best spots."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    tr, k = ax.transData, fig.dpi / 72
    frame = ax.get_window_extent(r)
    obst = []
    for x, y, rad in points:
        xd, yd = tr.transform((x, y))
        obst.append((xd - rad * k, yd - rad * k, xd + rad * k, yd + rad * k))
    for lx, ly in lines:
        for xd, yd in tr.transform(np.column_stack([lx, ly])):
            obst.append((xd - 1.2 * k, yd - 1.2 * k, xd + 1.2 * k, yd + 1.2 * k))
    placed, leaders = [], []
    order = {c: i for i, c in enumerate(dict.fromkeys(p[3] for p in pts))}
    for x, y, text, colour, size in sorted(pts, key=lambda p: (order[p[3]], -p[1])):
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
            inside = frame.x0 <= rect[0] and rect[2] <= frame.x1 and frame.y0 <= rect[1] and rect[3] <= frame.y1
            seg = ((xd, yd), (xd + dx * k, yd + dy * k)) if dy else None
            cost = (0 if inside else 1e9) + sum(_overlap(rect, o) for o in obst) + sum(_overlap(rect, p) for p in placed)
            if seg:
                cost += 1e6 * (sum(_cross(*seg, *s) for s in leaders) + sum(_hits(*seg, p) for p in placed))
            cost += 1e6 * sum(_hits(*s, rect) for s in leaders)
            if best is None or cost < best[0]:
                best = (cost, dx, dy, ha, va, rect, seg)
            if cost == 0:
                break
        _, dx, dy, ha, va, rect, seg = best
        if seg:
            leaders.append(seg)
        placed.append(rect)
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size,
                    color=colour, zorder=7,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5, shrinkA=0, shrinkB=4.5) if dy else None)


# ---------------------------------------------------------------- figures --

def fig_expression(run, groups):
    """Mean fluorescence per cell of every construct, one panel per colour; synthetic / TEF1 above
    each group."""
    if not run.has_cells:
        return None
    one = len(groups) == 1
    pos = _x(groups)
    data = {(ch, g, k): run.construct(g, ch, prom, "mean")
            for ch in CHANS for g in groups for k, prom in enumerate((run.test, run.ref))}
    chans = [ch for ch in CHANS if any(len(data[(ch, g, k)][0]) for g in groups for k in (0, 1))]
    if not chans:
        return None
    fig, axes, ax_pt = (_figure(len(chans), 1.23, 2.7, 0.68, 0.74, 0.12, 0.54, 0.38) if one
                        else _figure(len(chans), 2.82, 2.8, 0.61, 0.85, 0.11, 0.48, 0.39))
    for ax, ch, letter in zip(axes, chans, "ab"):
        shown = {key[1:]: v for key, v in data.items() if key[0] == ch and len(v[0])}
        lo = max(min([q for v, _, _ in shown.values() if (q := np.percentile(v, 10)) > 0], default=10) / 1.8, 1)
        p90 = {key: max(np.percentile(v, 90), lo) for key, (v, _, _) in shown.items()}
        dagger = {key: len(on) < n for key, (_, on, n) in shown.items()}
        ratio = {g: run.ratio_text(g, ch) for g in groups}
        # Head room, in points above a box's 90th percentile: the dagger, then the bracket and its
        # two lines of text. Solve for the axis span (log units per point) that fits them all.
        gap = {key: 11.0 if dagger[key] else 3.0 for key in p90}
        need = {key: (gap[key] + 4 + 1.5 + 2.4 * LABEL_PT if ratio[key[0]] else 10.0 if dagger[key] else 0.0)
                for key in p90}
        per_pt = max((np.log10(p90[key]) - np.log10(lo)) / (ax_pt - need[key] - 4) for key in p90)
        hi = lo * 10 ** (per_pt * ax_pt)
        _log_axis(ax)
        ax.set_ylim(lo, hi)
        for g in groups:
            for k in (0, 1):
                v, on, n = data[(ch, g, k)]
                x = pos[g][k]
                if not len(v):
                    if n:
                        _note(ax, x, "n.e.")
                    continue
                q = _box(ax, x, v, COLOUR[ch], filled=k == 0, floor=lo)
                _dots(ax, x, [c["value"] for c in on])
                if len(on) < n:
                    _dagger(ax, x, q[4])
            keys = [(g, k) for k in (0, 1) if (g, k) in p90]
            if ratio[g] and len(keys) == 2:
                top = max(np.log10(p90[key]) + gap[key] * per_pt for key in keys) + 4 * per_pt
                a, b = pos[g]
                ax.plot([a, a, b, b], [10 ** (top - 4 * per_pt), 10 ** top, 10 ** top, 10 ** (top - 4 * per_pt)],
                        color=INK, lw=0.7, zorder=5)
                ax.annotate(ratio[g], ((a + b) / 2, 10 ** top), xytext=(0, 1.5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=LABEL_PT, linespacing=1.15, zorder=6)
        _x_axis(ax, run, groups, pos, run.highlight)
        ax.set_ylabel("Mean fluorescence per cell (a.u.)")
        _head(ax, ch, letter, -0.36 if one else -0.2)
    _legend(fig, _promoter_keys(one, [Line2D([], [], marker="o", ls="", ms=3.4, mfc="white", mec=INK, mew=0.7,
                                             label="clone mean")]))
    return fig


def fig_nucleus(run, groups):
    """Nuclear fraction of every construct against the ranges of the reference strains."""
    if not run.has_cells or run.loc.empty:
        return None
    one = len(groups) == 1
    pos = _x(groups)
    samples = run.loc[run.loc["role"] == "sample"]
    refs = run.loc[(run.loc["role"] != "sample") & run.loc["nuc_fraction_median"].notna()]
    data = {}
    for ch in CHANS:
        for g in groups:
            for k, prom in enumerate((run.test, run.ref)):
                d = samples[(samples["group"] == g) & (samples["channel"] == ch) & (samples["promoter"] == prom)]
                on = d[d["expressing"] & d["nuc_fraction_median"].notna()]
                parts = [run.values(g, r["construct"], r["clone"], ch, "nuc_fraction") for _, r in on.iterrows()]
                v = np.concatenate(parts) if parts else np.array([])
                data[(ch, g, k)] = (v, list(on["nuc_fraction_median"]) if len(v) else [], len(d))
    chans = [ch for ch in CHANS if any(len(data[(ch, g, k)][0]) for g in groups for k in (0, 1))]
    if not chans:
        return None
    span = [np.percentile(v, q) for v, _, _ in data.values() if len(v) for q in (10, 90)]
    span += list(refs.loc[refs["channel"].isin(chans), "nuc_fraction_median"])
    lo = max(0.0, np.floor((min(span) - 0.03) * 10) / 10)
    hi = min(1.0, np.ceil((max(span) + 0.06) * 10) / 10)
    fig, axes, _ = (_figure(len(chans), 1.07, 3.0, 0.66, 0.9, 0.7, 0.75, 0.39) if one
                    else _figure(len(chans), 2.56, 2.8, 0.61, 0.82, 0.65, 0.48, 0.36))
    for ax, ch, letter in zip(axes, chans, "ab"):
        ax.set_ylim(lo, hi)
        rc = refs[refs["channel"] == ch]
        nuclear = rc["expected_localisation"] == "nucleus"
        names = {}
        for text, s, shade in (("nuclear\nrefs.", rc[nuclear]["nuc_fraction_median"], NUC_BAND),
                               ("non-nuclear\nrefs.", rc[~nuclear]["nuc_fraction_median"], NON_BAND)):
            if len(s):
                ax.axhspan(s.min() - 0.003, s.max() + 0.003, color=shade, zorder=0.5, lw=0)
                names[text] = (s.min() + s.max()) / 2
        for g in groups:
            for k in (0, 1):
                v, medians, n = data[(ch, g, k)]
                x = pos[g][k]
                if not len(v):
                    if n:
                        _note(ax, x, "n.e.")
                    continue
                q = _box(ax, x, v, COLOUR[ch], filled=k == 0)
                _dots(ax, x, medians)
                if len(medians) < n:
                    _dagger(ax, x, q[4])
        _side_labels(ax, list(names.values()), list(names.keys()))
        _x_axis(ax, run, groups, pos, None)      # no group band: it would cross the reference bands
        if letter == "a":
            ax.set_ylabel("Nuclear fraction of cell fluorescence")
        _head(ax, ch, letter, -0.36 if one else -0.2)
    keys = [Line2D([], [], marker="o", ls="", ms=3.4, mfc="white", mec=INK, mew=0.7, label="clone median")]
    shown = refs[refs["channel"].isin(chans)]
    nuc_names = sorted({_short(s) for s in shown[shown["expected_localisation"] == "nucleus"]["strain"]})
    non_words = sorted({LOC_WORD.get(x, str(x)) for x in shown[shown["expected_localisation"] != "nucleus"]
                        ["expected_localisation"]})
    if nuc_names:
        keys.append(Patch(facecolor=NUC_BAND, label=f"nuclear refs. ({', '.join(nuc_names)})"))
    if non_words:
        keys.append(Patch(facecolor=NON_BAND, label=f"non-nuclear refs. ({', '.join(non_words)})"))
    keys = _promoter_keys(one, keys)
    _legend(fig, keys, ncol=2 if one else len(keys))
    return fig


def fig_noise(run, groups):
    """CV2 against mean fluorescence per cell, every clone and reference strain, one panel per
    colour; the highlighted group's clones named (on a one-group page, that group's)."""
    if run.noise.empty:
        return None
    one = len(groups) == 1
    hl = groups[0] if one else run.highlight
    n = run.noise[run.noise["cv2"].notna() & (run.noise["cv2"] > 0) & (run.noise["mean"] > 0)]
    samp_all = n[(n["role"] == "sample") & n["group"].isin(groups) & n["expressing"]]
    refs_all = n[n["role"] != "sample"]
    chans = [ch for ch in CHANS if (samp_all["channel"] == ch).any()]
    if not chans:
        return None
    fig, axes, _ = _figure(len(chans), 2.94, 3.1, 0.58, 0.65, 0.11, 0.73, 0.37)
    for ax, ch, letter in zip(axes, chans, "ab"):
        samp = samp_all[samp_all["channel"] == ch]
        refs = refs_all[refs_all["channel"] == ch]
        _log_axis(ax, "x")
        _log_axis(ax, "y")
        xs = np.concatenate([samp["mean"], refs["mean"]])
        lows = np.concatenate([samp["cv2_ci_low"].where(samp["cv2_ci_low"] > 0, samp["cv2"]), refs["cv2"]])
        highs = np.concatenate([samp["cv2_ci_high"].fillna(samp["cv2"]), refs["cv2"]])
        ax.set_xlim(xs.min() / 1.7, xs.max() * 2.8)            # room right of the brightest points' names
        ax.set_ylim(np.nanmin(lows) / 1.3, np.nanmax(highs) * 1.3)
        gx, gy = np.exp(np.log(samp["mean"]).mean()), np.exp(np.log(samp["cv2"]).mean())
        line_x = np.geomspace(*ax.get_xlim(), 50)
        ax.plot(line_x, gy * gx / line_x, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.plot(refs["mean"], refs["cv2"], "o", ms=3.0, color=GREY, mew=0, zorder=2)
        pts, obstacles = [], [(x, y, 2.5) for x, y in zip(refs["mean"], refs["cv2"])]
        for _, r in samp.iterrows():
            mark = hl is not None and r["group"] == hl
            faint = hl is not None and not mark
            syn = r["promoter"] == run.test
            if np.isfinite(r.get("cv2_ci_low", np.nan)) and np.isfinite(r.get("cv2_ci_high", np.nan)):
                ax.errorbar(r["mean"], r["cv2"], yerr=[[max(r["cv2"] - r["cv2_ci_low"], 0)],
                                                       [max(r["cv2_ci_high"] - r["cv2"], 0)]],
                            fmt="none", ecolor=COLOUR[ch], elinewidth=0.7, alpha=0.3 if faint else 0.85, zorder=3)
            ax.plot(r["mean"], r["cv2"], "o", ms=5.4 if mark else 3.8, mfc=COLOUR[ch] if syn else "white",
                    mec=INK if mark else COLOUR[ch], mew=0.9, alpha=0.6 if faint else 1, zorder=5 if mark else 4)
            obstacles.append((r["mean"], r["cv2"], 4.5 if mark else 3.0))
            if mark:
                pts.append((r["mean"], r["cv2"], f"{run.label(r['promoter'], short=True)} #{r['clone']}", INK, 6.4))
        pts += [(r["mean"], r["cv2"], _short(r["strain"]), MUTED, 5.9) for _, r in refs.iterrows()]
        ax.set_xlabel("Mean fluorescence per cell (a.u.)")
        if letter == "a":
            ax.set_ylabel("CV² (variance / mean²)")
        _head(ax, ch, letter, -0.13)
        _place_labels(ax, pts, obstacles, lines=[(line_x, gy * gx / line_x)])
    keys = []
    if hl is not None and not one:
        keys += [Line2D([], [], marker="o", ls="", ms=5.4, mfc=NEUTRAL, mec=INK, mew=0.9, label=f"{_gname(hl)} clone"),
                 Line2D([], [], marker="o", ls="", ms=3.8, mfc=NEUTRAL, mec=NEUTRAL, alpha=0.6,
                        label="other groups' clones")]
    keys += [Line2D([], [], marker="o", ls="", ms=4.5, mfc=NEUTRAL, mec=NEUTRAL, label="filled: synthetic"),
             Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=NEUTRAL, label="open: TEF1")]
    if len(refs_all[refs_all["channel"].isin(chans)]):
        keys.append(Line2D([], [], marker="o", ls="", ms=3.0, color=GREY, mew=0, label="reference strains"))
    keys += [Line2D([], [], color=GREY, lw=0.8, ls=(0, (4, 3)), label="CV² $\\propto$ 1/mean"),
             Line2D([], [], color=NEUTRAL, lw=0.7, label="95% CI")]
    _legend(fig, keys)
    return fig


# --------------------------------------------------------------------- api --

FIGURES = {"expression": fig_expression, "nucleus": fig_nucleus, "noise": fig_noise}   # in page order


def _draw_all(run, groups, figdir: Path, prefix: str, suffix: str) -> dict[str, Path]:
    figdir.mkdir(parents=True, exist_ok=True)
    made = {}
    with plt.rc_context(_rc()):
        for stem, draw in FIGURES.items():
            fig = draw(run, groups)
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
