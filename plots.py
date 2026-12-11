"""
plots.py — figures for analyse.py. Draws ONLY from the tables analyse.py wrote
(<out>/*.csv) and, for single-cell histograms, the same selected cells
(analyse.usable), so every figure matches the reported numbers.

Called by analyse.py (default). Standalone:
    .\\yeast plots.py yeast_nd2_pipeline\\results\\full\\analysis

Figures (PNG + SVG) in <out>/figures/:
  hist_expression      single-cell mean fluorescence, per clone, log axis, density
  hist_normalised      single-cell value / clone mean (width = noise), per clone
  noise_cv2            CV2 per clone, raw and BFP-normalised, CI and n
  cv2_vs_mean          noise vs expression level (weaker promoters are noisier
                       partly because of lower expression alone)
  promoter_bars        synthetic vs TEF per channel, and the unitless ratio in
                       green and red side by side (the only valid green-vs-red view)
  ladder               total fluorescence per cell vs the PGK1/ENO2/CDC19 ladder
  localisation         nuclear fraction vs nuclear / non-nuclear references
Colour: promoter (test / reference); clone: line style or marker; controls: grey.
Green and red always get separate axes: their absolute units are not comparable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402

import analyse  # noqa: E402
import samples  # noqa: E402

CH_TITLE = {"green": "green channel (mNeonGreen)", "red": "red channel (mScarlet-I)"}
LINESTYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D"]
REPORTER_COLOUR = {"green": "#2c965d", "red": "#c25c5f"}   # green / red constructs, as on the course website


def _style() -> None:
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919",
        "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 7.5, "svg.fonttype": "none",
        "lines.linewidth": 1.6})


def _color(promoter: str, a: dict) -> str:
    c = a["colors"]
    return (c["test"] if promoter == a["promoter_test"]
            else c["reference"] if promoter == a["promoter_reference"] else c["accent"])


def _reporter_color(ch: str, clone="1") -> str:
    """A clone's colour by its reporter, as on the results pages: green or red, clone 2 darker."""
    base = REPORTER_COLOUR.get(ch, "#666666")
    return to_hex([c * 0.6 for c in to_rgb(base)]) if str(clone).removesuffix(".0") == "2" else base


def _save(fig, figdir: Path, name: str, dpi: int, made: list[Path]) -> None:
    for ext in ("png", "svg"):
        p = figdir / f"{name}.{ext}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        made.append(p)
    plt.close(fig)


def _caption(fig, text: str) -> None:
    fig.text(0.01, -0.02, text, ha="left", va="top", fontsize=7, color="#666666", wrap=True)


def _sample_clones(cells: pd.DataFrame, ch: str, group: str | None, a: dict):
    s = cells[(cells["role"] == "sample") & (cells["reporter_channel"] == ch)]
    if group:
        s = s[s["group"] == group]
    order = {a["promoter_test"]: 0, a["promoter_reference"]: 1}
    keys = sorted(s.groupby(["promoter", "construct", "clone"]).groups,
                  key=lambda k: (order.get(k[0], 2), k[1], k[2]))
    for k, (promoter, construct, clone) in enumerate(keys):
        d = s[(s["construct"] == construct) & (s["clone"] == clone)]
        yield promoter, construct, clone, d


# --------------------------------------------------------------------------- #
def fig_histograms(cells, a, group, figdir, made, tag):
    chans = [ch for ch in analyse.REPORTERS
             if not cells[(cells["role"] == "sample") & (cells["reporter_channel"] == ch)].empty]
    if not chans:
        return
    for kind in ("expression", "normalised"):
        fig, axes = plt.subplots(1, len(chans), figsize=(4.2 * len(chans), 3.2), squeeze=False)
        for ax, ch in zip(axes[0], chans):
            col = f"{ch}_mean"
            clones = list(_sample_clones(cells, ch, group, a))
            pooled = np.concatenate([d[col].dropna().to_numpy(float) for *_, d in clones])
            if kind == "expression":
                pos = pooled[pooled > 0]
                lo, hi = np.quantile(pos, a["hist_log_range_quantiles"])
                bins = np.logspace(np.log10(lo), np.log10(hi), a["hist_bins"] + 1)
            else:
                rel = np.concatenate([d[col].dropna().to_numpy(float) / d[col].mean()
                                      for *_, d in clones])
                bins = np.linspace(min(0.0, np.quantile(rel, 0.002)),
                                   np.quantile(rel, 0.998), a["hist_bins"] + 1)
            for promoter, construct, clone, d in clones:
                x = d[col].dropna().to_numpy(float)
                ls = LINESTYLES[(int(clone) - 1) % len(LINESTYLES)] if clone.isdigit() else "-"
                if kind == "expression":
                    v = x[x > 0]
                    extra = f", {int((x <= 0).sum())} ≤0 not shown" if (x <= 0).any() else ""
                    label = f"{construct} #{clone} (n={len(x)}{extra})"
                else:
                    v = x / x.mean()
                    label = f"{construct} #{clone} (n={len(x)}, CV={analyse.cv(x):.2f})"
                if kind == "expression":       # density per log10 unit (even bins on the log axis)
                    h, e = np.histogram(np.log10(v), bins=np.log10(bins), density=True)
                    ax.stairs(h, 10 ** e, color=_color(promoter, a), linestyle=ls,
                              linewidth=1.6, label=label)
                else:
                    ax.hist(v, bins=bins, density=True, histtype="step", color=_color(promoter, a),
                            linestyle=ls, linewidth=1.6, label=label)
            if kind == "expression":
                ax.set_xscale("log")
                ax.set_xlabel("mean fluorescence per cell (counts, background-corrected)")
                ax.set_title(f"Single-cell expression, {CH_TITLE[ch]}")
            else:
                ax.axvline(1, color="#999999", linewidth=0.8)
                ax.set_xlabel("cell value ÷ clone mean")
                ax.set_title(f"Cell-to-cell variation, {CH_TITLE[ch]}")
            ax.set_ylabel("density per log10 unit" if kind == "expression" else "density")
            ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=1)
        cap = ("Cells passing all filters, all fields. Each clone drawn separately "
               "(solid = clone 1, dashed = clone 2); density, so clones with different n are comparable. ")
        cap += ("Log axis: cells at or below 0 after background correction cannot be shown and are counted in the legend."
                if kind == "expression" else
                "Values divided by their own clone mean: the width of each curve is its noise (CV in legend).")
        _caption(fig, cap)
        fig.tight_layout()
        _save(fig, figdir, f"hist_{kind}{tag}", a["figure_dpi"], made)


def fig_noise(noise, a, figdir, made, tag):
    s = noise[noise["role"] == "sample"]
    if s.empty:
        return
    chans = [ch for ch in analyse.REPORTERS if (s["channel"] == ch).any()]
    fig, axes = plt.subplots(1, len(chans), figsize=(4.2 * len(chans), 3.4), squeeze=False)
    for ax, ch in zip(axes[0], chans):
        d = s[s["channel"] == ch]
        ok = d[~d["low_n"].astype(bool)]
        top = 1.15 * float(np.nanmax(ok["cv2_ci_high"])) if not ok.empty else None
        rank = {a["promoter_test"]: 0, a["promoter_reference"]: 1}
        keys = d[["promoter", "construct", "clone", "unit"]].drop_duplicates()
        unit_order = [u for *_, u in sorted(
            keys.itertuples(index=False), key=lambda k: (rank.get(k[0], 2), k[1], k[2]))]
        for i, unit in enumerate(unit_order):
            for metric, off, filled in (("mean", -0.12, True), ("bfp_ratio", 0.12, False)):
                r = d[(d["unit"] == unit) & (d["metric"] == metric)]
                if r.empty:
                    continue
                r = r.iloc[0]
                col = _color(r["promoter"], a)
                if top is not None and r["cv2"] > top:      # off scale: mark at the top edge
                    ax.plot(i + off, top * 0.97, marker="^", ms=6, color=col,
                            mfc=col if filled else "white", mew=1.4, clip_on=False)
                    ax.annotate(f"{r['cv2']:.2f}", (i + off, top * 0.97), xytext=(0, -11),
                                textcoords="offset points", ha="center", fontsize=6.5)
                    continue
                hi = min(r["cv2_ci_high"], top) if top is not None else r["cv2_ci_high"]
                yerr = [[r["cv2"] - r["cv2_ci_low"]], [hi - r["cv2"]]]
                ax.errorbar(i + off, r["cv2"], yerr=yerr, fmt="o", ms=6, color=col,
                            mfc=col if filled else "white", mew=1.4, elinewidth=1.2, capsize=0)
        nlab = {u: d[(d["unit"] == u) & (d["metric"] == "mean")] for u in unit_order}
        ticks = [f"{u}\nn={int(nlab[u]['n'].iloc[0])}" + (" (low n)" if bool(nlab[u]['low_n'].iloc[0]) else "")
                 for u in unit_order]
        ax.set_xticks(range(len(unit_order)), ticks, rotation=30, ha="right")
        if top is not None:
            ax.set_ylim(0, top)
        ax.set_title(f"Expression noise, {CH_TITLE[ch]}")
        ax.set_ylabel("CV² (variance / mean²)")
    h = [plt.Line2D([], [], marker="o", ls="", color="#444444", label="raw (background-corrected)"),
         plt.Line2D([], [], marker="o", ls="", color="#444444", mfc="white", label="BFP-normalised")]
    axes[0][-1].legend(handles=h, loc="upper right")
    _caption(fig, "Per clone; 95% bootstrap CI. BFP-normalised: TagBFP-positive cells only. "
                  "Triangles: off-scale values (written below). Lower expression alone raises CV² - see cv2_vs_mean.")
    fig.tight_layout()
    _save(fig, figdir, f"noise_cv2{tag}", a["figure_dpi"], made)


def fig_cv2_vs_mean(noise, a, figdir, made, tag):
    d = noise[noise["metric"] == "mean"]
    chans = [ch for ch in analyse.REPORTERS if ((d["channel"] == ch) & (d["role"] == "sample")).any()]
    if not chans:
        return
    fig, axes = plt.subplots(1, len(chans), figsize=(4.2 * len(chans), 3.4), squeeze=False)
    for ax, ch in zip(axes[0], chans):
        dc = d[(d["channel"] == ch) & (d["mean"] > 0)].sort_values("mean")
        k_ctrl = 0
        for _, r in dc.iterrows():
            is_s = r["role"] == "sample"
            col = _reporter_color(ch, r["clone"]) if is_s else a["colors"]["control"]
            mk = ("o" if r["promoter"] == a["promoter_test"] else "s") if is_s else "o"
            ax.errorbar(r["mean"], r["cv2"],
                        yerr=[[max(r["cv2"] - r["cv2_ci_low"], 0)], [max(r["cv2_ci_high"] - r["cv2"], 0)]],
                        fmt=mk, ms=6 if is_s else 4.5, color=col, elinewidth=1, capsize=0,
                        zorder=3 if is_s else 2,
                        label=f"{r['unit']} (n={r['n']})" if is_s else None)
            if not is_s:
                dy = (6, -10)[k_ctrl % 2]
                k_ctrl += 1
                ax.annotate(r["strain"].split("-")[0], (r["mean"], r["cv2"]), xytext=(4, dy),
                            textcoords="offset points", fontsize=6.5, color="#666666")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("mean fluorescence per cell (counts)")
        ax.set_ylabel("CV²")
        ax.set_title(f"Noise vs expression, {CH_TITLE[ch]}")
    _caption(fig, f"Each point a clone (green or red by reporter, darker = clone 2; circle = {a['promoter_test']}, "
                  f"square = {a['promoter_reference']}; see legend) or control strain (grey, labelled); 95% bootstrap "
                  "CI on CV². Noise falls as expression rises, so compare promoters at similar expression.")
    fig.tight_layout()
    _save(fig, figdir, f"cv2_vs_mean{tag}", a["figure_dpi"], made)


def fig_promoter(expr, ratio, a, figdir, made, tag):
    s = expr[(expr["role"] == "sample") & (expr["metric"] == "mean")]
    if s.empty or ratio.empty:
        return
    chans = [ch for ch in analyse.REPORTERS if (s["channel"] == ch).any()]
    fig, axes = plt.subplots(1, len(chans) + 1, figsize=(3.0 * (len(chans) + 1) + 0.6, 3.3),
                             gridspec_kw={"width_ratios": [1] * len(chans) + [1.3]})
    for ax, ch in zip(axes[:-1], chans):
        d = s[s["channel"] == ch]
        constructs = sorted(d["construct"].unique(),
                            key=lambda c: 0 if d.loc[d["construct"] == c, "promoter"].iloc[0] == a["promoter_test"] else 1)
        for i, c in enumerate(constructs):
            dc = d[d["construct"] == c]
            col = _color(dc["promoter"].iloc[0], a)
            ax.bar(i, dc["mean"].mean(), width=0.6, color=col, alpha=0.35, edgecolor=col, linewidth=1)
            for j, (_, r) in enumerate(dc.sort_values("clone").iterrows()):
                xo = i + (j - (len(dc) - 1) / 2) * 0.18
                ax.errorbar(xo, r["mean"], yerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]],
                            fmt=MARKERS[j % 4], ms=5, color=col, elinewidth=1.1, capsize=0)
        ticks = []
        for c in constructs:
            dc = d[d["construct"] == c].sort_values("clone")
            ticks.append(c + "\n" + "  ".join(f"#{r['clone']} n={r['n']}" for _, r in dc.iterrows()))
        ax.set_xticks(range(len(constructs)), ticks, fontsize=7)
        ax.set_ylabel("mean fluorescence per cell (counts)")
        ax.set_title(CH_TITLE[ch])
        ax.margins(y=0.15)
    ax = axes[-1]
    pooled = ratio[ratio["level"] == "pooled"]
    pairs = ratio[ratio["level"] == "clone_pair"]
    xt, xl = [], []
    for i, ch in enumerate(chans):
        for j, (metric, lab) in enumerate((("mean", "raw"), ("bfp_ratio", "BFP-norm."))):
            x = i * 2.6 + j
            xt.append(x); xl.append(f"{ch}\n{lab}")
            p = pooled[(pooled["channel"] == ch) & (pooled["metric"] == metric)]
            pp = pairs[(pairs["channel"] == ch) & (pairs["metric"] == metric)]
            col = "#444444"
            if not p.empty and np.isfinite(p.iloc[0]["ratio"]):
                r = p.iloc[0]
                ax.bar(x, r["ratio"], width=0.7, color=a["colors"]["test"], alpha=0.35,
                       edgecolor=a["colors"]["test"], linewidth=1)
                ax.errorbar(x, r["ratio"], yerr=[[r["ratio"] - r["ci_low"]], [r["ci_high"] - r["ratio"]]],
                            fmt="none", ecolor=col, elinewidth=1.3, capsize=0)
                ax.annotate(f"{r['ratio']:.2f}", (x, r["ci_high"]), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=7)
            elif not p.empty:
                ax.annotate("clones\ndisagree:\nnot pooled", (x, 0.02), ha="center", fontsize=6.5,
                            color="#191919")
            ax.scatter(np.full(len(pp), x) + np.linspace(-0.2, 0.2, max(len(pp), 1))[:len(pp)],
                       pp["ratio"], s=10, color="#191919", zorder=3, linewidths=0)
    ax.axhline(1, color="#999999", linewidth=0.8, linestyle="--")
    ax.set_xticks(xt, xl)
    ax.set_ylabel(f"{a['promoter_test']} / {a['promoter_reference']}")
    ax.set_title("Promoter ratio (unitless)")
    ax.set_ylim(bottom=0)
    _caption(fig, "Left: bars = mean of clone means; markers = each clone (circle #1, square #2) with 95% bootstrap CI; n under each bar. "
                  "Green and red are on separate axes because their units differ. Right: pooled ratio "
                  "(bar, 95% CI; given only if the clones agree) and every clone-vs-clone ratio (dots).")
    fig.tight_layout()
    _save(fig, figdir, f"promoter_bars{tag}", a["figure_dpi"], made)


def fig_ladder(ladder, a, figdir, made, tag):
    if ladder.empty:
        return
    chans = [ch for ch in analyse.REPORTERS if (ladder["channel"] == ch).any()]
    fig, axes = plt.subplots(1, len(chans), figsize=(4.4 * len(chans), 3.4), squeeze=False)
    for ax, ch in zip(axes[0], chans):
        d = ladder[ladder["channel"] == ch].reset_index(drop=True)
        d = pd.concat([d[d["kind"] == "ladder"].sort_values("ladder_rank"),
                       d[d["kind"] == "sample"]]).reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        for yi, (_, r) in zip(y, d.iterrows()):
            promoter = ("" if r["kind"] == "ladder" else
                        a["promoter_test"] if r["name"].startswith(a["promoter_test"]) else
                        a["promoter_reference"] if r["name"].startswith(a["promoter_reference"]) else "")
            col = a["colors"]["control"] if r["kind"] == "ladder" else _color(promoter, a)
            ax.barh(yi, r["integrated_mean"], height=0.6, color=col, alpha=0.35, edgecolor=col, linewidth=1)
            ax.errorbar(r["integrated_mean"], yi,
                        xerr=[[r["integrated_mean"] - r["ci_low"]], [r["ci_high"] - r["integrated_mean"]]],
                        fmt="none", ecolor="#444444", elinewidth=1.1)
            note = f"n={r['n']}"
            if r["n_saturated_excluded"]:
                note += f", {r['n_saturated_excluded']} saturated excluded"
            if isinstance(r["order_check"], str) and r["order_check"]:
                note += f"  [{r['order_check']}]"
            ax.annotate(note, (r["ci_high"], yi), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=6.3, color="#666666")
        ax.set_yticks(y, d["unit"])
        ax.set_xscale("log")
        ax.set_xlabel("total fluorescence per cell (integrated counts)")
        ax.set_title(f"Ladder and constructs, {CH_TITLE[ch]}")
        ax.set_xlim(right=ax.get_xlim()[1] * 40)
        ax.grid(axis="y", visible=False)
    _caption(fig, "Mean total (integrated) fluorescence per cell with 95% bootstrap CI, log axis. "
                  "Saturated cells are excluded, which lowers the brightest strains. "
                  "Only comparable within a channel; no TagBFP normalisation (controls carry no TagBFP).")
    fig.tight_layout()
    _save(fig, figdir, f"ladder{tag}", a["figure_dpi"], made)


def fig_localisation(loc, a, figdir, made, tag):
    if loc.empty:
        return
    chans = [ch for ch in analyse.REPORTERS if (loc["channel"] == ch).any()]
    order = {"nucleus": 0, "cytoplasm": 1, "plasma_membrane": 2}
    fig, axes = plt.subplots(1, len(chans), figsize=(4.2 * len(chans), 3.6), squeeze=False, sharex=True)
    for ax, ch in zip(axes[0], chans):
        d = loc[loc["channel"] == ch].copy()
        d["k"] = [(1 if r == "sample" else 0, order.get(e, 3), u)
                  for r, e, u in zip(d["role"], d["expected_localisation"], d["unit"])]
        d = d.sort_values("k").reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        nuc = d[(d["role"] != "sample") & (d["expected_localisation"] == "nucleus")]["nuc_fraction_median"]
        if not nuc.empty:
            ax.axvspan(nuc.min(), nuc.max(), color=a["colors"]["control"], alpha=0.12, linewidth=0)
        for yi, (_, r) in zip(y, d.iterrows()):
            is_s = r["role"] == "sample"
            promoter = r["construct"].split("_")[0] if is_s else ""
            col = _color(promoter, a) if is_s else a["colors"]["control"]
            ax.errorbar(r["nuc_fraction_median"], yi,
                        xerr=[[r["nuc_fraction_median"] - r["ci_low"]], [r["ci_high"] - r["nuc_fraction_median"]]],
                        fmt="o", ms=5, color=col, elinewidth=1.1)
        labels = [f"{u}  ({e.replace('plasma_membrane', 'membrane')})" if r != "sample" else u
                  for u, e, r in zip(d["unit"], d["expected_localisation"], d["role"])]
        ax.set_yticks(y, labels)
        ax.set_xlabel("nuclear fraction (median per strain / clone)")
        ax.set_title(f"Nuclear localisation, {CH_TITLE[ch]}")
        ax.grid(axis="y", visible=False)
    _caption(fig, "Median with 95% bootstrap CI. Grey band: range of the nuclear references. The nucleus "
                  "is found in the measured channel (no nuclear marker), which biases all values upward: "
                  "read samples against the references, not as absolute fractions.")
    fig.tight_layout()
    _save(fig, figdir, f"localisation{tag}", a["figure_dpi"], made)


# --------------------------------------------------------------------------- #
def make_all(out: Path, cells_all: pd.DataFrame, cfg: dict[str, Any],
             group: str | None = None) -> list[Path]:
    _style()
    a = cfg["analysis"]
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    cells = analyse.usable(cells_all, a)
    t = {name: pd.read_csv(out / f"{name}.csv", dtype={"clone": str, "clone_a": str, "clone_b": str,
                                                       "test_clone": str, "reference_clone": str},
                           keep_default_na=True)
         for name in ("expression", "promoter_ratio", "ladder", "localisation", "noise")}
    for df in t.values():
        for col in ("clone", "promoter", "construct", "group", "strain", "unit", "order_check"):
            if col in df:
                df[col] = df[col].astype(object).where(df[col].notna(), "").astype(str)
    tag = f"_{group}" if group else ""
    made: list[Path] = []
    fig_histograms(cells, a, group, figdir, made, tag)
    fig_noise(t["noise"], a, figdir, made, tag)
    fig_cv2_vs_mean(t["noise"], a, figdir, made, tag)
    fig_promoter(t["expression"], t["promoter_ratio"], a, figdir, made, tag)
    fig_ladder(t["ladder"], a, figdir, made, tag)
    fig_localisation(t["localisation"], a, figdir, made, tag)
    return made


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis_dir", type=Path, help="folder written by analyse.py")
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    ap.add_argument("--group")
    ap.add_argument("--cells", type=Path, help="default: <analysis_dir>/../cells.csv")
    a = ap.parse_args(argv)
    cfg = samples.load_config(a.config)
    cells = analyse.load_cells(a.cells or a.analysis_dir.parent / "cells.csv")
    made = make_all(a.analysis_dir, cells, cfg, a.group)
    print(f"{len(made)} files in {a.analysis_dir / 'figures'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
