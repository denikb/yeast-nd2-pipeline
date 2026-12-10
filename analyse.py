"""
analyse.py — the biological analyses. Reads ONLY <run>/cells.csv.

Usage (from Desktop\\claude):
    .\\yeast analyse.py yeast_nd2_pipeline\\results\\full                 all groups
    .\\yeast analyse.py yeast_nd2_pipeline\\results\\full --group G3
    .\\yeast analyse.py yeast_nd2_pipeline\\results\\full --no-plots

Writes to <run>/analysis/ (one CSV per analysis, summary.txt, analysis_log.json)
and, unless --no-plots, figures to <run>/analysis/figures/ via plots.py, which
draws only from these tables (and the same selected cells), so every figure
shows exactly the numbers reported here.

Cells used: passed_filters, field sets in config analysis.field_sets.
Statistic per clone = mean over cells; CIs are percentile bootstraps with cells
resampled within each clone. Clones are analysed separately first; a pooled
value is given only when the clones of a construct agree.

1. expression.csv        mean fluorescence per clone (raw corrected and BFP-normalised)
   promoter_ratio.csv    test/reference promoter, per reporter channel, every
                         clone x clone pair + pooled (only if clones agree)
   clone_agreement.csv   clone-vs-clone ratio for every construct
2. ladder.csv            TOTAL (integrated) fluorescence per cell, ladder + samples,
                         within one channel; saturated cells excluded and counted
3. localisation.csv      nuclear fraction per strain, bracketed by references
4. bleedthrough.csv      signal in other channels per unit own signal
5. background_strains.csv  BY4741 vs YDK901-1, compared, never averaged
6. noise.csv             CV and CV2 per clone (and per control strain), always with n

Green and red are NEVER compared in absolute units (different fluorophore,
exposure and filters): only unitless ratios are put side by side.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as _md
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

import qc
import samples

REPORTERS = ("green", "red")
CHANNELS = ("bfp", "green", "red")


# --------------------------------------------------------------------------- #
# Loading and helpers
# --------------------------------------------------------------------------- #
def load_cells(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    c = pd.to_numeric(df["clone"], errors="coerce")
    df["clone"] = [("" if pd.isna(v) else str(int(v))) for v in c]
    for col in ("promoter", "group", "construct", "reporter_channel", "role", "strain"):
        df[col] = df[col].fillna("").astype(str)
    return df


def usable(cells: pd.DataFrame, a: dict[str, Any]) -> pd.DataFrame:
    """The cells every analysis and every figure uses."""
    ok = cells["passed_filters"].astype(bool) & cells["field_set"].isin(a["field_sets"])
    return cells[ok]


def unit_label(row: pd.Series | dict) -> str:
    """'G3 synthetic_green #1' for a clone, strain name for a control."""
    return (f"{row['construct']} #{row['clone']}" if row.get("clone") else str(row["strain"]))


def boot(arrays: list[np.ndarray], fn: Callable[..., float], n: int, level: float,
         rng: np.random.Generator) -> tuple[float, float, float]:
    """Estimate fn(*arrays) and a percentile bootstrap CI, each array resampled
    independently (cells within a clone)."""
    arrays = [np.asarray(x, float) for x in arrays]
    est = float(fn(*arrays))
    if any(len(x) < 2 for x in arrays):
        return est, np.nan, np.nan
    idx = [rng.integers(0, len(x), size=(n, len(x))) for x in arrays]
    vals = np.array([fn(*[x[i[k]] for x, i in zip(arrays, idx)]) for k in range(n)])
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return est, np.nan, np.nan
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return est, float(lo), float(hi)


def cv(x: np.ndarray) -> float:
    m = np.mean(x)
    return float(np.std(x, ddof=1) / m) if len(x) > 1 and m > 0 else np.nan


def cv2(x: np.ndarray) -> float:
    v = cv(x)
    return v * v if np.isfinite(v) else np.nan


def _mean_of_means(*arrays: np.ndarray) -> float:
    return float(np.mean([np.mean(x) for x in arrays]))


def _ratio_of_pooled(k: int) -> Callable[..., float]:
    """First k arrays = test clones, rest = reference clones."""
    def f(*arrays):
        den = _mean_of_means(*arrays[k:])
        return _mean_of_means(*arrays[:k]) / den if den > 0 else np.nan
    return f


def _ratio(x: np.ndarray, y: np.ndarray) -> float:
    my = np.mean(y)
    return float(np.mean(x) / my) if my > 0 else np.nan


def bfp_threshold(cells: pd.DataFrame, a: dict) -> float:
    """Minimum bfp_mean for a TagBFP-positive cell: bfp_positive_sd x the SD of
    the (TagBFP-free) background strains' corrected BFP, abnormal fields excluded."""
    bg = cells[cells["strain"].isin(a["background_strains"])]
    if "flag_bg_outlier" in bg:
        bg = bg[~bg["flag_bg_outlier"].astype(bool)]
    x = bg["bfp_mean"].dropna().to_numpy(float)
    if len(x) < 2:
        raise ValueError("no background-strain cells to set the TagBFP-positive threshold")
    return float(a["bfp_positive_sd"] * np.std(x, ddof=1))


def expression_status(cells: pd.DataFrame, a: dict, group: str | None = None) -> pd.DataFrame:
    """Per sample clone: is its own-colour signal distinguishable from the background
    strains? Not expressing = median below expressing_sd x SD of the background
    strains' single-cell values in that colour (abnormal-background fields excluded)."""
    bg = cells[cells["strain"].isin(a["background_strains"])]
    if "flag_bg_outlier" in bg:
        bg = bg[~bg["flag_bg_outlier"].astype(bool)]
    s = cells[cells["role"] == "sample"]
    if group:
        s = s[s["group"] == group]
    rows = []
    for (grp, construct, clone), d in s.groupby(["group", "construct", "clone"]):
        ch = d["reporter_channel"].iloc[0]
        x = bg[f"{ch}_mean"].dropna().to_numpy(float)
        sd = float(np.std(x, ddof=1)) if len(x) > 1 else np.nan
        thr = a["expressing_sd"] * sd
        med = float(d[f"{ch}_mean"].median())
        rows.append({"group": grp, "construct": construct, "clone": clone, "strain": d["strain"].iloc[0],
                     "channel": ch, "n": len(d), "median": med, "background_sd": sd, "threshold": thr,
                     "bfp_median": float(d["bfp_mean"].median()),
                     "expressing": bool(med >= thr) if np.isfinite(thr) else True})
    return pd.DataFrame(rows, columns=["group", "construct", "clone", "strain", "channel", "n", "median",
                                       "background_sd", "threshold", "bfp_median", "expressing"])


def _dark(a: dict) -> set:
    """(group, construct, clone) of not-expressing clones; empty unless run_analysis set it."""
    return a.get("not_expressing", set())


def _is_dark(a: dict, grp, construct, clone) -> bool:
    return (grp, construct, clone) in _dark(a)


def metric_values(c: pd.DataFrame, ch: str, metric: str, a: dict) -> tuple[np.ndarray, int]:
    """Per-cell values of one metric; for bfp_ratio only TagBFP-positive cells.
    Returns (values, number of TagBFP-negative cells left out)."""
    if metric == "bfp_ratio":
        pos = c["bfp_mean"] >= a["bfp_min"]
        return c.loc[pos, f"{ch}_bfp_ratio"].dropna().to_numpy(float), int((~pos).sum())
    return c[f"{ch}_{metric}"].dropna().to_numpy(float), 0


def units(cells: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    """One row per measured unit: a clone (role sample) or a strain (others)."""
    sel = cells[cells["role"] != "background"]
    if group:
        sel = sel[(sel["role"] != "sample") | (sel["group"] == group)]
    keys = ["role", "group", "strain", "construct", "promoter", "reporter_channel", "clone"]
    u = sel.groupby(keys, dropna=False).size().rename("n").reset_index()
    u = u[u["reporter_channel"].isin(REPORTERS)]
    return u.sort_values(["role", "reporter_channel", "construct", "clone"]).reset_index(drop=True)


def unit_cells(cells: pd.DataFrame, u: pd.Series) -> pd.DataFrame:
    s = cells[(cells["strain"] == u["strain"])]
    return s[s["clone"] == u["clone"]] if u["clone"] else s


# --------------------------------------------------------------------------- #
# 1. Expression and promoter comparison
# --------------------------------------------------------------------------- #
METRICS = {"mean": "{ch}_mean", "bfp_ratio": "{ch}_bfp_ratio"}


def expression_table(cells: pd.DataFrame, a: dict, rng: np.random.Generator,
                     group: str | None = None) -> pd.DataFrame:
    rows = []
    for _, u in units(cells, group).iterrows():
        ch = u["reporter_channel"]
        c = unit_cells(cells, u)
        qc.assert_single_exposure_group(c[f"{ch}_exposure_group"], f"expression {unit_label(u)}")
        for metric, pat in METRICS.items():
            if metric == "bfp_ratio" and u["role"] != "sample":
                continue                      # TagBFP only in samples (never a ratio otherwise)
            x, n_neg = metric_values(c, ch, metric, a)
            est, lo, hi = boot([x], np.mean, a["bootstrap_n"], a["ci_level"], rng)
            rows.append({**{k: u[k] for k in ("role", "group", "strain", "construct",
                                               "promoter", "clone")},
                         "channel": ch, "metric": metric, "unit": unit_label(u), "n": len(x),
                         "n_bfp_negative_excluded": n_neg,
                         "mean": est, "ci_low": lo, "ci_high": hi,
                         "median": float(np.median(x)) if len(x) else np.nan,
                         "low_n": len(x) < a["min_cells_per_clone"],
                         "expressing": not _is_dark(a, u["group"], u["construct"], u["clone"])})
    return pd.DataFrame(rows)


def clone_agreement(cells: pd.DataFrame, a: dict, rng: np.random.Generator,
                    group: str | None = None) -> pd.DataFrame:
    s = cells[cells["role"] == "sample"]
    if group:
        s = s[s["group"] == group]
    rows = []
    for (grp, construct), d in s.groupby(["group", "construct"]):
        ch = d["reporter_channel"].iloc[0]
        clones = sorted(d["clone"].unique())
        for metric in METRICS:
            for i in range(len(clones)):
                for j in range(i + 1, len(clones)):
                    x, _ = metric_values(d[d["clone"] == clones[i]], ch, metric, a)
                    y, _ = metric_values(d[d["clone"] == clones[j]], ch, metric, a)
                    dark = [c for c in (clones[i], clones[j]) if _is_dark(a, grp, construct, c)]
                    if dark:   # no signal: a ratio would divide by (or of) noise
                        r = lo = hi = np.nan
                        disagree = True
                        note = "not expressing: " + ", ".join(f"#{c}" for c in dark)
                    else:
                        r, lo, hi = boot([x, y], _ratio, a["bootstrap_n"], a["ci_level"], rng)
                        disagree = (np.isfinite(lo) and (lo > 1 or hi < 1)
                                    and abs(r - 1) > a["clone_disagree_relative"])
                        note = ""
                    rows.append({"group": grp, "construct": construct, "channel": ch,
                                 "metric": metric, "clone_a": clones[i], "clone_b": clones[j],
                                 "n_a": len(x), "n_b": len(y), "ratio_a_over_b": r,
                                 "ci_low": lo, "ci_high": hi, "disagree": bool(disagree),
                                 "note": note})
    return pd.DataFrame(rows)


def promoter_ratios(cells: pd.DataFrame, agree: pd.DataFrame, a: dict,
                    rng: np.random.Generator, group: str | None = None) -> pd.DataFrame:
    s = cells[cells["role"] == "sample"]
    if group:
        s = s[s["group"] == group]
    rows = []
    for (grp, ch), d in s.groupby(["group", "reporter_channel"]):
        test = d[d["promoter"] == a["promoter_test"]]
        ref = d[d["promoter"] == a["promoter_reference"]]
        if test.empty or ref.empty:
            continue
        qc.assert_single_exposure_group(d[f"{ch}_exposure_group"], f"promoter ratio {grp} {ch}")
        for metric in METRICS:
            tc = {k: metric_values(v, ch, metric, a)[0] for k, v in test.groupby("clone")}
            rc = {k: metric_values(v, ch, metric, a)[0] for k, v in ref.groupby("clone")}
            base = {"group": grp, "channel": ch, "metric": metric,
                    "test_construct": test["construct"].iloc[0],
                    "reference_construct": ref["construct"].iloc[0]}
            dark = ([f"{base['test_construct']} #{k}" for k in tc
                     if _is_dark(a, grp, base["test_construct"], k)]
                    + [f"{base['reference_construct']} #{k}" for k in rc
                       if _is_dark(a, grp, base["reference_construct"], k)])
            for kt, xt in tc.items():
                for kr, xr in rc.items():
                    pair_dark = [n for n in (f"{base['test_construct']} #{kt}",
                                             f"{base['reference_construct']} #{kr}") if n in dark]
                    if pair_dark:
                        r = lo = hi = np.nan
                        st = "not expressing: " + ", ".join(pair_dark)
                    else:
                        r, lo, hi = boot([xt, xr], _ratio, a["bootstrap_n"], a["ci_level"], rng)
                        st = ""
                    rows.append({**base, "level": "clone_pair", "test_clone": kt,
                                 "reference_clone": kr, "n_test": len(xt), "n_reference": len(xr),
                                 "ratio": r, "ci_low": lo, "ci_high": hi, "status": st})
            ag = agree[(agree["group"] == grp) & (agree["metric"] == metric)
                       & agree["construct"].isin([base["test_construct"],
                                                  base["reference_construct"]])]
            bad = (ag[ag["disagree"] & (ag["note"].fillna("") == "")] if "note" in ag
                   else ag[ag["disagree"]])
            arrays = list(tc.values()) + list(rc.values())
            if dark:
                r = lo = hi = np.nan
                status = "NOT POOLED: not expressing: " + ", ".join(dark)
            elif bad.empty:
                r, lo, hi = boot(arrays, _ratio_of_pooled(len(tc)), a["bootstrap_n"],
                                 a["ci_level"], rng)
                status = "pooled (clones agree)"
            else:
                r = lo = hi = np.nan
                status = ("NOT POOLED: clones disagree in "
                          + ", ".join(sorted(set(bad["construct"]))))
            rows.append({**base, "level": "pooled", "test_clone": "+".join(tc),
                         "reference_clone": "+".join(rc),
                         "n_test": sum(len(x) for x in tc.values()),
                         "n_reference": sum(len(x) for x in rc.values()),
                         "ratio": r, "ci_low": lo, "ci_high": hi, "status": status})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. Intensity ladder (integrated per cell, within a channel)
# --------------------------------------------------------------------------- #
def ladder_table(cells: pd.DataFrame, all_cells: pd.DataFrame, a: dict,
                 rng: np.random.Generator, group: str | None = None) -> pd.DataFrame:
    rows = []
    for ch in REPORTERS:
        entries = []
        for rank, gene in enumerate(a["ladder"]):
            strains = sorted(s for s in cells.loc[(cells["role"] == "intensity_reference")
                                                  & (cells["reporter_channel"] == ch), "strain"].unique()
                             if s.split("-")[0] == gene)
            for s in strains:
                entries.append(("ladder", rank, "control", s, "", cells[cells["strain"] == s]))
        smp = cells[(cells["role"] == "sample") & (cells["reporter_channel"] == ch)]
        if group:
            smp = smp[smp["group"] == group]
        # one entry per group's clone: the same construct name in two groups is two strains
        for (grp, construct, clone), d in smp.groupby(["group", "construct", "clone"]):
            entries.append(("sample", np.nan, grp, construct, clone, d))
        if not entries:
            continue
        qc.assert_single_exposure_group(pd.concat([e[5] for e in entries])[f"{ch}_exposure_group"],
                                        f"ladder {ch}")
        for kind, rank, grp, name, clone, d in entries:
            x = d[f"{ch}_integrated"].dropna().to_numpy(float)
            est, lo, hi = boot([x], np.mean, a["bootstrap_n"], a["ci_level"], rng)
            strain_all = all_cells[all_cells["strain"].isin(d["strain"].unique())
                                   & all_cells["field_set"].isin(a["field_sets"])]
            if clone:
                strain_all = strain_all[(strain_all["clone"] == clone) & (strain_all["group"] == grp)]
            rows.append({"channel": ch, "kind": kind, "ladder_rank": rank, "group": grp, "name": name,
                         "expressing": not (clone and _is_dark(a, grp, name, clone)),
                         "clone": clone, "unit": f"{name} #{clone}" if clone else name,
                         "n": len(x), "integrated_mean": est, "ci_low": lo, "ci_high": hi,
                         "n_saturated_excluded": int(strain_all["flag_saturated"].sum()),
                         "low_n": len(x) < a["min_cells_per_clone"]})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    # expected ordering of adjacent ladder members (pooled per gene)
    t["order_check"] = ""
    for ch in REPORTERS:
        lad = t[(t["channel"] == ch) & (t["kind"] == "ladder")].sort_values("ladder_rank")
        for (i, r1), (j, r2) in zip(lad.iterrows(), list(lad.iterrows())[1:]):
            ok = r1["ci_low"] > r2["ci_high"]
            t.loc[i, "order_check"] = (f"> {r2['name']}: " + ("yes" if ok else
                                       "NOT RESOLVED" if r1["integrated_mean"] > r2["integrated_mean"]
                                       else "WRONG ORDER"))
    return t


# --------------------------------------------------------------------------- #
# 3. Nuclear localisation, bracketed by the references
# --------------------------------------------------------------------------- #
def localisation_table(cells: pd.DataFrame, a: dict, rng: np.random.Generator,
                       group: str | None = None) -> pd.DataFrame:
    rows = []
    for _, u in units(cells, group).iterrows():
        if u["role"] not in ("sample", "localisation_reference", "intensity_reference"):
            continue
        ch = u["reporter_channel"]
        c = unit_cells(cells, u)
        x = c[f"{ch}_nuc_fraction"].dropna().to_numpy(float)
        expressing = not _is_dark(a, u["group"], u["construct"], u["clone"])
        est, lo, hi = (boot([x], np.median, a["bootstrap_n"], a["ci_level"], rng) if expressing
                       else (np.nan, np.nan, np.nan))   # no signal to localise
        exp_loc = c["expected_localisation"].iloc[0] if len(c) else ""
        rows.append({"role": u["role"], "group": u["group"], "unit": unit_label(u),
                     "strain": u["strain"], "construct": u["construct"], "clone": u["clone"],
                     "channel": ch, "expected_localisation": exp_loc, "n": len(x),
                     "nuc_fraction_median": est, "ci_low": lo, "ci_high": hi,
                     "expressing": expressing})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["bracket"] = ""
    for ch in REPORTERS:
        refs = t[(t["channel"] == ch) & (t["role"] != "sample")]
        nuc = refs[refs["expected_localisation"] == "nucleus"]["nuc_fraction_median"]
        non = refs[refs["expected_localisation"] != "nucleus"]["nuc_fraction_median"]
        if nuc.empty or non.empty:
            continue
        for i, r in t[(t["channel"] == ch) & (t["role"] == "sample")].iterrows():
            m = r["nuc_fraction_median"]
            if not r["expressing"]:
                t.loc[i, "bracket"] = "not expressing: no signal to localise"
                continue
            if m > non.max() and m >= nuc.min():
                b = "within/above nuclear references"
            elif m > non.max():
                b = "between non-nuclear and nuclear references"
            else:
                b = "NOT above non-nuclear references"
            t.loc[i, "bracket"] = (f"{b} (nuclear refs {nuc.min():.2f}-{nuc.max():.2f}, "
                                   f"non-nuclear refs {non.min():.2f}-{non.max():.2f})")
    return t


# --------------------------------------------------------------------------- #
# 4. Bleed-through
# --------------------------------------------------------------------------- #
def _slope0(x: np.ndarray, y: np.ndarray) -> float:
    sxx = np.sum(x * x)
    return float(np.sum(x * y) / sxx) if sxx > 0 else np.nan


def bleedthrough_table(cells: pd.DataFrame, a: dict, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for kind, genes in (("primary", a["bleedthrough_strains"]),
                        ("check", a["bleedthrough_check_strains"])):
        for gene in genes:
            for strain in sorted(cells.loc[cells["strain"].str.split("-").str[0] == gene,
                                           "strain"].unique()):
                d = cells[cells["strain"] == strain]
                src = d["reporter_channel"].iloc[0]
                if src not in REPORTERS:
                    continue
                for tgt in CHANNELS:
                    if tgt == src:
                        continue
                    dd = d[[f"{src}_mean", f"{tgt}_mean"]].dropna()
                    x, y = dd[f"{src}_mean"].to_numpy(float), dd[f"{tgt}_mean"].to_numpy(float)
                    k, lo, hi = boot([np.c_[x, y]], lambda m: _slope0(m[:, 0], m[:, 1]),
                                     a["bootstrap_n"], a["ci_level"], rng)
                    rows.append({"kind": kind, "strain": strain, "from_channel": src,
                                 "to_channel": tgt, "n": len(x), "coefficient": k,
                                 "ci_low": lo, "ci_high": hi,
                                 "warn": bool(np.isfinite(k) and k > a["bleedthrough_warn"])})
    t = pd.DataFrame(rows)
    return t


# --------------------------------------------------------------------------- #
# 5. Background strains
# --------------------------------------------------------------------------- #
def background_table(cells: pd.DataFrame, a: dict) -> pd.DataFrame:
    s1, s2 = a["background_strains"]
    bg = cells[cells["strain"].isin([s1, s2])]
    if "flag_bg_outlier" in bg:
        bg = bg[~bg["flag_bg_outlier"].astype(bool)]
    rows = []
    for ch in CHANNELS:
        st = {}
        for s in (s1, s2):
            x = bg.loc[bg["strain"] == s, f"{ch}_mean_bgonly"].dropna().to_numpy(float)
            st[s] = (np.mean(x) if len(x) else np.nan,
                     np.std(x, ddof=1) if len(x) > 1 else np.nan, len(x))
        (m1, sd1, n1), (m2, sd2, n2) = st[s1], st[s2]
        diff = m1 - m2
        se = np.sqrt(sd1 ** 2 / n1 + sd2 ** 2 / n2) if min(n1, n2) > 1 else np.nan
        z = abs(diff) / se if se and se > 0 else np.nan
        rel = abs(diff) / max(abs(m1), abs(m2)) if max(abs(m1), abs(m2)) > 0 else np.nan
        rows.append({"channel": ch, f"{s1}_mean": m1, f"{s1}_sd": sd1, f"{s1}_n": n1,
                     f"{s2}_mean": m2, f"{s2}_sd": sd2, f"{s2}_n": n2,
                     "difference": diff, "z": z, "relative_difference": rel,
                     "disagree": bool(np.isfinite(z) and z > a["background_disagree_z"]
                                      and rel > a["background_disagree_relative"])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 6. Noise
# --------------------------------------------------------------------------- #
def noise_table(cells: pd.DataFrame, a: dict, rng: np.random.Generator,
                group: str | None = None) -> pd.DataFrame:
    rows = []
    for _, u in units(cells, group).iterrows():
        ch = u["reporter_channel"]
        c = unit_cells(cells, u)
        for metric, pat in METRICS.items():
            if metric == "bfp_ratio" and u["role"] != "sample":
                continue
            x, n_neg = metric_values(c, ch, metric, a)
            expressing = not _is_dark(a, u["group"], u["construct"], u["clone"])
            if expressing:
                v, vlo, vhi = boot([x], cv, a["bootstrap_n"], a["ci_level"], rng)
                v2, v2lo, v2hi = boot([x], cv2, a["bootstrap_n"], a["ci_level"], rng)
            else:      # CV of a signal at background level measures the background, not the promoter
                v = vlo = vhi = v2 = v2lo = v2hi = np.nan
            rows.append({"role": u["role"], "group": u["group"], "unit": unit_label(u),
                         "strain": u["strain"], "construct": u["construct"],
                         "promoter": u["promoter"], "clone": u["clone"], "channel": ch,
                         "metric": metric, "n": len(x), "mean": float(np.mean(x)) if len(x) else np.nan,
                         "sd": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
                         "cv": v, "cv_ci_low": vlo, "cv_ci_high": vhi,
                         "cv2": v2, "cv2_ci_low": v2lo, "cv2_ci_high": v2hi,
                         "n_nonpositive": int((x <= 0).sum()),
                         "n_bfp_negative_excluded": n_neg,
                         "low_n": len(x) < a["min_cells_per_clone"],
                         "expressing": expressing})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _ci(r, lo="ci_low", hi="ci_high", fmt="{:.3g}") -> str:
    if not np.isfinite(r[lo]):
        return "CI n/a"
    return f"[{fmt.format(r[lo])}, {fmt.format(r[hi])}]"


def summary_text(t: dict[str, pd.DataFrame], a: dict) -> list[str]:
    L: list[str] = []
    pct = f"{a['ci_level']:.0%}"
    thr = float(t["settings_used"]["bfp_positive_min_bfp_mean"].iloc[0])
    L.append(f"All CIs: {pct} bootstrap, cells resampled within clone. "
             f"LOW_N = fewer than {a['min_cells_per_clone']} cells.")
    L.append(f"BFP-normalised values use TagBFP-positive cells only (bfp_mean >= {thr:.1f}, "
             f"= {a['bfp_positive_sd']:g} SD of the background strains' BFP).")
    st = t.get("expression_status", pd.DataFrame())
    dark = st[~st["expressing"].astype(bool)] if len(st) else st
    L.append(f"NOT EXPRESSING = clone median below {a['expressing_sd']:g} SD of the background strains "
             "in its colour; left out of ratios, clone agreement, noise and localisation.")
    if len(dark):
        for _, r in dark.iterrows():
            L.append(f"   !! NOT EXPRESSING  {r['group']} {r['construct']} #{r['clone']} ({r['strain']}): "
                     f"median {r['median']:.1f} < {r['threshold']:.1f}  n {r['n']}  "
                     f"(TagBFP median {r['bfp_median']:.0f})")
    else:
        L.append("   every sample clone is expressing")
    L.append("")

    L.append("1. PROMOTER COMPARISON  (ratio = "
             f"{a['promoter_test']} / {a['promoter_reference']}, mean fluorescence per cell)")
    for _, r in t["clone_agreement"].iterrows():
        if r.get("note"):
            L.append(f"   clones {r['group']} {r['construct']:16s} {r['metric']:9s} #{r['clone_a']}/#{r['clone_b']}: "
                     f"{r['note']}")
            continue
        L.append(f"   clones {r['group']} {r['construct']:16s} {r['metric']:9s} #{r['clone_a']}/#{r['clone_b']} = "
                 f"{r['ratio_a_over_b']:.2f} {_ci(r, fmt='{:.2f}')}  n {r['n_a']}/{r['n_b']}"
                 + ("   !! CLONES DISAGREE" if r["disagree"] else ""))
    pr = t["promoter_ratio"]
    for _, r in pr[pr["level"] == "pooled"].iterrows():
        val = (f"{r['ratio']:.3f} {_ci(r, fmt='{:.3f}')}" if np.isfinite(r["ratio"]) else "—")
        L.append(f"   {r['group']} {r['channel']:5s} {r['metric']:9s} pooled ratio {val}  "
                 f"n {r['n_test']}/{r['n_reference']}  {r['status']}")
    for _, r in pr[pr["level"] == "clone_pair"].iterrows():
        L.append(f"      {r['group']} {r['channel']:5s} {r['metric']:9s} clone {r['test_clone']} vs "
                 f"{r['reference_clone']}: "
                 + (r["status"] if r["status"] else f"{r['ratio']:.3f} {_ci(r, fmt='{:.3f}')}")
                 + f"  n {r['n_test']}/{r['n_reference']}")

    L.append("\n2. INTENSITY LADDER  (mean TOTAL fluorescence per cell, within channel)")
    for _, r in t["ladder"].iterrows():
        L.append(f"   {r['channel']:5s} {r['unit']:20s} {r['integrated_mean']:12.4g} "
                 f"{_ci(r)}  n {r['n']}"
                 + (f"  ({r['n_saturated_excluded']} saturated excluded)"
                    if r["n_saturated_excluded"] else "")
                 + (f"  {r['order_check']}" if r["order_check"] else "")
                 + ("  LOW_N" if r["low_n"] else ""))

    L.append("\n3. NUCLEAR LOCALISATION  (median nuclear fraction; nucleus found in the "
             "measured channel -> biased upward, compare with references only)")
    for _, r in t["localisation"].iterrows():
        L.append(f"   {r['channel']:5s} {r['unit']:20s} {r['expected_localisation']:16s} "
                 f"{r['nuc_fraction_median']:.3f} {_ci(r, fmt='{:.3f}')}  n {r['n']}"
                 + (f"\n         -> {r['bracket']}" if r["bracket"] else ""))

    L.append("\n4. BLEED-THROUGH  (signal in target channel per unit own signal; "
             f"warn above {a['bleedthrough_warn']:.0%})")
    for _, r in t["bleedthrough"].iterrows():
        L.append(f"   {r['kind']:7s} {r['strain']:10s} {r['from_channel']:5s} -> {r['to_channel']:5s} "
                 f"{r['coefficient']:+.4f} {_ci(r, fmt='{:+.4f}')}  n {r['n']}"
                 + ("   !! ABOVE THRESHOLD" if r["warn"] else ""))
    L.append("   (bfp -> other channels cannot be estimated: no TagBFP-only strain)")

    s1, s2 = a["background_strains"]
    L.append(f"\n5. BACKGROUND STRAINS  ({s1} vs {s2}, image-background-corrected, "
             "before autofluorescence; compared, NOT averaged)")
    for _, r in t["background_strains"].iterrows():
        L.append(f"   {r['channel']:5s} {s1} {r[f'{s1}_mean']:7.1f} (n {r[f'{s1}_n']})  "
                 f"{s2} {r[f'{s2}_mean']:7.1f} (n {r[f'{s2}_n']})  diff {r['difference']:+.1f}  "
                 f"z {r['z']:.1f}" + ("   !! DISAGREE" if r["disagree"] else "   agree"))

    L.append("\n6. NOISE  (CV and CV2 of per-cell fluorescence, per clone; n with every value)")
    for _, r in t["noise"].iterrows():
        if not r.get("expressing", True):
            L.append(f"   {r['channel']:5s} {r['group']:3s} {r['unit']:22s} {r['metric']:9s} n {r['n']:5d}  "
                     "not expressing: no CV")
            continue
        L.append(f"   {r['channel']:5s} {r['group']:3s} {r['unit']:22s} {r['metric']:9s} n {r['n']:5d}  "
                 f"mean {r['mean']:9.4g}  CV {r['cv']:.3f} {_ci(r, 'cv_ci_low', 'cv_ci_high', '{:.3f}')}  "
                 f"CV2 {r['cv2']:.3f}"
                 + (f"  ({r['n_nonpositive']} cells <= 0)" if r["n_nonpositive"] else "")
                 + (f"  ({r['n_bfp_negative_excluded']} BFP-negative left out)"
                    if r["n_bfp_negative_excluded"] else "")
                 + ("  LOW_N" if r["low_n"] else ""))
    return L


def run_analysis(cells_all: pd.DataFrame, cfg: dict, group: str | None = None
                 ) -> dict[str, pd.DataFrame]:
    a = dict(cfg["analysis"])
    rng = np.random.default_rng(a["random_seed"])
    cells = usable(cells_all, a)
    a["bfp_min"] = bfp_threshold(cells, a)
    t: dict[str, pd.DataFrame] = {}
    t["expression_status"] = expression_status(cells, a, group)
    st = t["expression_status"]
    a["not_expressing"] = {(r["group"], r["construct"], r["clone"])
                           for _, r in st[~st["expressing"]].iterrows()}
    t["expression"] = expression_table(cells, a, rng, group)
    t["clone_agreement"] = clone_agreement(cells, a, rng, group)
    t["promoter_ratio"] = promoter_ratios(cells, t["clone_agreement"], a, rng, group)
    t["ladder"] = ladder_table(cells, cells_all, a, rng, group)
    t["localisation"] = localisation_table(cells, a, rng, group)
    t["bleedthrough"] = bleedthrough_table(cells, a, rng)
    t["background_strains"] = background_table(cells, a)
    t["noise"] = noise_table(cells, a, rng, group)
    t["settings_used"] = pd.DataFrame([{"bfp_positive_min_bfp_mean": a["bfp_min"]}])
    return t


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--config", type=Path, default=here / "config.yaml")
    ap.add_argument("--group", help="only this group's samples (controls always included)")
    ap.add_argument("--out", type=Path, help="default: <run_dir>/analysis[_<group>]")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)

    cfg = samples.load_config(args.config)
    csv = args.run_dir / "cells.csv"
    cells = load_cells(csv)
    groups = sorted(cells.loc[cells["role"] == "sample", "group"].unique())
    if args.group and args.group not in groups:
        print(f"STOPPED: group {args.group!r} not in cells.csv; known: {groups}", file=sys.stderr)
        return 2
    out = args.out or args.run_dir / ("analysis" + (f"_{args.group}" if args.group else ""))
    out.mkdir(parents=True, exist_ok=True)

    t = run_analysis(cells, cfg, args.group)
    for name, df in t.items():
        df.to_csv(out / f"{name}.csv", index=False)
    lines = summary_text(t, cfg["analysis"])
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    log = {"cells_csv": str(csv.resolve()),
           "cells_csv_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
           "group": args.group, "groups_in_csv": groups,
           "analysis_settings": cfg["analysis"],
           "versions": {p: _md.version(p) for p in ("numpy", "pandas", "matplotlib")},
           "tables": {k: len(v) for k, v in t.items()}}
    if not args.no_plots:
        if args.group or len(groups) < 2:
            import plots
            figs = plots.make_all(out, cells, cfg, args.group)
            figdir = out / "figures"
        else:   # several groups: one comparison figure per analysis instead of mixed per-group plots
            import compare_groups
            figs = compare_groups.make_all(out, cells, cfg)
            figdir = out / "comparison"
        log["figures"] = [str(p.name) for p in figs]
        print(f"\n{len(figs)} file(s) in {figdir}")
    (out / "analysis_log.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print(f"tables and summary.txt written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
