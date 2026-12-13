"""Figures for the manuscript from the aggregated results (all_results.csv).

Journal style: serif (Times or the metric-compatible Liberation Serif), muted print-safe palette,
no chartjunk; each figure saved as 300 dpi PNG and vector PDF sized for a double-column page
(single column 88 mm, full width 180 mm).
Usage: python scripts/make_figures.py <all_results.csv> <out_dir>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MM = 1 / 25.4
COL, FULL = 88 * MM, 180 * MM
DSN = {"cic2017": "CIC-IDS2017", "unsw": "UNSW-NB15", "ciciot": "CIC-IoT2023"}
MOD = ["xgb", "lgbm", "rf", "mlp", "ft"]
MN = {"xgb": "XGBoost", "lgbm": "LightGBM", "rf": "RF", "mlp": "MLP", "ft": "FT-Tr.", "groot": "GROOT"}
# muted, print-safe (distinguishable in greyscale by lightness and hatching)
C = {"xgb": "#3B5B8C", "lgbm": "#6F8FB8", "rf": "#A9BCD6", "mlp": "#9C4A3E", "ft": "#D08C7E"}
GREY = ["#2F2F2F", "#7A7A7A", "#BDBDBD"]


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01})


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=300)
    plt.close(fig)


def mean_sd(df, **kw):
    g = df
    for k, v in kw.items():
        g = g[g[k] == v]
    return g.mean(numeric_only=True), g.std(numeric_only=True, ddof=1)


def fig_gap(df, out, dss):
    """Feature-space success versus realisable success (no defence)."""
    none = df[df.defence.fillna("none") == "none"]
    attacks = [("HSJ", "asr", "HSJ (T0), evasion"), ("HSJ", "real_asr", "HSJ (T0), realisable"),
               ("MoEvA2", "asr", "MoEvA2 (T1), evasion"), ("MoEvA2", "real_asr", "MoEvA2 (T1), realisable"),
               ("Grid-oracle", "real_asr", "Edit space (T2), realisable")]
    cols = ["#BDBDBD", "#2F2F2F", "#D9C7A7", "#8C6D3F", "#3B5B8C"]
    hatch = ["", "", "//", "//", ""]
    fig, axes = plt.subplots(1, len(dss), figsize=(FULL, 48 * MM), sharey=True)
    w = 0.16
    for ax, ds in zip(np.atleast_1d(axes), dss):
        x = np.arange(len(MOD))
        for j, (a, met, lab) in enumerate(attacks):
            m = [none[(none.dataset == ds) & (none.model == md) & (none.attack == a)][met] for md in MOD]
            mu = [v.mean() for v in m]; sd = [v.std(ddof=1) for v in m]
            ax.bar(x + (j - 2) * w, mu, w, yerr=sd, color=cols[j], hatch=hatch[j], edgecolor="0.25",
                   linewidth=0.3, error_kw=dict(lw=0.4, capsize=1), label=lab)
        ax.set_xticks(x); ax.set_xticklabels([MN[m] for m in MOD])
        ax.set_title(DSN[ds]); ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("Attack success rate")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, out, "fig_gap")


def fig_budget(df, out, dss):
    """Realisable success rate of the edit-space attack against the overhead budget."""
    none = df[(df.defence.fillna("none") == "none") & (df.attack == "A3-RESA")]
    fig, axes = plt.subplots(1, len(dss), figsize=(FULL, 46 * MM), sharey=True)
    ls = {"xgb": "-", "lgbm": "--", "rf": ":", "mlp": "-", "ft": "--"}
    mk = {"xgb": "o", "lgbm": "s", "rf": "^", "mlp": "o", "ft": "s"}
    for ax, ds in zip(np.atleast_1d(axes), dss):
        for m in MOD:
            g = none[(none.dataset == ds) & (none.model == m)].groupby("eps").real_asr
            mu, sd = g.mean(), g.std(ddof=1)
            if len(mu) == 0:
                continue
            ax.plot(mu.index, mu.values, ls[m], marker=mk[m], ms=2.5, color=C[m], label=MN[m])
            ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=C[m], alpha=0.15, lw=0)
        ax.set_xscale("log"); ax.set_xlabel(r"Overhead budget $\epsilon_\omega$")
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
        ax.minorticks_off(); ax.set_title(DSN[ds]); ax.set_ylim(0, 1)
        ax.axvline(0.2, color="0.6", lw=0.4, ls=(0, (2, 2)))
    np.atleast_1d(axes)[0].set_ylabel("Realisable success rate")
    np.atleast_1d(axes)[0].legend(loc="upper left", ncol=1)
    fig.tight_layout()
    save(fig, out, "fig_budget")


def fig_defence(df, out, dss):
    """Robust detection under the edit-space grid search for undefended and defended detectors."""
    g = df[df.attack == "Grid-oracle"].copy()
    g["defence"] = g.defence.fillna("none")
    groups = [("xgb", "none"), ("xgb", "RESA-AT"), ("lgbm", "none"), ("lgbm", "RESA-AT"), ("rf", "none"),
              ("rf", "RESA-AT"), ("groot", "GROOT"), ("mlp", "none"), ("mlp", "PGD-AT"), ("mlp", "RESA-AT"),
              ("ft", "none"), ("ft", "PGD-AT"), ("ft", "RESA-AT")]
    dcol = {"none": "#BDBDBD", "RESA-AT": "#3B5B8C", "PGD-AT": "#D08C7E", "GROOT": "#8C6D3F"}
    fig, axes = plt.subplots(1, len(dss), figsize=(FULL, 50 * MM), sharey=True)
    for ax, ds in zip(np.atleast_1d(axes), dss):
        xs, labs = [], []
        x = 0.0
        prev = None
        for m, d in groups:
            if prev is not None and m != prev:
                x += 0.5
            v = g[(g.dataset == ds) & (g.model == m) & (g.defence == d)].robust_detect
            if len(v):
                ax.bar(x, v.mean(), 0.8, yerr=v.std(ddof=1), color=dcol[d], edgecolor="0.25", linewidth=0.3,
                       error_kw=dict(lw=0.4, capsize=1))
            xs.append(x); labs.append(MN[m] if d in ("none", "GROOT") else "")
            prev = m; x += 1
        # one label per model group, centred
        centers = {}
        for (m, d), xv in zip(groups, xs):
            centers.setdefault(m, []).append(xv)
        SH = {"xgb": "XGB", "lgbm": "LGBM", "rf": "RF", "groot": "GROOT", "mlp": "MLP", "ft": "FT"}
        ax.set_xticks([np.mean(v) for v in centers.values()]); ax.set_xticklabels([SH[m] for m in centers])
        ax.set_title(DSN[ds]); ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("Robust detection rate (T2)")
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor=dcol[k], edgecolor="0.25", linewidth=0.3) for k in dcol],
               ["No defence", "RESA-AT", "PGD-AT", "GROOT"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, out, "fig_defence")


def fig_cd(df, out):
    """Average ranks of the five detectors over dataset-seed blocks under the edit-space grid search
    (higher robust detection = rank 1), with the Friedman test and pairwise Wilcoxon signed-rank tests
    (Holm-corrected) as post hoc procedure (Benavoli et al., 2016)."""
    from itertools import combinations
    from scipy.stats import friedmanchisquare, wilcoxon
    none = df[(df.defence.fillna("none") == "none") & (df.attack == "Grid-oracle")]
    piv = none.pivot_table(index=["dataset", "seed"], columns="model", values="robust_detect")[MOD].dropna()
    ranks = piv.rank(axis=1, ascending=False).mean()
    n = piv.shape[0]
    stat = friedmanchisquare(*[piv[m] for m in MOD])
    pairs = list(combinations(MOD, 2))
    raw = [wilcoxon(piv[a], piv[b]).pvalue for a, b in pairs]
    order = np.argsort(raw); adj = np.empty(len(raw)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, raw[i] * (len(raw) - k))); adj[i] = run
    sig = {(a, b): adj[i] < 0.05 for i, (a, b) in enumerate(pairs)}
    fig, ax = plt.subplots(figsize=(COL, 30 * MM))
    ax.set_xlim(5.3, 0.7); ax.set_ylim(-0.05, 1.0); ax.get_yaxis().set_visible(False)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    srt = ranks.sort_values()
    best = list(srt.index[: (len(srt) + 1) // 2]); worst = list(srt.index[(len(srt) + 1) // 2:])
    for i, m in enumerate(best):        # labels on the right
        y = 0.85 - 0.22 * i
        ax.plot([srt[m], srt[m]], [0, y], color="0.3", lw=0.5); ax.plot([srt[m], 1.0], [y, y], color="0.3", lw=0.5)
        ax.text(0.95, y, f"{MN[m]} ({srt[m]:.2f})", ha="left", va="center", fontsize=6.3)
    for i, m in enumerate(worst[::-1]):  # labels on the left
        y = 0.85 - 0.22 * i
        ax.plot([srt[m], srt[m]], [0, y], color="0.3", lw=0.5); ax.plot([srt[m], 5.0], [y, y], color="0.3", lw=0.5)
        ax.text(5.05, y, f"{MN[m]} ({srt[m]:.2f})", ha="right", va="center", fontsize=6.3)
    # bars join detectors whose pairwise difference is not significant (Holm-adjusted Wilcoxon)
    lst = list(srt.index); yb = 0.12; drawn = []
    for i in range(len(lst)):
        j = i
        while j + 1 < len(lst) and all(not sig.get((a, b), sig.get((b, a))) for a in lst[i:j + 2] for b in lst[i:j + 2] if a != b):
            j += 1
        if j > i and not any(i >= d0 and j <= d1 for d0, d1 in drawn):
            ax.plot([srt[lst[i]] - 0.03, srt[lst[j]] + 0.03], [yb, yb], color="k", lw=1.2); yb += 0.07; drawn.append((i, j))
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("Average rank (1 = highest robust detection)")
    save(fig, out, "fig_cd")
    return dict(ranks=ranks.round(3).to_dict(), n_blocks=int(n), chi2=float(stat.statistic), p=float(stat.pvalue),
                pairwise=[dict(a=a, b=b, p=float(raw[i]), p_holm=float(adj[i])) for i, (a, b) in enumerate(pairs)])


def main(csv, out):
    os.makedirs(out, exist_ok=True)
    style()
    df = pd.read_csv(csv)
    dss = [d for d in DSN if d in set(df.dataset)]
    fig_gap(df, out, dss)
    fig_budget(df, out, dss)
    fig_defence(df, out, dss)
    info = fig_cd(df, out)
    import json
    json.dump(info, open(os.path.join(out, "fig_cd.json"), "w"), indent=1)
    print("figures written to", out, info)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
