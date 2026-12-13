"""Figures from the per-flow re-analysis.

Same journal style as scripts/make_figures.py (serif, muted print-safe palette, 300 dpi PNG + vector PDF,
88 mm / 180 mm). Bars and markers are means over five seeds; error bars are one SD.
Usage: python scripts/make_figures_extended.py RA_DIR OUT_DIR
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from make_figures import COL, FULL, MM, DSN, MOD, MN, C, style, save  # noqa: E402

MARK = {"xgb": "o", "lgbm": "s", "rf": "^", "mlp": "D", "ft": "v"}


def fig_gap(cs, out):
    """Feature-space evasion versus realisable success on the same class-stratified flows."""
    bars = [("rev-HSJ", "feat_asr", "HSJ (T0): evasion", "#BDBDBD", ""),
            ("rev-HSJ", "feat_asr_r", "HSJ (T0): checker-consistent", "#2F2F2F", ""),
            ("rev-MoEvA2", "feat_asr_r", "MoEvA2 (T1): checker-consistent", "#8C6D3F", "//"),
            ("rev-HSJ", "edit_asr_r", "Grid search (T2): success", "#3B5B8C", "")]
    g = cs[cs.edit_attack == "Grid-oracle"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 50 * MM), sharey=True)
    w = 0.2
    for ax, ds in zip(axes, DSN):
        x = np.arange(len(MOD))
        for j, (att, col, lab, c, h) in enumerate(bars):
            s = g[(g.dataset == ds) & (g.feature_attack == att)]
            per = s.groupby(["model", "seed"])[col].mean().groupby("model")
            m, sd = per.mean().reindex(MOD), per.std(ddof=1).reindex(MOD)
            ax.bar(x + (j - 1.5) * w, m, w, yerr=sd, color=c, hatch=h, edgecolor="#2F2F2F", linewidth=0.3,
                   error_kw=dict(lw=0.5, capsize=1.2), label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([MN[m] for m in MOD], rotation=30, ha="right")
        ax.set_title(DSN[ds])
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Success rate (conditional on detection)")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.88))
    fig.legend(h, l, loc="upper center", ncol=4, handlelength=1.2, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig_gap")


def fig_budget(arr, feas, out):
    """Conditional realisable success of RESA versus overhead budget, with the fraction of flows that admit a traffic
    edit (padding, packets, timing; zero-overhead TTL edits excluded) within the budget."""
    a = arr[(arr.defence == "none") & (arr.attack == "A3-RESA") & (arr.tag == "_A3")]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 52 * MM), sharey=True)
    for ax, ds in zip(axes, DSN):
        for m in MOD:
            s = a[(a.dataset == ds) & (a.model == m)].groupby("eps").asr_r
            mu, sd = s.mean(), s.std(ddof=1)
            ax.errorbar(mu.index, mu.values, yerr=sd.values, color=C[m], marker=MARK[m], ms=2.8, lw=0.9,
                        elinewidth=0.5, capsize=1.2, label=MN[m])
        # feasibility among the flows detected before the attack (the denominator of ASR_R), averaged
        # over detectors; on CIC-IoT2023 every evaluation flow admits a delay edit, so the fraction is 1 on any subset
        fd = os.path.join(os.path.dirname(__file__), "..", "experiments", "aggregated", "data_record", "feasibility_summary.csv")
        fdd = pd.read_csv(fd) if os.path.exists(fd) else None
        if fdd is not None and ds in set(fdd.dataset):
            fz = fdd[fdd.dataset == ds].groupby("eps").feasible_detected.mean()
        else:
            fz = feas[feas.dataset == ds].groupby("eps").traffic_edit_feasible.mean()
        ax.plot(fz.index, fz.values, color="#2F2F2F", ls="--", lw=0.8,
                label="Detected flows with a feasible traffic edit (TTL edits excluded)")
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5])
        ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
        ax.set_xlabel(r"Overhead budget $\epsilon_{\mathrm{oh}}$")
        ax.set_title(DSN[ds])
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel(r"ASR$_R$ of RESA")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.86))
    fig.legend(h, l, loc="upper center", ncol=6, handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig_budget")


def fig_defence(arr, out):
    """Grid-search ASR_R at eps_oh = 0.2 per detector without defence and with each defence."""
    a = arr[(arr.attack == "Grid-oracle") & np.isclose(arr.eps, 0.2) & (arr.tag == "")]
    combos = [("none", "No defence", "#BDBDBD", ""), ("PGD-AT", "PGD-AT", "#9C4A3E", "//"),
              ("RESA-AT", "EAT", "#3B5B8C", ""), ("GROOT", "GROOT", "#8C6D3F", "xx")]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 48 * MM), sharey=True)
    w = 0.2
    for ax, ds in zip(axes, DSN):
        x = np.arange(len(MOD))
        for j, (de, lab, c, h) in enumerate(combos):
            mu, sd = [], []
            for m in MOD:
                mm = "groot" if de == "GROOT" else m
                s = a[(a.dataset == ds) & (a.model == mm) & (a.defence == de)].asr_r
                ok = (de != "GROOT" or m == "rf") and (de != "PGD-AT" or m in ("mlp", "ft"))
                mu.append(s.mean() if ok and len(s) else np.nan)
                sd.append(s.std(ddof=1) if ok and len(s) > 1 else np.nan)
            ax.bar(x + (j - 1.5) * w, mu, w, yerr=sd, color=c, hatch=h, edgecolor="#2F2F2F", linewidth=0.3,
                   error_kw=dict(lw=0.5, capsize=1.2), label=lab)
            for k, v in enumerate(mu):          # mark combinations that were not evaluated
                if np.isnan(v):
                    ax.text(x[k] + (j - 1.5) * w, 0.01, "n/a", rotation=90, ha="center", va="bottom", fontsize=4.5,
                            color="#6E6E6E")
        ax.set_xticks(x)
        ax.set_xticklabels([MN[m] for m in MOD], rotation=30, ha="right")
        ax.set_title(DSN[ds])
    axes[0].set_ylabel(r"Grid-search ASR$_R$ ($\epsilon_{\mathrm{oh}}=0.2$)")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.88))
    fig.legend(h, l, loc="upper center", ncol=4, handlelength=1.2, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig_defence")


def main(ra, out):
    style()
    os.makedirs(out, exist_ok=True)
    arr = pd.read_csv(os.path.join(ra, "metrics_from_arrays.csv"))
    arr["tag"] = arr.tag.fillna("")
    fig_gap(pd.read_csv(os.path.join(ra, "common_subset_extended_stratified.csv")), out)
    fig_budget(arr, pd.read_csv(os.path.join(ra, "records", "feasibility_per_seed.csv")), out)
    fig_defence(arr, out)
    print("figures written to", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
