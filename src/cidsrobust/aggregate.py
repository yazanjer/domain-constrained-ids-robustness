"""Aggregate results.jsonl files into tables, statistics and figures.

python -m cidsrobust.aggregate --results outputs --out manuscript/generated

Statistics (all paired over dataset x seed blocks):
  * mean +/- SD over seeds; bootstrap 95 % CIs over evaluation flows (per seed, pooled);
  * Wilcoxon signed-rank tests with Holm correction;
  * Friedman test + Nemenyi post hoc across the five detectors (critical-difference diagram);
  * Cliff's delta effect sizes.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

TREE = ["xgb", "lgbm", "rf"]
DEEP = ["mlp", "ft"]
MODELS = TREE + DEEP
NAMES = {"xgb": "XGBoost", "lgbm": "LightGBM", "rf": "Random forest", "mlp": "MLP", "ft": "FT-Transformer",
         "groot": "GROOT", "surrogate": "Surrogate"}
DSN = {"cic2017": "CIC-IDS2017", "unsw": "UNSW-NB15", "ciciot": "CIC-IoT2023"}


def load(results_dir):
    rows = []
    for f in glob.glob(os.path.join(results_dir, "**", "results.jsonl"), recursive=True):
        with open(f) as fh:
            rows += [json.loads(l) for l in fh if l.strip()]
    df = pd.DataFrame(rows)
    # keep the last record of duplicated (dataset, seed, model, defence, attack, eps) keys (reruns)
    key = ["dataset", "seed", "model", "defence", "attack", "eps"]
    for k in key:
        if k not in df:
            df[k] = np.nan
    return df.drop_duplicates(subset=key, keep="last")


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def wilcoxon(a, b):
    from scipy.stats import wilcoxon as w
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3 or np.allclose(a[ok], b[ok]):
        return np.nan
    return float(w(a[ok], b[ok], zero_method="zsplit").pvalue)


def ms(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "--"
    return f"{x.mean():.3f} $\\pm$ {x.std(ddof=1) if len(x) > 1 else 0:.3f}"


def table_clean(df):
    c = df[(df.attack == "clean")]
    out = []
    for (ds, m, dfc), g in c.groupby(["dataset", "model", "defence"]):
        out.append(dict(dataset=ds, model=m, defence=dfc, n_seeds=len(g), acc=ms(g.acc), f1=ms(g.f1), auc=ms(g.auc)))
    return pd.DataFrame(out)


def table_attacks(df, defence="none", metric="robust_detect"):
    a = df[(df.defence == defence) & ~df.attack.isin(["clean", "calibration"]) & ~df.attack.str.startswith(("A1", "A2", "A3", "A4"))]
    piv = a.groupby(["dataset", "model", "attack"])[metric].agg(["mean", "std", "count"]).reset_index()
    return piv


def family_test(df, attack, metric="robust_detect", defence="none"):
    """Tree vs deep: block = (dataset, seed); value = family mean of the metric."""
    a = df[(df.attack == attack) & (df.defence == defence) & df.model.isin(MODELS)]
    blocks = a.groupby(["dataset", "seed"])
    t, d = [], []
    for _, g in blocks:
        gt, gd = g[g.model.isin(TREE)][metric], g[g.model.isin(DEEP)][metric]
        if len(gt) and len(gd):
            t.append(gt.mean()); d.append(gd.mean())
    return dict(attack=attack, n_blocks=len(t), tree=np.mean(t) if t else np.nan, deep=np.mean(d) if d else np.nan,
                p=wilcoxon(t, d), cliffs=cliffs_delta(t, d) if t else np.nan)


def friedman(df, attack, metric="robust_detect", defence="none"):
    from scipy.stats import friedmanchisquare
    a = df[(df.attack == attack) & (df.defence == defence) & df.model.isin(MODELS)]
    piv = a.pivot_table(index=["dataset", "seed"], columns="model", values=metric).dropna()
    piv = piv[[m for m in MODELS if m in piv]]
    if len(piv) < 3 or piv.shape[1] < 3:
        return None, piv
    stat = friedmanchisquare(*[piv[c] for c in piv.columns])
    return stat, piv


def cd_diagram(piv, path, title=""):
    """Critical-difference diagram (Nemenyi, alpha = 0.05); higher metric = better (rank 1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import studentized_range
    ranks = piv.rank(axis=1, ascending=False).mean()
    k, n = piv.shape[1], piv.shape[0]
    q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    style()
    fig, ax = plt.subplots(figsize=(3.4, 1.4))
    ax.set_xlim(1, k); ax.set_ylim(0, 1); ax.invert_xaxis(); ax.get_yaxis().set_visible(False)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    order = ranks.sort_values()
    for i, (m, r) in enumerate(order.items()):
        y = 0.85 - 0.14 * i
        ax.plot([r, r], [0, y], color="0.3", lw=0.6)
        ax.text(r, y + 0.02, f"{NAMES.get(m, m)} ({r:.2f})", ha="center", fontsize=6.5)
    ax.plot([1, 1 + cd], [0.97, 0.97], color="k", lw=1.0)
    ax.text(1 + cd / 2, 0.99, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xlabel("Average rank", fontsize=7)
    if title:
        ax.set_title(title, fontsize=7)
    save(fig, path)
    return ranks, cd


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 7, "axes.linewidth": 0.6, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "pdf.fonttype": 42})


PALETTE = ["#4C72B0", "#8C8C8C", "#C44E52", "#55A868", "#8172B2", "#CCB974"]


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=300)
    import matplotlib.pyplot as plt
    plt.close(fig)


def bootstrap_ci(results_dir, ds, model, defence, attack, eps, B=2000, seed=0):
    """Robust detection rate with a 95 % bootstrap CI pooled over seeds (flows resampled within seed)."""
    rng = np.random.default_rng(seed)
    files = glob.glob(os.path.join(results_dir, "**", ds, "seed*", "arrays", f"{model}_{defence}_{attack}_{eps}.npz"), recursive=True)
    vals = [(np.load(f)["pa"] >= 0.5).astype(float) for f in files]
    if not vals:
        return np.nan, np.nan, np.nan
    point = np.mean([v.mean() for v in vals])
    bs = [np.mean([v[rng.integers(0, len(v), len(v))].mean() for v in vals]) for _ in range(B)]
    return point, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs")
    ap.add_argument("--out", default="manuscript/generated")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load(a.results)
    df.to_csv(os.path.join(a.out, "all_results.csv"), index=False)
    table_clean(df).to_csv(os.path.join(a.out, "clean.csv"), index=False)
    table_attacks(df).to_csv(os.path.join(a.out, "attacks_none.csv"), index=False)
    table_attacks(df, metric="real_asr").to_csv(os.path.join(a.out, "attacks_none_realasr.csv"), index=False)
    tests = [family_test(df, at) for at in ["PGD", "Transfer-PGD", "HSJ", "MoEvA2", "RESA", "Grid-oracle", "Transfer-RESA"]]
    pd.DataFrame(tests).to_csv(os.path.join(a.out, "tree_vs_deep.csv"), index=False)
    for at in ["Grid-oracle", "RESA"]:
        stat, piv = friedman(df, at)
        if stat is not None:
            ranks, cd = cd_diagram(piv, os.path.join(a.out, f"cd_{at}"), f"{at}: robust detection")
            json.dump(dict(stat=float(stat.statistic), p=float(stat.pvalue), ranks=ranks.to_dict(), cd=cd, n_blocks=len(piv)),
                      open(os.path.join(a.out, f"friedman_{at}.json"), "w"), indent=1)
    print(open(os.path.join(a.out, "tree_vs_deep.csv")).read())


if __name__ == "__main__":
    main()
