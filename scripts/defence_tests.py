"""Paired tests for the defences .
Grid-search ASR_R at eps_oh = 0.2, per seed, defended versus undefended detector (GROOT versus the undefended RF).
Seed-level paired t test; Holm correction over all comparisons; also the mean accuracy cost.
Input: experiments/aggregated/reanalysis_extended/metrics_from_arrays.csv and the clean rows of the run summary.
Output: experiments/aggregated/additional_runs/defence_tests.csv"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
RA = "experiments/aggregated/reanalysis_extended"
OUT = "experiments/aggregated/additional_runs/defence_tests.csv"

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj

def main(allres):
    arr = pd.read_csv(os.path.join(RA, "metrics_from_arrays.csv"))
    a = arr[(arr.tag.fillna("") == "") & (arr.attack == "Grid-oracle") & np.isclose(arr.eps, 0.2)].copy()
    a["defence"] = a.defence.fillna("none")
    cl = pd.read_csv(allres); cl = cl[cl.attack == "clean"].copy(); cl["defence"] = cl.defence.fillna("none")
    pairs = [(m, "RESA-AT", m, "none") for m in ("xgb", "lgbm", "rf", "mlp", "ft")] + \
            [(m, "PGD-AT", m, "none") for m in ("mlp", "ft")] + [("groot", "GROOT", "rf", "none")]
    rows = []
    for ds in sorted(a.dataset.unique()):
        for md, dd, mb, db in pairs:
            x = a[(a.dataset == ds) & (a.model == md) & (a.defence == dd)].set_index("seed").asr_r
            y = a[(a.dataset == ds) & (a.model == mb) & (a.defence == db)].set_index("seed").asr_r
            s = sorted(set(x.index) & set(y.index))
            if len(s) < 2:
                continue
            d = (x.loc[s] - y.loc[s]).values
            p = stats.ttest_1samp(d, 0).pvalue if d.std(ddof=1) > 0 else (1.0 if d.mean() == 0 else 0.0)
            ca = cl[(cl.dataset == ds) & (cl.model == md) & (cl.defence == dd)].set_index("seed").acc
            cb = cl[(cl.dataset == ds) & (cl.model == mb) & (cl.defence == db)].set_index("seed").acc
            sc = sorted(set(ca.index) & set(cb.index))
            dacc = (ca.loc[sc] - cb.loc[sc]).values
            rows.append(dict(dataset=ds, defended=md, defence=dd, baseline=mb, n=len(s), asr_r_def=x.loc[s].mean(),
                             asr_r_base=y.loc[s].mean(), mean_diff=d.mean(), sd_diff=d.std(ddof=1),
                             seeds_lower=int((d < 0).sum()), seeds_higher=int((d > 0).sum()), t_p=p,
                             acc_cost_mean=-dacc.mean() if len(dacc) else np.nan, acc_cost_worst=-dacc.min() if len(dacc) else np.nan))
    r = pd.DataFrame(rows)
    r["t_p_holm"] = holm(r.t_p.fillna(1).values)
    r.to_csv(OUT, index=False)
    print(r.round(4).to_string())

if __name__ == "__main__":
    main(sys.argv[1])
