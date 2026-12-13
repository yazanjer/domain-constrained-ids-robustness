"""Re-analysis on identical flows.

All quantities use the class-stratified subsets of the revision stage (indices in revision_subsets.npz):
  * Delta per detector, dataset and seed: max feature-space ASR over the T0 attacks evaluated on the subset
    (revision HSJ, revision MILP for XGBoost/RF; FGSM and PGD of the neural detectors indexed to the subset)
    minus max ASR_R over the T2 attacks at eps_oh = 0.2 (random edits, RESA, grid search, transferred RESA)
    indexed to the same flows (the 300-flow subset; MILP uses its 100-flow subset).
  * Kendall's tau per dataset between the detector rankings by mean max-T0 ASR and by mean grid-search ASR_R on the
    same 300 flows.
  * Checker pass fraction among successful feature-space evasions (realisable_given_success) per attack.
Usage: python scripts/additional_analysis.py OUT_DIR ROOT [ROOT ...]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(__file__))
from reanalysis import load, metrics, revision_common_subset  # noqa: E402
import glob  # noqa: E402

MOD = ["xgb", "lgbm", "rf", "mlp", "ft"]


def subsets(roots):
    out = {}
    for r in roots:
        for f in glob.glob(os.path.join(r, "*", "seed*", "arrays", "revision_subsets.npz")):
            p = f.split(os.sep)
            d = np.load(f)
            out[(p[-4], int(p[-3][4:]))] = (d["i_small"], d["i_milp"])
    return out


def main(out, roots):
    os.makedirs(out, exist_ok=True)
    _, arrays = load(roots)
    sub = subsets(roots)
    rows = []
    for (ds, seed), (ism, iml) in sorted(sub.items()):
        for m in MOD:
            t0 = {}
            for att, idx in (("rev-HSJ", None), ("rev-MILP", None), ("FGSM", ism), ("PGD", ism)):
                k = (ds, seed, m, "none", att, 0.5, "")
                if k in arrays:
                    p0, pa, ok = arrays[k]
                    if idx is not None:
                        p0, pa, ok = p0[idx], pa[idx], ok[idx]
                    t0[att] = metrics(p0, pa, ok)["asr"]
            t2 = {}
            for att in ("Random-edit", "RESA", "Grid-oracle", "Transfer-RESA"):
                k = (ds, seed, m, "none", att, 0.2, "")
                if k in arrays:
                    p0, pa, ok = arrays[k]
                    t2[att] = metrics(p0[ism], pa[ism], ok[ism])["asr_r"]
            if not t0 or not t2:
                continue
            a0 = max(t0, key=t0.get)
            a2 = max(t2, key=t2.get)
            rows.append(dict(dataset=ds, seed=seed, model=m, max_T0_asr=t0[a0], argmax_T0=a0, max_T2_asr_r=t2[a2],
                             argmax_T2=a2, grid_asr_r=t2.get("Grid-oracle", np.nan), delta=t0[a0] - t2[a2],
                             T0_attacks=",".join(sorted(t0))))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "delta_stratified_per_seed.csv"), index=False)
    agg = d.groupby(["dataset", "model"]).agg(delta_mean=("delta", "mean"), delta_sd=("delta", "std"),
                                              max_T0_asr=("max_T0_asr", "mean"), max_T2_asr_r=("max_T2_asr_r", "mean"),
                                              grid_asr_r=("grid_asr_r", "mean"), n_seeds=("seed", "nunique")).reset_index()
    agg.to_csv(os.path.join(out, "delta_stratified_summary.csv"), index=False)

    kt = []
    for ds, g in agg.groupby("dataset"):
        g = g.set_index("model").loc[MOD]
        t = kendalltau(g.max_T0_asr, g.grid_asr_r)
        kt.append(dict(dataset=ds, kendall_tau=t.statistic, p_value=t.pvalue, n_detectors=len(g),
                       rank_T0=",".join(g.max_T0_asr.sort_values(ascending=False).index),
                       rank_T2=",".join(g.grid_asr_r.sort_values(ascending=False).index)))
    kt = pd.DataFrame(kt)
    kt.to_csv(os.path.join(out, "kendall_tau.csv"), index=False)

    cs = revision_common_subset(arrays, roots)
    cs = cs[cs.edit_attack == "Grid-oracle"]
    pf = cs.groupby(["dataset", "feature_attack", "model"]).agg(
        pass_fraction=("feat_realisable_given_success", "mean"), asr=("feat_asr", "mean"),
        asr_r=("feat_asr_r", "mean")).reset_index()
    pf.to_csv(os.path.join(out, "pass_fraction.csv"), index=False)

    print(agg.round(3).to_string(index=False))
    print(kt.round(3).to_string(index=False))
    print(pf.groupby(["feature_attack", "dataset"]).pass_fraction.agg(["min", "max"]).round(3).to_string())
    print("Delta positive cells:", int((agg.delta_mean > 0).sum()), "of", len(agg),
          "range", round(agg.delta_mean.min(), 3), round(agg.delta_mean.max(), 3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
