"""Equal-false-positive-rate analysis .

For every dataset, seed and undefended detector, the threshold tau_m(alpha) is the smallest score threshold whose
false-positive rate on the benign validation flows does not exceed alpha. Grid-search success is then recomputed
exactly from the stored per-flow scores: the grid search returns the minimum score over the projected grid, so a
flow is a success at threshold t iff p0 >= t and pa < t (and the output passes the checker). RESA and random edits
stop at the first evasion at tau = 0.5 and are therefore not re-thresholded.

Usage: python scripts/equal_fpr.py OUT_DIR SCORES_ROOT FIRSTRUN_ROOT REV_ROOT [REV_ROOT ...]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from reanalysis import paired, holm, TREE, DEEP  # noqa: E402

ALPHAS = [0.01, 0.05, 0.10]
MOD = TREE + DEEP


def threshold(benign, alpha):
    """Smallest t with mean(benign >= t) <= alpha (ties handled exactly)."""
    v = np.sort(np.unique(benign))
    fpr = np.array([np.mean(benign >= t) for t in v]) if len(v) < 5000 else None
    if fpr is None:
        b = np.sort(benign)
        n = len(b)
        # mean(benign >= t) for t = v[i] equals (n - searchsorted(b, v[i], 'left')) / n
        fpr = (n - np.searchsorted(b, v, "left")) / n
    ok = np.where(fpr <= alpha)[0]
    return float(v[ok[0]]) if len(ok) else float(np.nextafter(v[-1], np.inf))


def find_arrays(roots, ds, seed, model, attack, eps):
    for r in roots:
        for pat in (f"{model}_none_{attack}_{eps}.npz", f"{model}_none_{attack}_{eps}_rev.npz"):
            f = os.path.join(r, ds, f"seed{seed}", "arrays", pat)
            if os.path.exists(f):
                d = np.load(f)
                return d["p0"], d["pa"], d["ok"]
    return None


def main(out, scores_root, roots):
    os.makedirs(out, exist_ok=True)
    rows, flows = [], {}
    budgets = [("Grid-oracle", 0.2), ("rev-Grid", 0.5), ("rev-Grid", 1.0), ("rev-Grid", 2.0), ("rev-Grid", 5.0)]
    for f in sorted(glob.glob(os.path.join(scores_root, "*", "seed*", "arrays", "*_scores.npz"))):
        p = f.split(os.sep)
        ds, seed, m = p[-4], int(p[-3][4:]), os.path.basename(f).split("_")[0]
        s = np.load(f)
        bval = s["p_val"][s["y_val"] == 0]
        bte, mte = s["p_test"][s["y_test"] == 0], s["p_test"][s["y_test"] == 1]
        for calib, alpha in [("default", None)] + [("val", a) for a in ALPHAS] + [("test", a) for a in ALPHAS]:
            t = 0.5 if alpha is None else threshold(bval if calib == "val" else bte, alpha)
            base = dict(dataset=ds, seed=seed, model=m, calibration=calib, alpha="default" if alpha is None else alpha, threshold=t,
                        fpr_val=float(np.mean(bval >= t)), fpr_test=float(np.mean(bte >= t)),
                        recall_test=float(np.mean(mte >= t)))
            for att, eps in budgets:
                a = find_arrays(roots, ds, seed, m, att, eps)
                if a is None:
                    continue
                p0, pa, ok = a
                det0 = p0 >= t
                succ = det0 & (pa < t) & ok
                nd = max(int(det0.sum()), 1)
                rows.append(dict(base, attack=att, eps=eps, recall_eval=float(det0.mean()),
                                 asr_r=float(succ.sum() / nd), rd=float((det0 & ~(pa < t)).mean())))
                flows[(ds, seed, m, calib, base["alpha"], eps)] = (det0, succ.astype(float))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "equal_fpr_per_seed.csv"), index=False)

    # family comparison per dataset, budget and operating point
    fam, rng = [], np.random.default_rng(12345)
    for (calib, ds, alpha, eps), g in df.groupby(["calibration", "dataset", "alpha", "eps"]):
        piv = g.pivot_table(index="seed", columns="model", values="asr_r")
        if not set(MOD) <= set(piv.columns):
            continue
        tree, deep = piv[TREE].mean(axis=1), piv[DEEP].mean(axis=1)
        fp = g.pivot_table(index="seed", columns="model", values="fpr_test")
        r = dict(calibration=calib, dataset=ds, alpha=alpha, eps=eps, tree_asr_r=tree.mean(), deep_asr_r=deep.mean(),
                 tree_fpr_test=fp[TREE].mean(axis=1).mean(), deep_fpr_test=fp[DEEP].mean(axis=1).mean(),
                 **paired((deep - tree).values))
        # flow level: flows detected by all five detectors at their thresholds, stratified sign-flip permutation
        ds_d = []
        for seed in piv.index:
            det = [flows[(ds, seed, m, calib, alpha, eps)][0] for m in MOD]
            sc = {m: flows[(ds, seed, m, calib, alpha, eps)][1] for m in MOD}
            common = np.logical_and.reduce(det)
            ds_d.append((np.mean([sc[m] for m in DEEP], 0) - np.mean([sc[m] for m in TREE], 0))[common])
        obs = np.mean([v.mean() for v in ds_d])
        null = sum((rng.choice([-1.0, 1.0], (10000, len(v))) * v).mean(1) for v in ds_d) / len(ds_d)
        r.update(flow_mean=float(obs), flow_perm_p=float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / 10001),
                 flow_n=int(sum(len(v) for v in ds_d)), seeds_deep_worse=int(sum(v.mean() > 0 for v in ds_d)))
        fam.append(r)
    fam = pd.DataFrame(fam)
    # Holm families (pre-specified): one family per dataset and calibration, i.e. 3 FPR targets x 5 budgets = 15 tests
    # for the equal-FPR analyses (validation-calibrated: primary; test-calibrated: sensitivity) and 5 budgets for the
    # default threshold (secondary); separately for the seed-level t test and the flow-level permutation test
    fam["t_p_holm"] = np.nan
    fam["flow_perm_p_holm"] = np.nan
    for _, idx in fam.groupby(["calibration", "dataset"]).groups.items():
        fam.loc[idx, "t_p_holm"] = holm(fam.loc[idx, "t_p"].values)
        fam.loc[idx, "flow_perm_p_holm"] = holm(fam.loc[idx, "flow_perm_p"].values)
    fam.to_csv(os.path.join(out, "equal_fpr_family.csv"), index=False)
    summ = df[df.attack.isin(["Grid-oracle", "rev-Grid"])].groupby(["calibration", "dataset", "model", "alpha"]).agg(
        threshold=("threshold", "mean"), fpr_test=("fpr_test", "mean"), recall_test=("recall_test", "mean")).reset_index()
    summ.to_csv(os.path.join(out, "equal_fpr_operating_points.csv"), index=False)
    json.dump(dict(alphas=ALPHAS, n_rows=len(df), n_family=len(fam)), open(os.path.join(out, "summary.json"), "w"))
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
