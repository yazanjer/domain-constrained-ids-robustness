"""re-analyses of stored outputs (no new compute).

  achieved test FPR per detector and target (validation- and test-calibrated thresholds)
  Delta (Eq. 3) on one common subset per seed: the 100-flow MILP subset contains every attack's flows, so
        every T0 and T2 estimate is paired on identical records; paired n (flows detected before the attack)
        and seed-level Delta are reported, and the 14-of-15 count is rechecked
  family comparison on the intersection of flows detected by all five detectors (size, paired effect),
        and robust detection / clean recall on the full selected population

Usage: python scripts/operating_points.py OUT_DIR MERGED_ROOT
MERGED_ROOT/<dataset>/seed<k>/arrays holds the first-run and revision arrays of every seed (CIC-IoT2023 seed 0 from
r/ciciot-rev-probe, seeds 1-3 from r/ciciot-rev, seed 4 from r/ciciot-rev-s4).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from reanalysis import load, paired  # noqa: E402

MOD = ["xgb", "lgbm", "rf", "mlp", "ft"]
TREE, DEEP = ["xgb", "lgbm", "rf"], ["mlp", "ft"]
DS = ["cic2017", "unsw", "ciciot"]


def r1_2(out, eq_dir):
    op = pd.read_csv(os.path.join(eq_dir, "equal_fpr_operating_points.csv"))
    t = op.pivot_table(index=["dataset", "calibration", "alpha"], columns="model", values="fpr_test").reset_index()
    t.to_csv(os.path.join(out, "achieved_fpr.csv"), index=False)
    return t


def r1_5(out, arrays, root):
    rows = []
    for ds in DS:
        for s in range(5):
            f = os.path.join(root, ds, f"seed{s}", "arrays", "revision_subsets.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f)
            ism, iml = z["i_small"], z["i_milp"]
            pos_ml = np.searchsorted(ism, iml)          # MILP subset positions inside the 300-flow subset
            assert np.all(ism[pos_ml] == iml)
            for m in MOD:
                est = {}
                for att in ("rev-HSJ", "rev-MILP", "FGSM", "PGD", "Random-edit", "RESA", "Grid-oracle", "Transfer-RESA"):
                    eps = 0.5 if att in ("rev-HSJ", "rev-MILP", "FGSM", "PGD") else 0.2
                    k = (ds, s, m, "none", att, eps, "")
                    if k not in arrays:
                        continue
                    p0, pa, ok = arrays[k]
                    if att == "rev-HSJ":
                        sel = pos_ml                       # stored on the 300-flow subset
                    elif att == "rev-MILP":
                        sel = slice(None)                  # stored on the 100-flow subset
                    else:
                        sel = iml                          # stored on all 1,000 evaluation flows
                    p0, pa, ok = p0[sel], pa[sel], ok[sel]
                    est[att] = (p0, pa, ok)
                # all estimates refer to the same 100 records; detection before the attack is model-specific only
                base = None
                for att, (p0, pa, ok) in est.items():
                    if base is None:
                        base = p0 >= 0.5
                    elif not np.array_equal(base, p0 >= 0.5):
                        print("WARNING: clean detection differs", ds, s, m, att)
                nd = int(base.sum())
                asr = {a: float(((p0 >= 0.5) & (pa < 0.5)).sum() / max(nd, 1)) for a, (p0, pa, ok) in est.items()}
                asr_r = {a: float(((p0 >= 0.5) & (pa < 0.5) & ok).sum() / max(nd, 1)) for a, (p0, pa, ok) in est.items()}
                t0 = {a: asr[a] for a in ("rev-HSJ", "rev-MILP", "FGSM", "PGD") if a in est}
                t2 = {a: asr_r[a] for a in ("Random-edit", "RESA", "Grid-oracle", "Transfer-RESA") if a in est}
                a0, a2 = max(t0, key=t0.get), max(t2, key=t2.get)
                rows.append(dict(dataset=ds, seed=s, model=m, n_subset=len(iml), n_detected=nd, max_T0=t0[a0],
                                 argmax_T0=a0, max_T2_R=t2[a2], argmax_T2=a2, delta=t0[a0] - t2[a2]))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "delta_common_subset_per_seed.csv"), index=False)
    g = []
    for (ds, m), x in d.groupby(["dataset", "model"]):
        p = paired(x.delta.values)
        g.append(dict(dataset=ds, model=m, n_seeds=len(x), n_detected_min=int(x.n_detected.min()),
                      n_detected_max=int(x.n_detected.max()), delta_mean=x.delta.mean(), delta_sd=x.delta.std(ddof=1),
                      seeds_positive=int((x.delta > 0).sum()), **{k: v for k, v in p.items() if k in ("ci_lo", "ci_hi", "perm_p")}))
    g = pd.DataFrame(g)
    g.to_csv(os.path.join(out, "delta_common_subset_summary.csv"), index=False)
    return d, g


def r2_3(out, arrays, eps_list=(0.2, 1.0, 5.0)):
    """Default threshold 0.5, grid search. Per dataset, seed and budget: intersection of the flows detected by all
    five detectors; family means on the intersection; robust detection and clean recall on all evaluation flows."""
    rows = []
    for ds in DS:
        for s in range(5):
            for e in eps_list:
                att = "Grid-oracle" if e == 0.2 else "rev-Grid"
                ks = {m: (ds, s, m, "none", att, e, "") for m in MOD}
                if not all(k in arrays for k in ks.values()):
                    continue
                P0 = {m: arrays[k][0] for m, k in ks.items()}
                PA = {m: arrays[k][1] for m, k in ks.items()}
                OK = {m: arrays[k][2] for m, k in ks.items()}
                det = {m: P0[m] >= 0.5 for m in MOD}
                inter = np.logical_and.reduce([det[m] for m in MOD])
                succ = {m: det[m] & (PA[m] < 0.5) & OK[m] for m in MOD}
                rec = dict(dataset=ds, seed=s, eps=e, n_eval=len(inter), n_intersection=int(inter.sum()))
                for m in MOD:
                    rec[f"asr_own_{m}"] = float(succ[m].sum() / max(det[m].sum(), 1))
                    rec[f"asr_inter_{m}"] = float(succ[m][inter].mean()) if inter.any() else np.nan
                    rec[f"clean_recall_{m}"] = float(det[m].mean())
                    rec[f"robust_detect_{m}"] = float((det[m] & ~succ[m]).mean())   # detected before and after
                for k in ("asr_own", "asr_inter", "clean_recall", "robust_detect"):
                    rec[f"{k}_trees"] = float(np.mean([rec[f"{k}_{m}"] for m in TREE]))
                    rec[f"{k}_deep"] = float(np.mean([rec[f"{k}_{m}"] for m in DEEP]))
                    rec[f"{k}_diff"] = rec[f"{k}_deep"] - rec[f"{k}_trees"]
                rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "populations_per_seed.csv"), index=False)
    g = []
    for (ds, e), x in d.groupby(["dataset", "eps"]):
        r = dict(dataset=ds, eps=e, n_intersection_min=int(x.n_intersection.min()), n_intersection_max=int(x.n_intersection.max()))
        for k in ("asr_own", "asr_inter", "clean_recall", "robust_detect"):
            p = paired(x[f"{k}_diff"].values)
            r.update({f"{k}_trees": x[f"{k}_trees"].mean(), f"{k}_deep": x[f"{k}_deep"].mean(),
                      f"{k}_diff": x[f"{k}_diff"].mean(), f"{k}_ci_lo": p.get("ci_lo"), f"{k}_ci_hi": p.get("ci_hi")})
        g.append(r)
    g = pd.DataFrame(g)
    g.to_csv(os.path.join(out, "populations_summary.csv"), index=False)
    return d, g


def main(out, root):
    os.makedirs(out, exist_ok=True)
    _, arrays = load([root])
    t = r1_2(out, os.path.join(os.path.dirname(__file__), "..", "experiments", "aggregated", "equal_fpr"))
    print("achieved test FPR\n", t.round(4).to_string(index=False))
    d, g = r1_5(out, arrays, root)
    print("Delta on the common 100-flow subset\n", g.round(3).to_string(index=False))
    print("cells with positive mean Delta:", int((g.delta_mean > 0).sum()), "of", len(g))
    d, g = r2_3(out, arrays)
    print("populations\n", g.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
