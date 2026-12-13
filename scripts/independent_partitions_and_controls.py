"""analysis of the new GPU runs (CPU only).

(stage `principal`, splits group / chrono / dedup): per partitioning scheme, seed and budget, ASR_R of the grid
search for every detector at tau = 0.5 and at validation-calibrated FPR targets of 1 %, 5 % and 10 % (threshold:
smallest t with mean(benign validation score >= t) <= alpha, ties counted together); family means (trees: XGBoost,
LightGBM, RF; deep: MLP, FT-Transformer), deep - trees difference, seed-level 95 % t interval, number of seeds with a
positive difference; achieved test FPR; clean metrics; chronological partitions: attack classes of the test
partition absent from training, and the family difference restricted to the classes seen in training.
(stage `defctl`): per dataset, seed, detector and variant (plain, EAT, DUP-AUG, RAND-AUG; same training sample),
thresholds at 1 %, 5 % and 10 % FPR fitted on the calibration partition; achieved test FPR, clean recall on the test
partition, and on the shared evaluation flows: success rate among detected flows and robust detection (fraction of
all evaluation flows detected before and after the grid search) at budgets 0.2 and 1; paired EAT - control
differences over seeds.
Usage: python scripts/independent_partitions_and_controls.py OUT_DIR RUNS_ROOT   (RUNS_ROOT holds the run outputs)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

MOD = ["xgb", "lgbm", "rf", "mlp", "ft"]
TREE, DEEP = ["xgb", "lgbm", "rf"], ["mlp", "ft"]
ALPHAS = (0.01, 0.05, 0.10)


def thr(p_benign, alpha):
    s = np.sort(np.asarray(p_benign, float))
    u = np.unique(s)
    frac = 1.0 - np.searchsorted(s, u, side="left") / len(s)     # fraction of benign scores >= u, ties counted together
    ok = np.where(frac <= alpha)[0]
    return float(u[ok[0]]) if len(ok) else float(s.max()) + 1e-9


def tci(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - h, d.mean() + h


def records(f):
    return [json.loads(l) for l in open(f)]


def principal(root):
    rows, clean, newcls = [], [], []
    for d in sorted(glob.glob(os.path.join(root, "*", "outputs", "*-*"))):
        name = os.path.basename(d)                     # e.g. cic2017-group
        if not os.path.exists(os.path.join(d, "results.jsonl")):
            continue
        recs = records(os.path.join(d, "results.jsonl"))
        info = {r["seed"]: r for r in recs if r.get("attack") == "split-info"}
        for r in recs:
            if r.get("attack") == "clean" and r.get("defence") == "none":
                clean.append(dict(split=name, seed=r["seed"], model=r["model"], auc=r["auc"], rec=r["rec"], f1=r["f1"]))
        for s in range(5):
            A = os.path.join(d, f"seed{s}", "arrays")
            if not os.path.exists(os.path.join(A, "principal_eval.npz")):
                continue
            pe = np.load(os.path.join(A, "principal_eval.npz"))
            cls = pe["cls"]
            seen = set(info[s]["classes_train"]) if s in info else set(cls)
            unseen = np.array([c not in seen for c in cls])
            if unseen.any():
                for c in sorted(set(cls[unseen])):
                    newcls.append(dict(split=name, seed=s, cls=c, n_eval=int((cls == c).sum())))
            th = {}
            for m in MOD:
                z = np.load(os.path.join(A, f"{m}_scores.npz"))
                th[m] = {"tau=0.5": 0.5}
                for a in ALPHAS:
                    t = thr(z["p_val"][z["y_val"] == 0], a)
                    th[m][f"{int(a * 100)}%"] = t
                    clean.append(dict(split=name, seed=s, model=m, op=f"{int(a * 100)}%",
                                      fpr_test=float((z["p_test"][z["y_test"] == 0] >= t).mean()),
                                      rec_test=float((z["p_test"][z["y_test"] == 1] >= t).mean())))
                clean.append(dict(split=name, seed=s, model=m, op="tau=0.5",
                                  fpr_test=float((z["p_test"][z["y_test"] == 0] >= 0.5).mean()),
                                  rec_test=float((z["p_test"][z["y_test"] == 1] >= 0.5).mean())))
            for e in (0.2, 0.5, 1.0, 2.0, 5.0):
                arr = {m: np.load(os.path.join(A, f"{m}_none_Grid-oracle_{e}.npz")) for m in MOD}
                for op in th["xgb"]:
                    for subset, mask in (("all", np.ones(len(cls), bool)), ("seen", ~unseen)):
                        if subset == "seen" and not unseen.any():
                            continue
                        r = dict(split=name, seed=s, eps=e, op=op, subset=subset)
                        for m in MOD:
                            t = th[m][op]
                            det = (arr[m]["p0"] >= t) & mask
                            succ = det & (arr[m]["pa"] < t) & arr[m]["ok"]
                            r[f"asr_{m}"] = float(succ.sum() / det.sum()) if det.sum() else np.nan
                            r[f"rd_{m}"] = float((det & (arr[m]["pa"] >= t)).sum() / mask.sum())
                        rows.append(r)
    d = pd.DataFrame(rows)
    d["asr_trees"] = d[[f"asr_{m}" for m in TREE]].mean(axis=1)
    d["asr_deep"] = d[[f"asr_{m}" for m in DEEP]].mean(axis=1)
    d["rd_trees"] = d[[f"rd_{m}" for m in TREE]].mean(axis=1)
    d["rd_deep"] = d[[f"rd_{m}" for m in DEEP]].mean(axis=1)
    d["diff"] = d.asr_deep - d.asr_trees
    summ = []
    for k, x in d.groupby(["split", "subset", "op", "eps"]):
        lo, hi = tci(x["diff"])
        summ.append(dict(zip(["split", "subset", "op", "eps"], k), n_seeds=len(x), asr_trees=x.asr_trees.mean(),
                         asr_deep=x.asr_deep.mean(), diff=x["diff"].mean(), ci_lo=lo, ci_hi=hi,
                         seeds_pos=int((x["diff"] > 0).sum()), seeds_neg=int((x["diff"] < 0).sum()),
                         rd_trees=x.rd_trees.mean(), rd_deep=x.rd_deep.mean()))
    return d, pd.DataFrame(summ), pd.DataFrame(clean), pd.DataFrame(newcls)


def defctl(root):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "*", "outputs", "*", "seed*", "arrays", "defctl_partitions.npz"))):
        A = os.path.dirname(f)
        name = os.path.basename(os.path.dirname(os.path.dirname(A)))
        s = int(os.path.basename(os.path.dirname(A))[4:])
        for m in MOD:
            for v in ("plain", "EAT", "DUP-AUG", "RAND-AUG"):
                z = np.load(os.path.join(A, f"{m}_{v}_ctl_scores.npz"))
                for a in ALPHAS:
                    t = thr(z["p_cal"][z["y_cal"] == 0], a)
                    r = dict(dataset=name, seed=s, model=m, variant=v, alpha=a,
                             fpr_test=float((z["p_test"][z["y_test"] == 0] >= t).mean()),
                             rec_test=float((z["p_test"][z["y_test"] == 1] >= t).mean()))
                    for e in (0.2, 1.0):
                        g = np.load(os.path.join(A, f"{m}_ctl-{v}_Grid-oracle_{e}_ctl.npz"))
                        det = g["p0"] >= t
                        succ = det & (g["pa"] < t) & g["ok"]
                        r[f"asr_{e}"] = float(succ.sum() / det.sum()) if det.sum() else np.nan
                        r[f"rd_{e}"] = float((det & (g["pa"] >= t)).mean())
                        r[f"recall_eval"] = float(det.mean())
                    rows.append(r)
    d = pd.DataFrame(rows)
    comp = []
    for (ds, m, a), x in d.groupby(["dataset", "model", "alpha"]):
        p = x.pivot(index="seed", columns="variant")
        for ctl in ("plain", "DUP-AUG", "RAND-AUG"):
            for met in ("asr_0.2", "asr_1.0", "rd_0.2", "rd_1.0", "fpr_test", "rec_test"):
                dd = (p[met]["EAT"] - p[met][ctl]).to_numpy()
                lo, hi = tci(dd)
                comp.append(dict(dataset=ds, model=m, alpha=a, control=ctl, metric=met, eat=p[met]["EAT"].mean(),
                                 ctl=p[met][ctl].mean(), diff=np.nanmean(dd), ci_lo=lo, ci_hi=hi,
                                 seeds_lower=int((dd < 0).sum()), seeds_higher=int((dd > 0).sum())))
    return d, pd.DataFrame(comp)


def partitions(root):
    """Partition sizes, cross-partition overlap and classes of the test partition absent from training, per split and
    seed; clean recall (tau = 0.5) of every detector on those classes."""
    part, rec = [], []
    for d in sorted(glob.glob(os.path.join(root, "*", "outputs", "*-*"))):
        name = os.path.basename(d)
        for r in records(os.path.join(d, "results.jsonl")):
            if r.get("attack") != "split-info":
                continue
            tr = set(r["classes_train"]); new = {c: n for c, n in r.get("classes_test", {}).items() if c not in tr}
            part.append(dict(split=name, seed=r["seed"], n_train=r["n_train"], n_val=r["n_val"], n_test=r["n_test"],
                             overlap_test_in_train=r["overlap_test_in_train"], overlap_val_in_train=r["overlap_val_in_train"],
                             test_classes_absent_from_training=json.dumps(new)))
            for m in MOD:
                f = os.path.join(d, f"seed{r['seed']}", "arrays", f"{m}_scores.npz")
                if not new or not os.path.exists(f):
                    continue
                z = np.load(f)
                for c in new:
                    k = z["cls_test"] == c
                    rec.append(dict(split=name, seed=r["seed"], model=m, cls=c, n_test=int(k.sum()),
                                    recall_tau05=float((z["p_test"][k] >= 0.5).mean()) if k.any() else np.nan))
    return pd.DataFrame(part), pd.DataFrame(rec)


def main(out, root):
    os.makedirs(out, exist_ok=True)
    d, s, c, n = principal(root)
    d.to_csv(os.path.join(out, "independent_per_seed.csv"), index=False)
    s.to_csv(os.path.join(out, "independent_summary.csv"), index=False)
    c.to_csv(os.path.join(out, "independent_clean.csv"), index=False)
    n.to_csv(os.path.join(out, "chrono_new_classes.csv"), index=False)
    p, r = partitions(root)
    p.to_csv(os.path.join(out, "independent_partitions.csv"), index=False)
    r.to_csv(os.path.join(out, "new_class_recall.csv"), index=False)
    d2, comp = defctl(root)
    d2.to_csv(os.path.join(out, "defctl_per_seed.csv"), index=False)
    comp.to_csv(os.path.join(out, "defctl_paired.csv"), index=False)
    print(s[s.subset == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
