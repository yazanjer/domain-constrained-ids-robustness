"""Re-analysis, computed only from stored per-flow arrays.

Usage: python scripts/reanalysis.py OUT_DIR ROOT [ROOT ...]
  ROOT is an `outputs/` directory holding <dataset>/seed<k>/arrays/*.npz (first run and/or revision branches).
  all_results.csv from experiments/aggregated/three_datasets is read for threat labels and MILP status.

Definitions (per attack run, on the n evaluation flows):
  clean        = mean(p0 >= 0.5)                       detection before the attack
  rd_detected  = mean(p0 >= 0.5 and pa >= 0.5)         detected before and after (RD)
  asr          = #(detected before, missed after) / #(detected before)
  asr_r        = #(... and realisable) / #(detected before)  conditional realisable success rate (primary)
Families: tree = {xgb, lgbm, rf}; deep = {mlp, ft}. Family score per seed = unweighted mean over its detectors.
Per-dataset paired comparison over the 5 seeds: mean difference (deep - tree), 95 % t interval, paired t test,
exact sign-flip permutation test (32 assignments), exact Wilcoxon signed-rank, paired effect size d_z = mean/SD.
Holm correction across the datasets x attacks of each table. Pooled 15-block test kept as secondary.
"""
import glob
import itertools
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

TREE, DEEP = ["xgb", "lgbm", "rf"], ["mlp", "ft"]
PAT = re.compile(r"^(?P<model>[a-z]+)_(?P<defence>none|PGD-AT|RESA-AT|GROOT)_(?P<attack>.+)_(?P<eps>[0-9.]+)(?P<tag>_A\d+|_rev)?\.npz$")
T0 = ["FGSM", "PGD", "HSJ", "MILP", "Transfer-PGD", "rev-HSJ", "rev-MILP"]
T2_02 = ["RESA", "Grid-oracle", "Random-edit", "Transfer-RESA"]


def metrics(p0, pa, ok):
    det0 = p0 >= 0.5
    succ = det0 & (pa < 0.5)
    nd = max(int(det0.sum()), 1)
    return dict(n=len(p0), clean=float(det0.mean()), robust_any=float((pa >= 0.5).mean()),
                rd_detected=float((det0 & (pa >= 0.5)).mean()), asr=float(succ.sum() / nd),
                asr_r=float((succ & ok).sum() / nd),
                realisable_given_success=float(ok[succ].mean()) if succ.any() else np.nan)


def load(roots):
    rows, arrays = [], {}
    for root in roots:
        for f in sorted(glob.glob(os.path.join(root, "*", "seed*", "arrays", "*.npz"))):
            parts = f.split(os.sep)
            ds, seed = parts[-4], int(parts[-3].replace("seed", ""))
            m = PAT.match(os.path.basename(f))
            if not m:
                continue
            d = np.load(f)
            tag = "" if m["tag"] in (None, "_rev") else m["tag"]  # revision arrays: attack prefix rev- identifies them
            key = (ds, seed, m["model"], m["defence"], m["attack"], float(m["eps"]), tag)
            arrays[key] = (d["p0"], d["pa"], d["ok"])
            rows.append(dict(dataset=ds, seed=seed, model=m["model"], defence=m["defence"], attack=m["attack"],
                             eps=float(m["eps"]), tag=tag, source=os.path.abspath(root),
                             **metrics(*arrays[key])))
    return pd.DataFrame(rows), arrays


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = [i for i in np.argsort(p) if not np.isnan(p[i])]
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - r) * p[i]))
        out[i] = run
    return out


def paired(diff):
    d = np.asarray(diff, float)
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1) if n > 1 else np.nan
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
    t_p = stats.ttest_1samp(d, 0).pvalue if n > 1 and sd > 0 else (1.0 if n > 1 else np.nan)
    flips = np.array(list(itertools.product([-1, 1], repeat=n)))
    perm = np.abs((flips * d).mean(axis=1))
    perm_p = float((perm >= abs(mean) - 1e-12).mean())
    nz = d[d != 0]
    w_p = stats.wilcoxon(nz, method="exact").pvalue if len(nz) > 0 else 1.0
    return dict(n=n, mean_diff=mean, sd_diff=sd, ci_lo=mean - half, ci_hi=mean + half, t_p=t_p, perm_p=perm_p,
                wilcoxon_p=w_p, d_z=mean / sd if sd and sd > 0 else np.nan,
                n_positive=int((d > 0).sum()), n_negative=int((d < 0).sum()))


def rank_biserial(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    r = stats.rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return (wp - wm) / (wp + wm) if wp + wm > 0 else np.nan


def family_table(df, attacks, eps, metric):
    rows, pooled = [], {}
    for att in attacks:
        for ds in sorted(df.dataset.unique()):
            s = df[(df.dataset == ds) & (df.defence == "none") & (df.attack == att) & np.isclose(df.eps, eps) & (df.tag == "")]
            if s.empty:
                continue
            piv = s.pivot_table(index="seed", columns="model", values=metric)
            if not set(TREE + DEEP) <= set(piv.columns):
                continue
            piv = piv.dropna(subset=TREE + DEEP)
            tree, deep = piv[TREE].mean(axis=1), piv[DEEP].mean(axis=1)
            cl = s.pivot_table(index="seed", columns="model", values="clean").loc[piv.index]
            r = dict(attack=att, eps=eps, metric=metric, dataset=ds, tree_mean=tree.mean(), deep_mean=deep.mean(),
                     tree_clean=cl[TREE].mean(axis=1).mean(), deep_clean=cl[DEEP].mean(axis=1).mean(),
                     **paired((deep - tree).values))
            rows.append(r)
            pooled.setdefault(att, []).extend((deep - tree).values.tolist())
    t = pd.DataFrame(rows)
    if not t.empty:
        t["perm_p_holm"] = holm(t.perm_p.values)
        t["t_p_holm"] = holm(t.t_p.values)
    pool = []
    for att, d in pooled.items():
        d = np.asarray(d)
        nz = d[d != 0]
        pool.append(dict(attack=att, eps=eps, metric=metric, n_blocks=len(d), mean_diff=d.mean(),
                         wilcoxon_p=stats.wilcoxon(nz).pvalue if len(nz) else 1.0,
                         rank_biserial_paired=rank_biserial(d),
                         note="secondary; inference restricted to these three datasets"))
    return t, pd.DataFrame(pool)


def delta_table(df):
    """Delta = max_{T0} ASR - max_{T2, eps 0.2} ASR_R, per detector, dataset and seed."""
    rows = []
    nd = df[(df.defence == "none") & (df.tag == "")]
    for (ds, seed, m), s in nd.groupby(["dataset", "seed", "model"]):
        f = s[s.attack.isin(T0)]
        e = s[s.attack.isin(T2_02) & np.isclose(s.eps, 0.2)]
        if f.empty or e.empty:
            continue
        fi, ei = f.asr.idxmax(), e.asr_r.idxmax()
        rows.append(dict(dataset=ds, seed=seed, model=m, max_T0_asr=f.asr.max(), argmax_T0=f.loc[fi, "attack"],
                         max_T2_asr_r=e.asr_r.max(), argmax_T2=e.loc[ei, "attack"],
                         delta=f.asr.max() - e.asr_r.max(), T0_attacks=",".join(sorted(f.attack.unique()))))
    d = pd.DataFrame(rows)
    agg = d.groupby(["dataset", "model"]).agg(delta_mean=("delta", "mean"), delta_sd=("delta", "std"),
                                              max_T0_asr=("max_T0_asr", "mean"), max_T2_asr_r=("max_T2_asr_r", "mean"),
                                              n_seeds=("seed", "nunique"),
                                              argmax_T0=("argmax_T0", lambda x: x.mode().iat[0]),
                                              argmax_T2=("argmax_T2", lambda x: x.mode().iat[0])).reset_index()
    return d, agg


def common_subset(df, arrays):
    """edit-space metrics on the same first-n flows attacked by HSJ / MoEvA2 (300) and MILP (100)."""
    rows = []
    for key, (p0, pa, ok) in arrays.items():
        ds, seed, m, dfn, att, eps, tag = key
        if dfn != "none" or tag or att not in ("HSJ", "HSJ-mask", "MoEvA2", "MILP", "MILP-mask"):
            continue
        n = len(p0)
        for e_att in ("RESA", "Grid-oracle", "Random-edit"):
            k2 = (ds, seed, m, "none", e_att, 0.2, "")
            if k2 not in arrays:
                continue
            q0, qa, qok = arrays[k2]
            same = bool(np.allclose(q0[:n], p0, atol=1e-5))
            rows.append(dict(dataset=ds, seed=seed, model=m, feature_attack=att, n=n, edit_attack=e_att,
                             same_flows_verified=same, **{f"feat_{k}": v for k, v in metrics(p0, pa, ok).items() if k != "n"},
                             **{f"edit_{k}": v for k, v in metrics(q0[:n], qa[:n], qok[:n]).items() if k != "n"},
                             edit_full_asr_r=metrics(q0, qa, qok)["asr_r"]))
    return pd.DataFrame(rows)


def revision_common_subset(arrays, roots):
    """revision feature-space attacks (class-stratified random subsets, indices saved) against the
    first-run edit-space attacks on exactly the same flows (indices into the 1,000-flow evasion set)."""
    subs = {}
    for root in roots:
        for f in glob.glob(os.path.join(root, "*", "seed*", "arrays", "revision_subsets.npz")):
            parts = f.split(os.sep)
            d = np.load(f)
            subs[(parts[-4], int(parts[-3].replace("seed", "")))] = (d["i_small"], d["i_milp"])
    rows = []
    for key, (p0, pa, ok) in arrays.items():
        ds, seed, m, dfn, att, eps, tag = key
        if dfn != "none" or tag or att not in ("rev-HSJ", "rev-HSJ-mask", "rev-MoEvA2", "rev-MILP", "rev-MILP-mask") \
                or (ds, seed) not in subs:
            continue
        idx = subs[(ds, seed)][1] if "MILP" in att else subs[(ds, seed)][0]
        if len(idx) != len(p0):
            continue
        for e_att in ("RESA", "Grid-oracle", "Random-edit"):
            k2 = (ds, seed, m, "none", e_att, 0.2, "")
            if k2 not in arrays:
                continue
            q0, qa, qok = arrays[k2]
            rows.append(dict(dataset=ds, seed=seed, model=m, feature_attack=att, n=len(idx), edit_attack=e_att,
                             same_flows_verified=bool(np.allclose(q0[idx], p0, atol=1e-4)),
                             **{f"feat_{k}": v for k, v in metrics(p0, pa, ok).items() if k != "n"},
                             **{f"edit_{k}": v for k, v in metrics(q0[idx], qa[idx], qok[idx]).items() if k != "n"}))
    return pd.DataFrame(rows)


def seed_ci(df):
    g = df.groupby(["dataset", "model", "defence", "attack", "eps", "tag"])
    rows = []
    for k, s in g:
        r = dict(zip(["dataset", "model", "defence", "attack", "eps", "tag"], k), n_seeds=len(s))
        for mtr in ("clean", "rd_detected", "asr", "asr_r"):
            v = s[mtr].values
            sd = v.std(ddof=1) if len(v) > 1 else np.nan
            h = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v)) if len(v) > 1 else np.nan
            r.update({f"{mtr}_mean": v.mean(), f"{mtr}_sd": sd, f"{mtr}_ci_lo": v.mean() - h, f"{mtr}_ci_hi": v.mean() + h})
        rows.append(r)
    return pd.DataFrame(rows)


def flow_level(arrays, attacks_eps, n_perm=10000, n_boot=2000):
    """Flow-level paired family comparison (decision 2026-11-30: CIs + flow-level test).

    Per dataset, attack and seed: the flows detected before the attack by all five detectors; per flow,
    d = mean realisable success over {mlp, ft} - mean over {xgb, lgbm, rf}. Per seed: mean d, flow bootstrap
    95 % CI, Wilcoxon signed-rank p. Combined over seeds: stratified sign-flip permutation test of the mean of the
    seed means (flows flipped independently, Monte Carlo). Inference is conditional on the trained detectors
    (it generalises over flows, not over training runs); on UNSW-NB15 the seeds share the test pool.
    """
    rng = np.random.default_rng(12345)
    per_seed, combined = [], []
    keys = {(k[0], k[1]) for k in arrays}
    for att, eps in attacks_eps:
        for ds in sorted({k[0] for k in keys}):
            ds_d = {}
            for seed in sorted({k[1] for k in keys if k[0] == ds}):
                ks = {m: (ds, seed, m, "none", att, eps, "") for m in TREE + DEEP}
                if not all(k in arrays for k in ks.values()):
                    continue
                det, succ = [], {}
                for m, k in ks.items():
                    p0, pa, ok = arrays[k]
                    det.append(p0 >= 0.5)
                    succ[m] = ((pa < 0.5) & ok).astype(float)
                common = np.logical_and.reduce(det)
                d = (np.mean([succ[m] for m in DEEP], 0) - np.mean([succ[m] for m in TREE], 0))[common]
                ds_d[seed] = d
                boots = rng.choice(d, (n_boot, len(d))).mean(1) if len(d) else np.array([np.nan])
                nz = d[d != 0]
                per_seed.append(dict(attack=att, eps=eps, dataset=ds, seed=seed, n_common=int(common.sum()),
                                     n_eval=len(common), mean_diff=float(d.mean()) if len(d) else np.nan,
                                     ci_lo=float(np.nanpercentile(boots, 2.5)), ci_hi=float(np.nanpercentile(boots, 97.5)),
                                     share_deep_worse=float((d > 0).mean()) if len(d) else np.nan,
                                     share_tree_worse=float((d < 0).mean()) if len(d) else np.nan,
                                     wilcoxon_p=float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0))
            if len(ds_d) < 2:
                continue
            obs = np.mean([v.mean() for v in ds_d.values()])
            null = np.zeros(n_perm)
            for v in ds_d.values():
                null += (rng.choice([-1.0, 1.0], (n_perm, len(v))) * v).mean(1)
            null /= len(ds_d)
            p = (1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (n_perm + 1)
            combined.append(dict(attack=att, eps=eps, dataset=ds, n_seeds=len(ds_d),
                                 n_flows_total=int(sum(len(v) for v in ds_d.values())),
                                 mean_of_seed_means=float(obs), stratified_perm_p=float(p),
                                 seeds_deep_worse=int(sum(v.mean() > 0 for v in ds_d.values())),
                                 note="conditional on trained detectors; flows common-detected by all five"))
    ps, cb = pd.DataFrame(per_seed), pd.DataFrame(combined)
    if not cb.empty:
        cb["stratified_perm_p_holm"] = holm(cb.stratified_perm_p.values)
    if not ps.empty:
        ps["wilcoxon_p_holm"] = holm(ps.wilcoxon_p.values)
    return ps, cb


def milp_table(allres):
    m = allres[allres.attack.isin(["MILP", "MILP-mask"])]
    t = m.groupby(["dataset", "model", "attack"]).agg(n_seeds=("seed", "nunique"), optimal=("milp_optimal", "mean"),
                                                      crashed_recorded=("milp_crashed", "count"),
                                                      crashed=("milp_crashed", "mean")).reset_index()
    t["crashed_display"] = np.where(t.crashed_recorded < t.n_seeds, "n/a", t.crashed.round(3).astype(str))
    return t


def main(out, roots):
    os.makedirs(out, exist_ok=True)
    df, arrays = load(roots)
    df.to_csv(os.path.join(out, "metrics_from_arrays.csv"), index=False)
    summary = {"n_array_files": len(df), "roots": roots}
    allres = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "experiments", "aggregated", "three_datasets", "all_results.csv"))

    # check: legacy RD (counts flows missed before) vs revised RD
    df["legacy_rd_exceeds_clean"] = df.robust_any > df.clean + 1e-9
    summary["runs_with_legacy_RD_above_clean"] = int(df.legacy_rd_exceeds_clean.sum())

    fam, pool = [], []
    for metric in ("asr_r", "rd_detected", "asr"):
        t, p = family_table(df, ["RESA", "Grid-oracle", "Random-edit"], 0.2, metric)
        fam.append(t); pool.append(p)
        t, p = family_table(df, ["MoEvA2", "HSJ", "HSJ-mask", "rev-HSJ", "rev-HSJ-mask", "rev-MoEvA2"], 0.5, metric)
        fam.append(t); pool.append(p)
        for e in (0.5, 1.0, 2.0, 5.0):
            t, p = family_table(df, ["rev-Random-edit", "rev-Grid"], e, metric)
            fam.append(t); pool.append(p)
    pd.concat(fam).to_csv(os.path.join(out, "family_paired_per_dataset.csv"), index=False)
    pd.concat(pool).to_csv(os.path.join(out, "family_pooled_secondary.csv"), index=False)

    d, agg = delta_table(df)
    d.to_csv(os.path.join(out, "delta_per_seed.csv"), index=False)
    agg.to_csv(os.path.join(out, "delta_summary.csv"), index=False)
    summary["delta_negative_cells"] = agg[agg.delta_mean < 0][["dataset", "model", "delta_mean"]].round(3).to_dict("records")

    cs = common_subset(df, arrays)
    cs.to_csv(os.path.join(out, "common_subset_first_n.csv"), index=False)
    if not cs.empty:
        summary["common_subset_flows_verified"] = bool(cs.same_flows_verified.all())

    rcs = revision_common_subset(arrays, roots)
    rcs.to_csv(os.path.join(out, "common_subset_extended_stratified.csv"), index=False)
    if not rcs.empty:
        summary["revision_subset_flows_verified"] = bool(rcs.same_flows_verified.all())
        summary["revision_subset_rows"] = len(rcs)
    ae = [(a, 0.2) for a in ("RESA", "Grid-oracle", "Random-edit")] + \
         [(a, e) for a in ("rev-Random-edit", "rev-Grid") for e in (0.5, 1.0, 2.0, 5.0)]
    ps, cb = flow_level(arrays, ae)
    ps.to_csv(os.path.join(out, "family_flow_level_per_seed.csv"), index=False)
    cb.to_csv(os.path.join(out, "family_flow_level_stratified.csv"), index=False)
    seed_ci(df).to_csv(os.path.join(out, "seed_level_ci.csv"), index=False)
    milp_table(allres).to_csv(os.path.join(out, "milp_status.csv"), index=False)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
