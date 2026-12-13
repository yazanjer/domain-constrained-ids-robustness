"""Additional tables from the per-flow re-analysis and the revision records.

Usage: python scripts/make_tables_extended.py RA_DIR ALL_RESULTS_CSV OUT_DIR REV_ROOT [REV_ROOT ...]
  RA_DIR   experiments/aggregated/reanalysis_extended (output of scripts/reanalysis.py)
  REV_ROOT outputs/ directories of the revision branches (for MILP status and constraint violations)
All cells are mean +/- SD over five seeds unless stated. Primary robustness metric: conditional realisable
success rate ASR_R (realisable evasions / flows detected before the attack). RD = detected before and after.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

DSN = {"cic2017": "CIC-IDS2017", "unsw": "UNSW-NB15", "ciciot": "CIC-IoT2023"}
DSS = list(DSN)
MOD = ["xgb", "lgbm", "rf", "mlp", "ft"]
MN = {"xgb": "XGBoost", "lgbm": "LightGBM", "rf": "RF", "mlp": "MLP", "ft": "FT-Transformer", "groot": "GROOT"}


def f(s, d=3, sd=True):
    s = pd.Series(s, dtype=float).dropna()
    if len(s) == 0:
        return "--"
    if not sd or len(s) == 1:
        return f"{s.mean():.{d}f}"
    return f"{s.mean():.{d}f}\\,$\\pm$\\,{s.std(ddof=1):.{d}f}"


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(out, name, body):
    open(os.path.join(out, name + ".tex"), "w").write(body)


def tabular(cols, head, rows):
    return f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head}\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"


def load_rev_records(roots):
    recs = []
    for r in roots:
        for fn in glob.glob(os.path.join(r, "*", "results.jsonl")):
            present = {int(os.path.basename(d)[4:]) for d in glob.glob(os.path.join(os.path.dirname(fn), "seed*"))}
            for line in open(fn):
                x = json.loads(line)
                if x.get("seed") in present:
                    recs.append(x)
    return pd.DataFrame(recs)


def fpr_from(acc, prec, rec, n):
    """FPR from accuracy, precision, recall and test size (exact algebra; P + N = n)."""
    k = rec * (2.0 - 1.0 / prec)
    N = n * (acc - k) / (1.0 - k)
    P = n - N
    fp = rec * P * (1.0 - prec) / prec
    return fp / N


def t_clean(ar, arr, out):
    n = ar[(ar.defence.fillna("none") == "none") & (ar.attack == "clean")].copy()
    cal = ar[ar.attack == "calibration"][["dataset", "seed", "n_test"]].drop_duplicates(["dataset", "seed"])
    n = n.drop(columns="n_test").merge(cal, on=["dataset", "seed"], how="left")
    n["fpr"] = fpr_from(n.acc, n.prec, n.rec, n.n_test)
    ev = arr[(arr.defence == "none") & (arr.attack == "Grid-oracle") & np.isclose(arr.eps, 0.2) & (arr.tag.fillna("") == "")]
    rows = []
    for ds in DSS:
        for i, m in enumerate(MOD):
            g = n[(n.dataset == ds) & (n.model == m)]
            e = ev[(ev.dataset == ds) & (ev.model == m)]
            rows.append(f"{DSN[ds] if i == 0 else ''} & {MN[m]} & {f(g.acc)} & {f(g.f1)} & {f(g.auc, 4, sd=False)} & "
                        f"{f(g.fpr, 4)} & {f(g.rec)} & {f(e.clean)} \\\\")
        if ds != DSS[-1]:
            rows.append("\\midrule")
    write(out, "tab_clean", tabular("llcccccc", "Dataset & Detector & Accuracy & F1 & ROC-AUC & FPR & Recall (test) & Recall (evasion set) \\\\", rows))
    return n


def t_featspace(cs, out):
    """Feature-space attacks on the class-stratified subsets and the grid search on the same flows."""
    g = cs[cs.edit_attack == "Grid-oracle"]
    atts = ["rev-HSJ", "rev-HSJ-mask", "rev-MILP", "rev-MILP-mask", "rev-MoEvA2"]
    rows = []
    for ds in DSS:
        for i, m in enumerate(MOD):
            s = g[(g.dataset == ds) & (g.model == m)]
            cells = []
            for a in atts:
                x = s[s.feature_attack == a]
                cells.append(f(x.feat_asr, 2) if len(x) else "--")
            realmax = s.groupby("seed").feat_asr_r.max()
            edit = s[s.feature_attack == "rev-HSJ"].edit_asr_r
            rows.append(f"{DSN[ds] if i == 0 else ''} & {MN[m]} & " + " & ".join(cells) + f" & {f(realmax, 3)} & {f(edit, 3)} \\\\")
        if ds != DSS[-1]:
            rows.append("\\midrule")
    head = ("& & \\multicolumn{5}{c}{Evasion rate in feature space (ASR)} & \\multicolumn{2}{c}{Checker-consistent (ASR$_R$)} \\\\\n"
            "\\cmidrule(lr){3-7}\\cmidrule(lr){8-9}\n"
            "Dataset & Detector & HSJ (T0) & HSJ (T1m) & MILP (T0) & MILP (T1m) & MoEvA2 (T1) & Max.\\ feature-space & Grid search (T2) \\\\")
    write(out, "tab_featspace", tabular("llccccccc", head, rows))


def t_edit(arr, delta, out):
    nd = arr[(arr.defence == "none") & np.isclose(arr.eps, 0.2) & (arr.tag.fillna("") == "")]
    rows = []
    for ds in DSS:
        for i, m in enumerate(MOD):
            s = nd[(nd.dataset == ds) & (nd.model == m)]
            c = [f(s[s.attack == a].asr_r) for a in ("Random-edit", "RESA", "Grid-oracle")]
            rd = f(s[s.attack == "Grid-oracle"].rd_detected)
            dl = delta[(delta.dataset == ds) & (delta.model == m)].delta
            rows.append(f"{DSN[ds] if i == 0 else ''} & {MN[m]} & " + " & ".join(c) + f" & {rd} & {f(dl)} \\\\")
        if ds != DSS[-1]:
            rows.append("\\midrule")
    head = ("& & \\multicolumn{3}{c}{ASR$_R$ at $\\epsilon_{\\mathrm{oh}}=0.2$} & & \\\\\n\\cmidrule(lr){3-5}\n"
            "Dataset & Detector & Random edits & \\resa & Grid search & RD (grid search) & $\\Delta$ \\\\")
    write(out, "tab_edit", tabular("llccccc", head, rows))


def t_family(fam, flow, out):
    rows = []
    sel = [("Grid-oracle", 0.2), ("rev-Grid", 0.5), ("rev-Grid", 1.0), ("rev-Grid", 2.0), ("rev-Grid", 5.0)]
    for ds in DSS:
        first = True
        for a, e in sel:
            r = fam[(fam.metric == "asr_r") & (fam.attack == a) & np.isclose(fam.eps, e) & (fam.dataset == ds)]
            q = flow[(flow.attack == a) & np.isclose(flow.eps, e) & (flow.dataset == ds)]
            if r.empty:
                continue
            r, q = r.iloc[0], q.iloc[0]
            rows.append(f"{DSN[ds] if first else ''} & {e:g} & {r.tree_mean:.3f} & {r.deep_mean:.3f} & "
                        f"{round(r.mean_diff, 3) + 0.0:+.3f} [{round(r.ci_lo, 3) + 0.0:+.3f}, {round(r.ci_hi, 3) + 0.0:+.3f}] & {pval(r.t_p)} & {r.d_z:.2f} & "
                        f"{q.mean_of_seed_means:+.3f} & {pval(q.stratified_perm_p_holm)} & {int(q.seeds_deep_worse)}/5 \\\\")
            first = False
        if ds != DSS[-1]:
            rows.append("\\midrule")
    head = ("& & \\multicolumn{5}{c}{Seed level (5 seeds)} & \\multicolumn{3}{c}{Flow level (stratified by seed)} \\\\\n"
            "\\cmidrule(lr){3-7}\\cmidrule(lr){8-10}\n"
            "Dataset & $\\epsilon_{\\mathrm{oh}}$ & Trees & Deep & Deep $-$ trees [95\\% CI] & $p_t$ & $d_z$ & Deep $-$ trees & $p_{\\mathrm{Holm}}$ & Seeds \\\\")
    write(out, "tab_family", tabular("lccccccccc", head, rows))


def t_feasibility(feas, out):
    rows = []
    for e in sorted(feas.eps.unique()):
        rows.append(f"{e:g} & " + " & ".join(f(feas[(feas.dataset == ds) & np.isclose(feas.eps, e)].traffic_edit_feasible)
                                              for ds in DSS) + " \\\\")
    write(out, "tab_feasibility", tabular("lccc", "$\\epsilon_{\\mathrm{oh}}$ & " + " & ".join(DSN[d] for d in DSS) + " \\\\", rows))


def t_milp(rev, out):
    m = rev[rev.attack.isin(["rev-MILP", "rev-MILP-mask"])]
    rows = []
    for ds in DSS:
        for mod in ["xgb", "rf"]:
            for a in ["rev-MILP", "rev-MILP-mask"]:
                g = m[(m.dataset == ds) & (m.model == mod) & (m.attack == a)]
                rows.append(f"{DSN[ds]} & {MN[mod]} & {'T0' if a == 'rev-MILP' else 'T1m'} & {f(g.milp_optimal, 2)} & "
                            f"{f(g.milp_crashed, 2)} & {f(g.asr, 3)} & {f(g.seconds / 60, 1)} \\\\")
    write(out, "tab_milp", tabular("lllcccc", "Dataset & Detector & Threat & Proven optimal & Solver failure & ASR & Time (min) \\\\", rows))


def t_viol(rev, out):
    fam = ["viol_F1_bytes", "viol_F2_packets", "viol_F3_duration", "viol_F4_protocol", "viol_F5_direction"]
    rows = []
    for ds in DSS:
        first = True
        for a, lab in [("rev-HSJ", "HSJ (T0)"), ("rev-MILP", "MILP (T0)"), ("rev-HSJ-mask", "HSJ (T1m)"), ("rev-MoEvA2", "MoEvA2 (T1)")]:
            g = rev[(rev.dataset == ds) & (rev.attack == a) & (rev.defence.fillna("none") == "none")]
            cells = [f"{g[c].mean():.2f}" if c in g and g[c].notna().any() else "--" for c in fam]
            rows.append(f"{DSN[ds] if first else ''} & {lab} & " + " & ".join(cells) + f" & {g.realisable_among_success.mean():.3f} \\\\")
            first = False
        if ds != DSS[-1]:
            rows.append("\\midrule")
    write(out, "tab_viol", tabular("llcccccc", "Dataset & Attack & F1 & F2 & F3 & F4 & F5 & Passes checker \\\\", rows))


def t_defence(ar, arr, out):
    combos = [("xgb", "none"), ("xgb", "RESA-AT"), ("lgbm", "none"), ("lgbm", "RESA-AT"), ("rf", "none"), ("rf", "RESA-AT"),
              ("groot", "GROOT"), ("mlp", "none"), ("mlp", "PGD-AT"), ("mlp", "RESA-AT"), ("ft", "none"), ("ft", "PGD-AT"), ("ft", "RESA-AT")]
    cl = ar[ar.attack == "clean"].copy()
    cl["defence"] = cl.defence.fillna("none")
    cal = ar[ar.attack == "calibration"][["dataset", "seed", "n_test"]].drop_duplicates(["dataset", "seed"])
    cl = cl.drop(columns="n_test").merge(cal, on=["dataset", "seed"], how="left")
    cl["fpr"] = fpr_from(cl.acc, cl.prec, cl.rec, cl.n_test)
    a = arr[(arr.tag.fillna("") == "")]
    rows = []
    for ds in DSS:
        first = True
        for m, de in combos:
            g = a[(a.dataset == ds) & (a.model == m) & (a.defence == de)]
            if g.empty:
                continue
            c = cl[(cl.dataset == ds) & (cl.model == m) & (cl.defence == de)]
            pgd = f(g[g.attack == "PGD"].asr, 3) if m in ("mlp", "ft") else "--"
            gr = g[(g.attack == "Grid-oracle") & np.isclose(g.eps, 0.2)]
            rows.append(f"{DSN[ds] if first else ''} & {MN[m]} & {'EAT' if de == 'RESA-AT' else de} & {f(c.acc)} & {f(c.fpr, 4)} & {pgd} & "
                        f"{f(gr.clean)} & {f(gr.asr_r)} & {f(gr.rd_detected)} \\\\")
            first = False
        if ds != DSS[-1]:
            rows.append("\\midrule")
    head = ("Dataset & Detector & Defence & Clean accuracy & FPR & PGD ASR ($\\set{T}_0$) & Recall (evasion set) & Grid-search ASR$_R$ ($\\set{T}_2$) & RD ($\\set{T}_2$) \\\\")
    write(out, "tab_defence", tabular("lllcccccc", head, rows))


def _fmt(x):
    return f"{round(x, 3) + 0.0:+.3f}"


def t_eqfpr(fam, out, calibration="val", name="tab_eqfpr"):
    """Tree vs deep under the grid search at equal FPR (and at the default threshold for the primary table).
    Markers: * seed-level paired t, Holm-adjusted within the dataset family, p < 0.05;
             dagger: flow-level stratified permutation test, Holm-adjusted within the dataset family, p < 0.05."""
    fam = fam.copy()
    fam["alpha"] = fam.alpha.astype(str)
    lab = {"0.01": "1\\%", "0.05": "5\\%", "0.1": "10\\%", "default": "$\\tau=0.5$"}
    alphas = ["0.01", "0.05", "0.1"] + (["default"] if calibration == "val" else [])
    rows = []
    for ds in DSS:
        first = True
        for a in alphas:
            cal = "default" if a == "default" else calibration
            g = fam[(fam.dataset == ds) & (fam.alpha == a) & (fam.calibration == cal)]
            if g.empty:
                continue
            r2 = g[np.isclose(g.eps, 0.2)].iloc[0]
            cells = []
            for e in (0.2, 1.0, 5.0):
                r = g[np.isclose(g.eps, e)].iloc[0]
                mk = ("$^{*}$" if r.t_p_holm < 0.05 else "") + ("$^{\\dagger}$" if r.flow_perm_p_holm < 0.05 else "")
                cells.append(f"{_fmt(r.mean_diff)} [{_fmt(r.ci_lo)}, {_fmt(r.ci_hi)}]{mk}")
            rows.append(f"{DSN[ds] if first else ''} & {lab[a]} & {r2.tree_fpr_test:.3f} / {r2.deep_fpr_test:.3f} & "
                        f"{r2.tree_asr_r:.3f} / {r2.deep_asr_r:.3f} & " + " & ".join(cells) + " \\\\")
            first = False
        if ds != DSS[-1]:
            rows.append("\\midrule")
    head = ("& & & & \\multicolumn{3}{c}{Deep $-$ trees, ASR$_R$ [95\\% CI]} \\\\\n\\cmidrule(lr){5-7}\n"
            "Dataset & Target FPR & Test FPR (trees / deep) & ASR$_R$ at 0.2 (trees / deep) & $\\epsilon_{\\mathrm{oh}}=0.2$ & $1$ & $5$ \\\\")
    write(out, name, tabular("llccccc", head, rows))


def main(ra, allres, out, roots):
    os.makedirs(out, exist_ok=True)
    ar = pd.read_csv(allres)
    arr = pd.read_csv(os.path.join(ra, "metrics_from_arrays.csv"))
    arr["tag"] = arr.tag.fillna("")
    rev = load_rev_records(roots)
    t_clean(ar, arr, out)
    t_featspace(pd.read_csv(os.path.join(ra, "common_subset_extended_stratified.csv")), out)
    d2 = os.path.join(os.path.dirname(ra.rstrip("/")), "additional_runs", "delta_stratified_per_seed.csv")
    t_edit(arr, pd.read_csv(d2 if os.path.exists(d2) else os.path.join(ra, "delta_per_seed.csv")), out)
    t_family(pd.read_csv(os.path.join(ra, "family_paired_per_dataset.csv")),
             pd.read_csv(os.path.join(ra, "family_flow_level_stratified.csv")), out)
    t_feasibility(pd.read_csv(os.path.join(ra, "records", "feasibility_per_seed.csv")), out)
    t_milp(rev, out)
    t_viol(rev, out)
    t_defence(ar, arr, out)
    eq = os.path.join(os.path.dirname(ra.rstrip("/")), "equal_fpr", "equal_fpr_family.csv")
    if os.path.exists(eq):
        fam = pd.read_csv(eq)
        t_eqfpr(fam, out, "val", "tab_eqfpr")
        t_eqfpr(fam, out, "test", "tab_eqfpr_test")
    print("written:", sorted(x for x in os.listdir(out)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
