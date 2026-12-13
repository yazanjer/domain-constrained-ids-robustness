"""LaTeX tables (booktabs) for the manuscript from all_results.csv. Values: mean +/- SD over five seeds.
Usage: python scripts/make_tables.py <all_results.csv> <out_dir>
"""
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DSN = {"cic2017": "CIC-IDS2017", "unsw": "UNSW-NB15", "ciciot": "CIC-IoT2023"}
MOD = ["xgb", "lgbm", "rf", "mlp", "ft"]
MN = {"xgb": "XGBoost", "lgbm": "LightGBM", "rf": "RF", "mlp": "MLP", "ft": "FT-Transformer", "groot": "GROOT"}
TREE, DEEP = ["xgb", "lgbm", "rf"], ["mlp", "ft"]
SHORT = {"xgb": "XGB", "lgbm": "LGBM", "rf": "RF", "mlp": "MLP", "ft": "FT"}


def f(s, d=3, sd=True):
    s = pd.Series(s).dropna()
    if len(s) == 0:
        return "--"
    if not sd or len(s) == 1:
        return f"{s.mean():.{d}f}"
    return f"{s.mean():.{d}f}\\,$\\pm$\\,{s.std(ddof=1):.{d}f}"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, p[i] * (len(p) - k))); out[i] = run
    return out


def cliffs(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return ((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b))


def write(out, name, body):
    open(os.path.join(out, name + ".tex"), "w").write(body)


def sel(df, **kw):
    g = df
    for k, v in kw.items():
        g = g[g[k] == v]
    return g


def t_data(df, out, dss):
    cal = df[df.attack == "calibration"]
    feats = {"cic2017": 85, "unsw": 38, "ciciot": 39}
    edits = {"cic2017": "padding, dummy packets (number, size, spacing)",
             "unsw": "dummy packets (number, size, spacing), initial TTL",
             "ciciot": "padding, delay, TTL shift"}
    rows = []
    for ds in dss:
        c = cal[cal.dataset == ds]
        rows.append(f"{DSN[ds]} & {feats[ds]} & {int(c.n_train.median()):,} & {int(c.n_val.median()):,} & "
                    f"{int(c.n_test.median()):,} & 1,000 & {edits[ds]} \\\\")
    write(out, "tab_data", "\\begin{tabular}{lrrrrrl}\n\\toprule\nDataset & Features & Train & Validation & Test & Evasion set & Edit operators \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def t_clean(df, out, dss):
    n = df[(df.defence.fillna("none") == "none") & (df.attack == "clean")]
    L = []
    for ds in dss:
        for i, m in enumerate(MOD):
            g = sel(n, dataset=ds, model=m)
            L.append(f"{DSN[ds] if i == 0 else ''} & {MN[m]} & {f(g.acc)} & {f(g.f1)} & {f(g.auc, 4)} \\\\")
        L.append("\\midrule" if ds != dss[-1] else "")
    write(out, "tab_clean", "\\begin{tabular}{llccc}\n\\toprule\nDataset & Detector & Accuracy & F1 & ROC-AUC \\\\\n\\midrule\n"
          + "\n".join(x for x in L if x) + "\n\\bottomrule\n\\end{tabular}\n")


def t_robust(df, out, dss):
    n = df[df.defence.fillna("none") == "none"]
    cols = [("PGD", "T0"), ("HSJ", "T0"), ("MILP", "T0"), ("HSJ-mask", "T1m"), ("MILP-mask", "T1m"), ("MoEvA2", "T1"),
            ("Random-edit", "T2"), ("RESA", "T2"), ("Grid-oracle", "T2")]
    head = " & ".join(["PGD", "HSJ", "MILP", "HSJ", "MILP", "MoEvA2", "Random", "\\resa", "Grid"])
    L = []
    for ds in dss:
        for i, m in enumerate(MOD):
            cells = [f(sel(n, dataset=ds, model=m, attack=a).robust_detect, 2) for a, _ in cols]
            clean = f(sel(n, dataset=ds, model=m, attack="Grid-oracle").clean_detect, 2, sd=False)
            L.append(f"{DSN[ds] if i == 0 else ''} & {MN[m]} & {clean} & " + " & ".join(cells) + " \\\\")
        if ds != dss[-1]:
            L.append("\\midrule")
    write(out, "tab_robust",
          "\\begin{tabular}{llc" + "c" * len(cols) + "}\n\\toprule\n & & & \\multicolumn{3}{c}{T0 (unconstrained)} & "
          "\\multicolumn{3}{c}{T1 (mutable / constrained)} & \\multicolumn{3}{c}{T2 (realisable edits)} \\\\\n"
          "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}\nDataset & Detector & Clean & " + head + " \\\\\n\\midrule\n"
          + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def t_family(df, out):
    n = df[df.defence.fillna("none") == "none"]
    res = []
    for a, lab in [("HSJ", "HSJ (T0)"), ("HSJ-mask", "HSJ (T1, mutable)"), ("MoEvA2", "MoEvA2 (T1)"),
                   ("Random-edit", "Random edits (T2)"), ("RESA", "\\resa{} (T2)"), ("Grid-oracle", "Grid oracle (T2)"),
                   ("Transfer-RESA", "Transferred \\resa{} (T2)")]:
        piv = sel(n, attack=a).pivot_table(index=["dataset", "seed"], columns="model", values="robust_detect")[MOD].dropna()
        t, d = piv[TREE].mean(axis=1).values, piv[DEEP].mean(axis=1).values
        res.append([lab, len(piv), t.mean(), d.mean(), wilcoxon(t, d).pvalue, cliffs(t, d)])
    ph = holm([r[4] for r in res])
    L = [f"{r[0]} & {r[1]} & {r[2]:.3f} & {r[3]:.3f} & {r[4]:.4f} & {q:.4f} & {r[5]:.2f} \\\\" for r, q in zip(res, ph)]
    write(out, "tab_family", "\\begin{tabular}{lcccccc}\n\\toprule\nAttack & Blocks & Trees & Deep & $p$ & $p_{\\text{Holm}}$ & Cliff's $\\delta$ \\\\\n\\midrule\n"
          + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")
    return res, ph


def t_pairwise(df, out):
    n = df[(df.defence.fillna("none") == "none") & (df.attack == "Grid-oracle")]
    piv = n.pivot_table(index=["dataset", "seed"], columns="model", values="robust_detect")[MOD].dropna()
    pairs = list(combinations(MOD, 2))
    raw = [wilcoxon(piv[a], piv[b]).pvalue for a, b in pairs]
    ph = holm(raw)
    L = [f"{MN[a]} -- {MN[b]} & {piv[a].mean() - piv[b].mean():+.3f} & {p:.4f} & {q:.4f} \\\\" for (a, b), p, q in zip(pairs, raw, ph)]
    write(out, "tab_pairwise", "\\begin{tabular}{lccc}\n\\toprule\nPair & Mean difference & $p$ & $p_{\\text{Holm}}$ \\\\\n\\midrule\n"
          + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def t_defence(df, out, dss):
    d = df.copy(); d["defence"] = d.defence.fillna("none")
    combos = [("xgb", "none"), ("xgb", "RESA-AT"), ("lgbm", "none"), ("lgbm", "RESA-AT"), ("rf", "none"), ("rf", "RESA-AT"),
              ("groot", "GROOT"), ("mlp", "none"), ("mlp", "PGD-AT"), ("mlp", "RESA-AT"), ("ft", "none"), ("ft", "PGD-AT"), ("ft", "RESA-AT")]
    L = []
    for ds in dss:
        first = True
        for m, de in combos:
            g = sel(d, dataset=ds, model=m, defence=de)
            if not len(g):
                continue
            pgd = f(sel(g, attack="PGD").robust_detect, 2) if m in ("mlp", "ft") else "--"
            L.append(f"{DSN[ds] if first else ''} & {MN[m]} & {'none' if de == 'none' else de} & {f(sel(g, attack='clean').acc)} & {pgd} & "
                     f"{f(sel(g, attack='MoEvA2').robust_detect, 2)} & {f(sel(g, attack='Grid-oracle').robust_detect, 2)} \\\\")
            first = False
        if ds != dss[-1]:
            L.append("\\midrule")
    write(out, "tab_defence", "\\begin{tabular}{lllcccc}\n\\toprule\nDataset & Detector & Defence & Clean accuracy & PGD (T0) & MoEvA2 (T1) & Grid oracle (T2) \\\\\n\\midrule\n"
          + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def t_ablation(df, out, dss):
    n = df[df.defence.fillna("none") == "none"]
    a2 = [("RESA", "full"), ("A2-no-init", "no Sobol init."), ("A2-no-es", "no ES"), ("A2-no-min", "no minimisation"),
          ("A2-4xQ", "4$\\times$ queries"), ("Random-edit", "random edits"), ("Grid-oracle", "grid search")]
    L = []
    for ds in dss:
        for i, m in enumerate(MOD):
            cells = [f(sel(n, dataset=ds, model=m, attack=a).real_asr, 3, sd=False) for a, _ in a2]
            L.append(f"{DSN[ds] if i == 0 else ''} & {MN[m]} & " + " & ".join(cells) + " \\\\")
        if ds != dss[-1]:
            L.append("\\midrule")
    write(out, "tab_ablation_attack", "\\begin{tabular}{ll" + "c" * len(a2) + "}\n\\toprule\nDataset & Detector & " +
          " & ".join(l for _, l in a2) + " \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")
    # A4 edit groups: realisable ASR per single edit group and all groups
    L = []
    for ds in dss:
        groups = sorted(a for a in n[n.dataset == ds].attack.dropna().unique() if a.startswith("A4-"))
        groups = sorted(groups, key=lambda a: (a.count("+"), a))
        for gname in groups:
            cells = [f(sel(n, dataset=ds, model=m, attack=gname).real_asr, 3, sd=False) for m in MOD]
            NM = {"pad_bytes": "padding", "n_dummy": "packets", "dummy_size": "size", "dummy_gap_ms": "spacing",
                  "ttl_choice": "TTL", "ttl_shift": "TTL shift", "delay_ms": "delay"}
            parts = gname[3:].split("+")
            lab = "all edits" if len(parts) >= 3 else " + ".join(NM[x] for x in parts)
            L.append(f"{DSN[ds] if gname == groups[0] else ''} & {lab} & " + " & ".join(cells) + " \\\\")
        if ds != dss[-1]:
            L.append("\\midrule")
    write(out, "tab_ablation_edits", "\\begin{tabular}{ll" + "c" * len(MOD) + "}\n\\toprule\nDataset & Edit groups & " +
          " & ".join(SHORT[m] for m in MOD) + " \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")
    # A1 relaxed constraint families: feature-space and realisable ASR
    L = []
    for ds in dss:
        for a in sorted(x for x in n[n.dataset == ds].attack.dropna().unique() if x.startswith("A1-")):
            fam = a.replace("A1-relax-", "").replace("_", " ")
            cells = [f"{sel(n, dataset=ds, model=m, attack=a).asr.mean():.3f} / {sel(n, dataset=ds, model=m, attack=a).real_asr.mean():.3f}" for m in MOD]
            L.append(f"{DSN[ds]} & {fam} & " + " & ".join(cells) + " \\\\")
        if ds != dss[-1]:
            L.append("\\midrule")
    write(out, "tab_ablation_relax", "\\begin{tabular}{ll" + "c" * len(MOD) + "}\n\\toprule\nDataset & Relaxed family & " +
          " & ".join(MN[m] for m in MOD) + " \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def t_milp(df, out, dss):
    n = df[(df.defence.fillna("none") == "none") & df.attack.isin(["MILP", "MILP-mask"])]
    L = []
    for ds in dss:
        for m in ["xgb", "rf"]:
            for a in ["MILP", "MILP-mask"]:
                g = sel(n, dataset=ds, model=m, attack=a)
                cr = g["milp_crashed"].fillna(0) if "milp_crashed" in g else pd.Series([0.0])
                L.append(f"{DSN[ds]} & {MN[m]} & {'T0' if a == 'MILP' else 'T1-mask'} & {f(g.milp_optimal, 2)} & {f(cr, 2)} & {f(g.seconds / 60, 1)} \\\\")
    write(out, "tab_milp", "\\begin{tabular}{lllccc}\n\\toprule\nDataset & Detector & Threat & Optimal & Failed & Time (min) \\\\\n\\midrule\n"
          + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def t_viol(df, out, dss):
    n = df[df.defence.fillna("none") == "none"]
    fam = ["viol_F1_bytes", "viol_F2_packets", "viol_F3_duration", "viol_F4_protocol", "viol_F5_direction"]
    L = []
    for ds in dss:
        first = True
        for a, lab in [("HSJ", "HSJ (T0)"), ("MILP", "MILP (T0)"), ("HSJ-mask", "HSJ (T1, mutable)"), ("MoEvA2", "MoEvA2 (T1)")]:
            g = sel(n, dataset=ds, attack=a)
            cells = [f"{g[c].mean():.2f}" if g[c].notna().any() else "--" for c in fam]
            L.append(f"{DSN[ds] if first else ''} & {lab} & " + " & ".join(cells) + f" & {g.realisable_among_success.mean():.3f} \\\\")
            first = False
        if ds != dss[-1]:
            L.append("\\midrule")
    write(out, "tab_viol", "\\begin{tabular}{llcccccc}\n\\toprule\nDataset & Attack & F1 & F2 & F3 & F4 & F5 & Realisable \\\\\n\\midrule\n"
          + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def main(csv, out):
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(csv)
    dss = [d for d in DSN if d in set(df.dataset)]
    t_data(df, out, dss); t_clean(df, out, dss); t_robust(df, out, dss); t_family(df, out); t_pairwise(df, out)
    t_defence(df, out, dss); t_ablation(df, out, dss); t_milp(df, out, dss); t_viol(df, out, dss)
    print("tables written to", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
