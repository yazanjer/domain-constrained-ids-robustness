"""LaTeX tables generated from experiments/aggregated/data_record and equal_fpr.

Usage: python scripts/make_tables_extra.py   (writes manuscript/generated/tab_r1_*.tex)
"""
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
AGG = os.path.join(ROOT, "experiments", "aggregated", "data_record")
GEN = os.path.join(ROOT, "manuscript", "generated")
DSN = {"cic2017": "CIC-IDS2017", "unsw": "UNSW-NB15", "ciciot": "CIC-IoT2023"}
MOD = ["xgb", "lgbm", "rf", "mlp", "ft"]
MN = {"xgb": "XGBoost", "lgbm": "LightGBM", "rf": "RF", "mlp": "MLP", "ft": "FT-Tr."}


def write(name, body):
    with open(os.path.join(GEN, name + ".tex"), "w") as f:
        f.write(body)


def tab_fpr():
    t = pd.read_csv(os.path.join(AGG, "achieved_fpr.csv"))
    L = []
    for ds in ["cic2017", "unsw", "ciciot"]:
        x = t[(t.dataset == ds) & (t.calibration != "default")]
        first = True
        for cal in ["val", "test"]:
            for a in ["0.01", "0.05", "0.1"]:
                r = x[(x.calibration == cal) & (x.alpha.astype(str) == a)]
                if r.empty:
                    continue
                r = r.iloc[0]
                lab = {"val": "validation", "test": "test (diagnostic)"}[cal]
                L.append(f"{DSN[ds] if first else ''} & {lab} & {float(a) * 100:.0f}\\% & " +
                         " & ".join(f"{r[m]:.4f}" for m in MOD) + " \\\\")
                first = False
        if ds != "ciciot":
            L.append("\\midrule")
    write("tab_r1_fpr", "\\begin{tabular}{lllccccc}\n\\toprule\nDataset & Threshold set on & Target & " +
          " & ".join(MN[m] for m in MOD) + " \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_delta():
    g = pd.read_csv(os.path.join(AGG, "delta_common_subset_summary.csv"))
    d = pd.read_csv(os.path.join(AGG, "delta_common_subset_per_seed.csv"))
    L = []
    for ds in ["cic2017", "unsw", "ciciot"]:
        for i, m in enumerate(MOD):
            r = g[(g.dataset == ds) & (g.model == m)].iloc[0]
            seeds = d[(d.dataset == ds) & (d.model == m)].sort_values("seed").delta
            L.append(f"{DSN[ds] if i == 0 else ''} & {MN[m]} & {int(r.n_detected_min)}--{int(r.n_detected_max)} & "
                     f"{r.delta_mean:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & " + ", ".join(f"{v:+.2f}" for v in seeds) +
                     f" & {int(r.seeds_positive)}/5 \\\\")
        if ds != "ciciot":
            L.append("\\midrule")
    write("tab_r1_delta", "\\begin{tabular}{llcccc}\n\\toprule\nDataset & Detector & Paired $n$ & $\\Delta$ [95\\% CI] & "
          "$\\Delta$ per seed (0--4) & Seeds $>0$ \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_pop():
    g = pd.read_csv(os.path.join(AGG, "populations_summary.csv"))
    L = []
    for ds in ["cic2017", "unsw", "ciciot"]:
        for i, e in enumerate([0.2, 1.0, 5.0]):
            r = g[(g.dataset == ds) & (g.eps == e)].iloc[0]
            L.append(f"{DSN[ds] if i == 0 else ''} & {e:g} & {int(r.n_intersection_min)}--{int(r.n_intersection_max)} & "
                     f"{r.asr_own_diff:+.3f} & {r.asr_inter_diff:+.3f} [{r.asr_inter_ci_lo:+.3f}, {r.asr_inter_ci_hi:+.3f}] & "
                     f"{r.clean_recall_trees:.3f} / {r.clean_recall_deep:.3f} & {r.robust_detect_trees:.3f} / {r.robust_detect_deep:.3f} \\\\")
        if ds != "ciciot":
            L.append("\\midrule")
    write("tab_r1_pop", "\\begin{tabular}{lcccccc}\n\\toprule\n & & & \\multicolumn{2}{c}{Deep $-$ trees, $\\mathrm{ASR}_R$} & "
          "Clean recall & Robust detection \\\\\n\\cmidrule(lr){4-5}\nDataset & $\\epsilon_{\\mathrm{oh}}$ & $|I|$ & own detections & "
          "intersection $I$ [95\\% CI] & trees / deep & trees / deep \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_feas():
    g = pd.read_csv(os.path.join(AGG, "feasibility_summary.csv"))
    L = []
    for ds in [x for x in ["cic2017", "unsw", "ciciot"] if x in set(g.dataset)]:
        x = g[g.dataset == ds]
        for i, e in enumerate(sorted(x.eps.unique())):
            y = x[x.eps == e].set_index("model")
            L.append(f"{DSN[ds] if i == 0 else ''} & {e:g} & {y.feasible_all.iloc[0]:.3f} & " +
                     " & ".join(f"{y.loc[m, 'feasible_detected']:.3f}" for m in MOD) + " \\\\")
        L.append("\\midrule")
    L = L[:-1]
    write("tab_r1_feas", "\\begin{tabular}{llcccccc}\n\\toprule\n & & & \\multicolumn{5}{c}{Among flows detected by} \\\\\n"
          "\\cmidrule(lr){4-8}\nDataset & $\\epsilon_{\\mathrm{oh}}$ & All flows & " + " & ".join(MN[m] for m in MOD) +
          " \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_overlap():
    p = pd.read_csv(os.path.join(AGG, "partitions_per_seed.csv"))
    L = []
    for ds in ["cic2017", "unsw", "ciciot"]:
        x = p[p.dataset == ds]
        rng = lambda c, f="{:.4f}": (f.format(x[c].min()) if x[c].min() == x[c].max() else f.format(x[c].min()) + "--" + f.format(x[c].max()))
        L.append(f"{DSN[ds]} & {rng('n_train', '{:,.0f}')} & {rng('n_val', '{:,.0f}')} & {rng('n_test', '{:,.0f}')} & "
                 f"{rng('overlap_test_in_train')} & {rng('overlap_val_in_train')} & {rng('dup_within_test')} \\\\")
    write("tab_r1_overlap", "\\begin{tabular}{lcccccc}\n\\toprule\nDataset & Training & Validation & Test & Test rows in training & "
          "Validation rows in training & Duplicates within test \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_checker():
    c = pd.read_csv(os.path.join(AGG, "checker_coverage_summary.csv"))
    FN = {"F1_bytes": "bytes", "F2_packets": "packets", "F3_duration": "duration", "F4_protocol": "protocol", "F5_direction": "direction"}
    L = []
    for ds in ["cic2017", "unsw", "ciciot"]:
        x = c[c.dataset == ds]
        for i, r in enumerate(x.itertuples()):
            L.append(f"{DSN[ds] if i == 0 else ''} & {FN[r.family]} & {int(r.rules)} & {int(round(r.enabled * r.rules))} & "
                     f"{r.min_pass_train:.4f} & {r.min_applicable_eval:.3f} & {r.mean_applicable_eval:.3f} \\\\")
        if ds != "ciciot":
            L.append("\\midrule")
    write("tab_r1_checker", "\\begin{tabular}{llccccc}\n\\toprule\nDataset & Family & Rules & Enabled & Min.\\ clean pass rate (training) & "
          "\\multicolumn{2}{c}{Applicable on evaluation flows (min.\\ / mean)} \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_strata():
    m = pd.read_csv(os.path.join(AGG, "majority_and_balanced.csv"))
    b = pd.read_csv(os.path.join(AGG, "capture_bootstrap.csv"))
    MAJ = {"cic2017": "port scans", "unsw": "Generic", "ciciot": "DNS spoofing"}
    L = []
    for ds in ["cic2017", "unsw", "ciciot"]:
        for i, e in enumerate([0.2, 1.0, 5.0]):
            r = m[(m.dataset == ds) & (m.eps == e)].iloc[0]
            q = b[(b.dataset == ds) & (b.eps == e)].iloc[0]
            cap = (f"[{q.ci_lo:+.3f}, {q.ci_hi:+.3f}] ({int(q.n_segments)} seg., {q.n_mapped / q.n_flows:.2f} mapped)"
                   if not pd.isna(q.get("ci_lo")) else "n/a")
            L.append(f"{DSN[ds] if i == 0 else ''} & {(MAJ[ds] + f' ({r.majority_share:.2f})') if i == 0 else ''} & {e:g} & "
                     f"{r.diff_all:+.3f} & {r.diff_no_majority:+.3f} ({int(r.seeds_pos_no_majority)}/5) & "
                     f"{r.diff_class_balanced:+.3f} ({int(r.seeds_pos_balanced)}/5) & {cap} \\\\")
        if ds != "ciciot":
            L.append("\\midrule")
    write("tab_r1_strata", "\\begin{tabular}{llcccccc}\n\\toprule\n & Majority class (share) & $\\epsilon_{\\mathrm{oh}}$ & All classes & "
          "Without majority class & Class-balanced & Capture-level 95\\% interval \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_indep():
    ref = pd.read_csv(os.path.join(ROOT, "experiments", "aggregated", "equal_fpr", "equal_fpr_family.csv"))
    new = pd.read_csv(os.path.join(AGG, "independent_summary.csv"))
    new = new[new.subset == "all"]
    OPS = [("tau=0.5", "default", "default"), ("1%", "val", "0.01"), ("5%", "val", "0.05"), ("10%", "val", "0.1")]
    SCH = {"cic2017": [("random", None), ("grouped", "cic2017-group"), ("chronological", "cic2017-chrono")],
           "ciciot": [("random", None), ("grouped", "ciciot-group"), ("chronological", "ciciot-chrono")],
           "unsw": [("official", None), ("de-duplicated", "unsw-dedup")]}
    L = []
    for ds in ["cic2017", "unsw", "ciciot"]:
        for j, (lab, sp) in enumerate(SCH[ds]):
            for i, e in enumerate([0.2, 1.0, 5.0]):
                cells = []
                for op, cal, a in OPS:
                    if sp is None:
                        r = ref[(ref.dataset == ds) & (ref.calibration == cal) & (ref.alpha.astype(str) == a) & (ref.eps == e)].iloc[0]
                        v, pp, nn = r.mean_diff, r.n_positive, r.n_negative
                    else:
                        r = new[(new.split == sp) & (new.op == op) & (new.eps == e)].iloc[0]
                        v, pp, nn = r["diff"], r.seeds_pos, r.seeds_neg
                    cells.append(f"{v:+.3f} ({int(pp)}/{int(nn)})")
                L.append(f"{DSN[ds] if j == 0 and i == 0 else ''} & {lab if i == 0 else ''} & {e:g} & " + " & ".join(cells) + " \\\\")
            if not (ds == "ciciot" and j == len(SCH[ds]) - 1):
                L.append("\\cmidrule(lr){2-7}" if j < len(SCH[ds]) - 1 else "\\midrule")
    write("tab_r1_indep", "\\begin{tabular}{lllcccc}\n\\toprule\nDataset & Partitions & $\\epsilon_{\\mathrm{oh}}$ & "
          "$\\tau=0.5$ & 1\\% FPR & 5\\% FPR & 10\\% FPR \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_defctl():
    d = pd.read_csv(os.path.join(AGG, "defctl_per_seed.csv"))
    d = d[d.alpha == 0.01]
    V = ["plain", "DUP-AUG", "RAND-AUG", "EAT"]
    L = []
    for ds in ["cic2017", "unsw", "ciciot"]:
        for i, m in enumerate(MOD):
            x = d[(d.dataset == ds) & (d.model == m)]
            g = x.groupby("variant")
            asr = g["asr_1.0"].mean(); rd = g["rd_1.0"].mean(); fpr = g["fpr_test"].mean(); rec = g["rec_test"].mean()
            p = x.pivot(index="seed", columns="variant", values="asr_1.0")
            low = {c: int((p["EAT"] < p[c]).sum()) for c in ["plain", "DUP-AUG", "RAND-AUG"]}
            L.append(f"{DSN[ds] if i == 0 else ''} & {MN[m]} & " + " & ".join(f"{asr[v]:.3f}" for v in V) +
                     f" & {low['plain']}/{low['DUP-AUG']}/{low['RAND-AUG']} & {rd['plain']:.3f} / {rd['EAT']:.3f} & "
                     f"{fpr['plain']:.3f} / {fpr['EAT']:.3f} & {rec['plain']:.3f} / {rec['EAT']:.3f} \\\\")
        if ds != "ciciot":
            L.append("\\midrule")
    write("tab_r1_defctl", "\\begin{tabular}{llcccccccc}\n\\toprule\n & & \\multicolumn{4}{c}{$\\mathrm{ASR}_R$ at $\\epsilon_{\\mathrm{oh}}=1$} & "
          "Seeds EAT lower & Robust detection & Test FPR & Test recall \\\\\n\\cmidrule(lr){3-6}\nDataset & Detector & plain & DUP-AUG & RAND-AUG & EAT & "
          "(plain/DUP/RAND) & plain / EAT & plain / EAT & plain / EAT \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_dagree():
    d = pd.read_csv(os.path.join(AGG, "decision_agreement.csv"))
    TH = [("tau=0.5", "$\\tau=0.5$"), ("FPR=1% (val)", "1\\% FPR"), ("q25 of original scores", "$q_{0.25}$"),
          ("q50 of original scores", "$q_{0.50}$"), ("q75 of original scores", "$q_{0.75}$")]
    L = []
    for m in MOD:
        x = d[d.model == m]
        cells = []
        for t, _ in TH:
            y = x[x.threshold == t]
            cells.append(f"{y.agree.mean():.3f} ({y.agree.min():.3f})")
            if t in ("tau=0.5", "FPR=1% (val)"):
                cells[-1] += f" [{y.alert_analytic.mean():.2f}]"
        L.append(f"{MN[m]} & {x.seed.nunique()} & {x.spearman.mean():.3f} & " + " & ".join(cells) + " \\\\")
    write("tab_r1_dagree", "\\begin{tabular}{lcc" + "c" * len(TH) + "}\n\\toprule\nDetector & Seeds & Spearman & " +
          " & ".join(h for _, h in TH) + " \\\\\n\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    tab_fpr(); tab_delta(); tab_pop(); tab_feas(); tab_overlap(); tab_checker(); tab_strata(); tab_indep(); tab_defctl(); tab_dagree()
    print("written")
