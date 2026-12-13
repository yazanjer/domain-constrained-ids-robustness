"""class-stratified family comparison and capture-level uncertainty (CPU only).

Grid search at tau = 0.5 and budgets 0.2, 1 and 5 (stored first-run and revision arrays).
  * class-stratified: per dataset, attack class, budget and seed, ASR_R of every detector among the flows of that class it
    detects; family means (trees: XGBoost, LightGBM, RF; deep: MLP, FT-Transformer) and the deep - trees difference;
    in addition the difference after removing the majority class of the evasion set and the class-balanced difference
    (mean over classes with at least 10 flows).
  * capture-level uncertainty: the evaluation flows are mapped to capture segments by their exact feature vector
    (CIC-IDS2017: five-minute windows of a capture day; CIC-IoT2023: per-capture file). The deep - trees difference on the
    intersection of flows detected by all five detectors, pooled over seeds, is bootstrapped over capture segments
    (2,000 resamples). UNSW-NB15 releases no capture metadata in its partition files, so no capture-level interval is
    computed for it.
Usage: python scripts/class_strata.py OUT_DIR MERGED_ROOT
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reanalysis import load  # noqa: E402
from cidsrobust import data as D  # noqa: E402
from cidsrobust import splits as SP  # noqa: E402

MOD = ["xgb", "lgbm", "rf", "mlp", "ft"]
TREE, DEEP = ["xgb", "lgbm", "rf"], ["mlp", "ft"]
DS = ["cic2017", "unsw", "ciciot"]
EPS = (0.2, 1.0, 5.0)
AGG = os.path.join(os.path.dirname(__file__), "..", "experiments", "aggregated", "data_record")


def keyhash(X):
    return pd.util.hash_pandas_object(pd.DataFrame(np.asarray(X, np.float64)), index=False).to_numpy()


def capture_map(name):
    """eval-flow index (row of the cached dataset) -> capture segment id, via exact feature vectors."""
    if name not in ("cic2017", "ciciot"):
        return None, None
    schema = D.get_schema(name)
    ds = D.load(name, schema)
    meta = SP.load_meta(name, schema)
    seg = meta.groups if name == "cic2017" else meta.capture
    m = pd.Series(seg, index=keyhash(meta.X))
    m = m[~m.index.duplicated()]
    return ds, m


def main(out, root):
    os.makedirs(out, exist_ok=True)
    _, arrays = load([root])
    rows, boot = [], []
    for name in DS:
        ds, cmap = capture_map(name)
        pooled = {e: [] for e in EPS}
        for s in range(5):
            info = np.load(os.path.join(AGG, f"{name}_seed{s}_evalinfo.npz"))
            cls = info["cls"]
            seg = None
            if cmap is not None:
                h = keyhash(ds.X[info["ev"]])
                seg = cmap.reindex(h).to_numpy()
            for e in EPS:
                att = "Grid-oracle" if e == 0.2 else "rev-Grid"
                ks = {m: (name, s, m, "none", att, e, "") for m in MOD}
                if not all(k in arrays for k in ks.values()):
                    continue
                det = {m: arrays[ks[m]][0] >= 0.5 for m in MOD}
                succ = {m: det[m] & (arrays[ks[m]][1] < 0.5) & arrays[ks[m]][2] for m in MOD}
                assert len(cls) == len(det["xgb"])
                for c in np.unique(cls):
                    ic = cls == c
                    r = dict(dataset=name, seed=s, eps=e, cls=c, n=int(ic.sum()))
                    for m in MOD:
                        nd = int((det[m] & ic).sum())
                        r[f"asr_{m}"] = float(succ[m][ic].sum() / nd) if nd else np.nan
                        r[f"recall_{m}"] = float(det[m][ic].mean())
                    rows.append(r)
                inter = np.logical_and.reduce([det[m] for m in MOD])
                pooled[e].append(dict(seed=s, inter=inter, succ=succ, seg=seg, cls=cls))
        # capture-level bootstrap on the intersection, pooled over seeds
        for e, lst in pooled.items():
            if not lst:
                continue
            frames = []
            for p in lst:
                ii = np.where(p["inter"])[0]
                f = pd.DataFrame(dict(seed=p["seed"], seg=p["seg"][ii] if p["seg"] is not None else -1,
                                      trees=np.mean([p["succ"][m][ii] for m in TREE], axis=0),
                                      deep=np.mean([p["succ"][m][ii] for m in DEEP], axis=0)))
                frames.append(f)
            f = pd.concat(frames, ignore_index=True)
            f["d"] = f.deep - f.trees
            rec = dict(dataset=name, eps=e, n_flows=len(f), diff=float(f.d.mean()))
            if lst[0]["seg"] is not None:
                f = f.dropna(subset=["seg"])
                g = f.groupby("seg").d.agg(["sum", "count"])
                rng = np.random.default_rng(0)
                idx = rng.integers(0, len(g), size=(2000, len(g)))
                bs = g["sum"].to_numpy()[idx].sum(1) / g["count"].to_numpy()[idx].sum(1)
                rec.update(n_mapped=len(f), n_segments=int(len(g)), max_segment_share=float(g["count"].max() / len(f)),
                           diff_mapped=float(f.d.mean()), ci_lo=float(np.quantile(bs, 0.025)), ci_hi=float(np.quantile(bs, 0.975)))
            boot.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "class_stratified_per_seed.csv"), index=False)
    for k in ("asr", "recall"):
        d[f"{k}_trees"] = d[[f"{k}_{m}" for m in TREE]].mean(axis=1)
        d[f"{k}_deep"] = d[[f"{k}_{m}" for m in DEEP]].mean(axis=1)
    d["diff"] = d.asr_deep - d.asr_trees
    g = d.groupby(["dataset", "eps", "cls"]).agg(n=("n", "mean"), asr_trees=("asr_trees", "mean"), asr_deep=("asr_deep", "mean"),
                                                 diff=("diff", "mean"), recall_trees=("recall_trees", "mean"),
                                                 recall_deep=("recall_deep", "mean"), seeds_pos=("diff", lambda x: int((x > 0).sum())),
                                                 seeds_neg=("diff", lambda x: int((x < 0).sum()))).reset_index()
    g.to_csv(os.path.join(out, "class_stratified_summary.csv"), index=False)
    # majority-class removal and class-balanced difference, per seed then averaged
    summ = []
    for (name, e), x in d.groupby(["dataset", "eps"]):
        maj = x.groupby("cls").n.mean().idxmax()
        majset = {"Portscan", "Infiltration - Portscan"} if name == "cic2017" else {maj}   # port scans form one group
        per = []
        for s, y in x.groupby("seed"):
            w = y.n.to_numpy(float)
            nm = ~y.cls.isin(majset)
            def wmean(col, mask):
                v = y.loc[mask, col].to_numpy(float); ww = w[mask.to_numpy()]
                ok = ~np.isnan(v)
                return float(np.sum(v[ok] * ww[ok]) / np.sum(ww[ok])) if ok.any() else np.nan
            big = y.n >= 10
            per.append(dict(seed=s, all=wmean("diff", y.n > 0), no_majority=wmean("diff", nm),
                            balanced=float(np.nanmean(y.loc[big, "diff"]))))
        per = pd.DataFrame(per)
        summ.append(dict(dataset=name, eps=e, majority_class=" + ".join(sorted(majset)), majority_share=float(x[x.cls.isin(majset)].groupby("seed").n.sum().mean() / x.groupby("seed").n.sum().mean()),
                         diff_all=per["all"].mean(), diff_no_majority=per.no_majority.mean(), diff_class_balanced=per.balanced.mean(),
                         seeds_pos_no_majority=int((per.no_majority > 0).sum()), seeds_pos_balanced=int((per.balanced > 0).sum())))
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out, "majority_and_balanced.csv"), index=False)
    b = pd.DataFrame(boot)
    b.to_csv(os.path.join(out, "capture_bootstrap.csv"), index=False)
    print(summ.round(3).to_string(index=False)); print(b.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
