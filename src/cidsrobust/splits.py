"""independent test partitions.

Loaders that keep capture metadata, and three alternative partitioning schemes:

  group  : capture segments held apart. CIC-IDS2017: 5-minute windows of each capture day
           (attacks are scheduled bursts, so session or host-pair groups would put whole classes
           into one partition). CIC-IoT2023: blocks of 1,000 consecutive windows of each per-pcap
           CSV file (many classes come from a single pcap). Stratified group 5-fold: fold 0 is the
           test partition; validation is one of eight stratified group folds of the remainder.
  chrono : within each capture (day / pcap file) rows are ordered in time; the first 70 % are
           training, the next 10 % validation and the last 20 % test. Classes that do not occur in
           the training partition are reported separately (new categories).
  dedup  : UNSW-NB15 official partitions with exact duplicates removed within each partition and
           test records whose feature vector occurs in the training partition removed; per seed the
           test partition is a stratified 80 % subsample so that seeds do not share one test set.

`overlap()` measures cross-partition overlap (exact feature-vector duplicates) for any split.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from .data import DATA_DIR, Dataset, _cap_stratified

DAY = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4}


def load_cic2017_meta(schema) -> Dataset:
    cache = os.path.join(DATA_DIR, "cic2017_meta.parquet")
    if not os.path.exists(cache):
        from .data import load_cic2017
        load_cic2017(schema)                                    # downloads and extracts the archive
        parts = []
        for f in sorted(glob.glob(os.path.join(DATA_DIR, "cic2017_raw", "**", "*.csv"), recursive=True)):
            day = DAY[os.path.basename(f).split(".")[0].lower()]
            d = pd.read_csv(f, usecols=schema.features + ["Label", "Timestamp"])
            d = d[~d["Label"].str.contains("Attempted")]
            d["_day"] = day
            d["_t"] = (pd.to_datetime(d["Timestamp"]) - pd.Timestamp("1970-01-01")).dt.total_seconds()
            parts.append(d.drop(columns=["Timestamp"]))
        df = pd.concat(parts, ignore_index=True)
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=schema.features + ["Label"])
        df = df.sort_values(["_day", "_t"], kind="stable")
        df = df.drop_duplicates(subset=schema.features + ["Label"], keep="first").reset_index(drop=True)
        t0 = df.groupby("_day")["_t"].transform("min")
        df["_group"] = df["_day"] * 100000 + ((df["_t"] - t0) // 300).astype(np.int64)
        df.to_parquet(cache)
    df = pd.read_parquet(cache)
    ds = Dataset("cic2017", df[schema.features].to_numpy(np.float64), (df["Label"] != "BENIGN").to_numpy(np.int64),
                 df["Label"].astype(str).to_numpy(), list(schema.features))
    ds.groups = df["_group"].to_numpy(np.int64)
    ds.capture = df["_day"].to_numpy(np.int64)
    ds.order = df["_t"].to_numpy(np.float64)
    return ds


def load_ciciot_meta(schema, per_class=15000, benign=150000, seed=0, block=1000) -> Dataset:
    """Same sampling rule as data.load_ciciot (files in a seeded order until 1.5 x cap rows), but the file and
    the row position are kept and the per-class cap is applied as a contiguous prefix per file, so that
    capture segments stay intact."""
    cache = os.path.join(DATA_DIR, "ciciot_meta.parquet")
    if not os.path.exists(cache):
        os.makedirs(DATA_DIR, exist_ok=True)
        from huggingface_hub import HfApi, hf_hub_download
        files = [s.rfilename for s in HfApi().dataset_info("bencorn/CIC-IoT-2023", files_metadata=True).siblings
                 if s.rfilename.endswith(".csv") and "MERGED" not in s.rfilename]
        byc = {}
        for f in files:
            parts = f.split("/")
            if len(parts) >= 3:
                byc.setdefault(parts[-2], []).append(f)
        rng = np.random.default_rng(seed)
        frames, fid = [], 0
        for c, fl in sorted(byc.items()):
            name = "BENIGN" if c.lower().startswith("benign") else c
            cap = benign if name == "BENIGN" else per_class
            fl = list(np.array(fl)[rng.permutation(len(fl))])
            got, n = [], 0
            for f in fl:
                d = pd.read_csv(hf_hub_download("bencorn/CIC-IoT-2023", f, repo_type="dataset"))
                d = d[[x for x in schema.features if x in d.columns]].copy()
                d["_row"] = np.arange(len(d))
                d["_file"] = fid
                fid += 1
                d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=schema.features)
                d = d.drop_duplicates(subset=schema.features, keep="first")
                got.append(d)
                n += len(d)
                if n >= cap * 1.5:
                    break
            k = len(got)
            take = [g.iloc[: int(np.ceil(cap / k))] for g in got] if sum(len(g) for g in got) > cap else got
            d = pd.concat(take, ignore_index=True)
            d["Label"] = name
            frames.append(d)
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(cache)
    df = pd.read_parquet(cache)
    ds = Dataset("ciciot", df[schema.features].to_numpy(np.float64), (df["Label"] != "BENIGN").to_numpy(np.int64),
                 df["Label"].astype(str).to_numpy(), list(schema.features))
    ds.capture = df["_file"].to_numpy(np.int64)
    ds.order = df["_row"].to_numpy(np.float64)
    ds.groups = ds.capture * 100000 + (df["_row"].to_numpy(np.int64) // block)
    return ds


def load_meta(name, schema) -> Dataset:
    if name == "cic2017":
        return load_cic2017_meta(schema)
    if name == "ciciot":
        return load_ciciot_meta(schema)
    from .data import load_unsw
    return load_unsw(schema)


def _strat(cls):
    u, cnt = np.unique(cls, return_counts=True)
    return np.where(np.isin(cls, u[cnt < 10]), "__rare__", cls)


def split_mode(ds: Dataset, seed: int, mode: str, train_cap=200_000, test_cap=200_000):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(ds.y))
    info = {}
    if mode == "group":
        from sklearn.model_selection import StratifiedGroupKFold
        st = _strat(ds.cls)
        f = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        trv, te = next(iter(f.split(idx, st, ds.groups)))
        g = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
        a, b = next(iter(g.split(trv, st[trv], ds.groups[trv])))
        tr, va = trv[a], trv[b]
        info["shared_groups"] = int(len(np.intersect1d(ds.groups[tr], ds.groups[te])))
    elif mode == "chrono":
        tr, va, te = [], [], []
        for c in np.unique(ds.capture):
            ic = idx[ds.capture == c]
            ic = ic[np.argsort(ds.order[ic], kind="stable")]
            n = len(ic)
            tr.append(ic[: int(0.7 * n)]); va.append(ic[int(0.7 * n): int(0.8 * n)]); te.append(ic[int(0.8 * n):])
        tr, va, te = (np.concatenate(x) for x in (tr, va, te))
    elif mode == "dedup":
        from sklearn.model_selection import train_test_split
        X = pd.DataFrame(ds.X)
        key = pd.util.hash_pandas_object(X, index=False).to_numpy()
        trv = idx[~ds.official_test]
        te = idx[ds.official_test]
        trv = trv[~pd.Series(key[trv]).duplicated().to_numpy()]
        te = te[~pd.Series(key[te]).duplicated().to_numpy()]
        n_before = len(te)
        te = te[~np.isin(key[te], key[trv])]
        info.update(test_after_dedup=int(n_before), test_removed_cross=int(n_before - len(te)))
        st = _strat(ds.cls)
        te, _ = train_test_split(te, train_size=0.8, random_state=seed, stratify=st[te])
        tr, va = train_test_split(trv, test_size=0.125, random_state=seed, stratify=st[trv])
    else:
        raise ValueError(mode)
    tr = _cap_stratified(np.sort(tr), ds.cls, train_cap, rng)
    va = _cap_stratified(np.sort(va), ds.cls, max(train_cap // 7, 1000), rng)
    te = _cap_stratified(np.sort(te), ds.cls, test_cap, rng)
    info["classes_test_not_in_train"] = sorted(set(np.unique(ds.cls[te])) - set(np.unique(ds.cls[tr])))
    return tr, va, te, info


def overlap(X, tr, te):
    """Fraction of test rows whose exact feature vector occurs in the training partition."""
    key = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
    return float(np.isin(key[te], key[tr]).mean())


def class_counts(cls, ii):
    return {str(k): int(v) for k, v in zip(*np.unique(cls[ii], return_counts=True))}
