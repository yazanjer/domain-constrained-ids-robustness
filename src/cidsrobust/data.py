"""Dataset download, cleaning, caching and seeded splits.

Sources (verified reachable from RunPod on 2026-11-27):
  cic2017 : https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip
  unsw    : Hugging Face dataset Mireu-Lab/UNSW-NB15 (train.csv holds the official 82,332-row
            testing partition and test.csv the official 175,341-row training partition;
            the file names are swapped relative to the official release and are mapped back here)
  ciciot  : Hugging Face dataset bencorn/CIC-IoT-2023 (per-pcap CSV files, class = folder name)
"""
from __future__ import annotations

import glob
import os
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/cidsrobust_data"))


@dataclass
class Dataset:
    name: str
    X: np.ndarray          # raw features (float64)
    y: np.ndarray          # 1 = malicious
    cls: np.ndarray        # class name (str)
    features: list
    official_test: np.ndarray | None = None   # bool mask for datasets with a fixed test partition


def _clean(df: pd.DataFrame, feats, label_col):
    df = df[feats + [label_col]].replace([np.inf, -np.inf], np.nan).dropna()
    df = df.drop_duplicates()
    return df


# ---------------------------------------------------------------------------
def load_cic2017(schema) -> Dataset:
    cache = os.path.join(DATA_DIR, "cic2017.parquet")
    if not os.path.exists(cache):
        os.makedirs(DATA_DIR, exist_ok=True)
        z = os.path.join(DATA_DIR, "CICIDS2017_improved.zip")
        if not os.path.exists(z):
            import urllib.request
            urllib.request.urlretrieve(
                "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip", z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(os.path.join(DATA_DIR, "cic2017_raw"))
        parts = []
        for f in sorted(glob.glob(os.path.join(DATA_DIR, "cic2017_raw", "**", "*.csv"), recursive=True)):
            d = pd.read_csv(f, usecols=schema.features + ["Label"])
            d = d[~d["Label"].str.contains("Attempted")]
            parts.append(d)
        df = _clean(pd.concat(parts, ignore_index=True), schema.features, "Label")
        df.to_parquet(cache)
    df = pd.read_parquet(cache)
    X = df[schema.features].to_numpy(np.float64)
    cls = df["Label"].astype(str).to_numpy()
    y = (cls != "BENIGN").astype(np.int64)
    return Dataset("cic2017", X, y, cls, list(schema.features))


def load_unsw(schema) -> Dataset:
    cache = os.path.join(DATA_DIR, "unsw.parquet")
    if not os.path.exists(cache):
        os.makedirs(DATA_DIR, exist_ok=True)
        from huggingface_hub import hf_hub_download
        tr = pd.read_csv(hf_hub_download("Mireu-Lab/UNSW-NB15", "test.csv", repo_type="dataset"))   # official train
        te = pd.read_csv(hf_hub_download("Mireu-Lab/UNSW-NB15", "train.csv", repo_type="dataset"))  # official test
        assert len(tr) == 175341 and len(te) == 82332, (len(tr), len(te))
        tr["_official_test"], te["_official_test"] = False, True
        df = pd.concat([tr, te], ignore_index=True)
        for c in ("proto", "service", "state"):
            vocab = {v: i for i, v in enumerate(sorted(df[c].astype(str).unique()))}
            df[c] = df[c].astype(str).map(vocab).astype(float)
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=schema.features + ["attack_cat"])
        df.to_parquet(cache)
    df = pd.read_parquet(cache)
    X = df[schema.features].to_numpy(np.float64)
    cls = df["attack_cat"].astype(str).str.strip().to_numpy()
    y = (cls != "Normal").astype(np.int64)
    return Dataset("unsw", X, y, cls, list(schema.features), df["_official_test"].to_numpy(bool))


def load_ciciot(schema, per_class=15000, benign=150000, seed=0) -> Dataset:
    cache = os.path.join(DATA_DIR, "ciciot.parquet")
    if not os.path.exists(cache):
        os.makedirs(DATA_DIR, exist_ok=True)
        from huggingface_hub import HfApi, hf_hub_download
        files = [s.rfilename for s in HfApi().dataset_info("bencorn/CIC-IoT-2023", files_metadata=True).siblings
                 if s.rfilename.endswith(".csv")]
        byc = {}
        for f in files:
            parts = f.split("/")
            if len(parts) >= 3:
                byc.setdefault(parts[-2], []).append(f)
        rng = np.random.default_rng(seed)
        frames = []
        for c, fl in sorted(byc.items()):
            name = "BENIGN" if c.lower().startswith("benign") else c
            cap = benign if name == "BENIGN" else per_class
            fl = list(np.array(fl)[rng.permutation(len(fl))])
            got = []
            n = 0
            for f in fl:
                d = pd.read_csv(hf_hub_download("bencorn/CIC-IoT-2023", f, repo_type="dataset"))
                d = d[[x for x in schema.features if x in d.columns]]
                got.append(d)
                n += len(d)
                if n >= cap * 1.5:
                    break
            d = pd.concat(got, ignore_index=True)
            d["Label"] = name
            d = _clean(d, schema.features, "Label")
            if len(d) > cap:
                d = d.sample(cap, random_state=seed)
            frames.append(d)
        pd.concat(frames, ignore_index=True).to_parquet(cache)
    df = pd.read_parquet(cache)
    X = df[schema.features].to_numpy(np.float64)
    cls = df["Label"].astype(str).to_numpy()
    y = (cls != "BENIGN").astype(np.int64)
    return Dataset("ciciot", X, y, cls, list(schema.features))


def load_synthetic(schema, n=6000, seed=0) -> Dataset:
    from .schemas.synth_cic import synthetic_dataset
    X, y, cls, _ = synthetic_dataset(n, seed)
    return Dataset("synthetic", X, y, cls, list(schema.features))


def get_schema(name):
    if name in ("cic2017", "synthetic"):
        from .schemas.cic2017 import CIC2017Schema
        return CIC2017Schema()
    if name == "unsw":
        from .schemas.unsw import UNSWSchema
        return UNSWSchema()
    if name == "ciciot":
        from .schemas.ciciot import CICIoTSchema
        return CICIoTSchema()
    raise ValueError(name)


def load(name, schema) -> Dataset:
    return {"cic2017": load_cic2017, "unsw": load_unsw, "ciciot": load_ciciot,
            "synthetic": load_synthetic}[name](schema)


# ---------------------------------------------------------------------------
def _cap_stratified(idx, cls, cap, rng, min_keep=2000, max_small_frac=0.25):
    """Stratified down-sampling to `cap` rows. Rare classes (<= min_keep rows) are kept
    whole as long as together they use at most max_small_frac of the cap; otherwise they
    are down-sampled proportionally (never below 5 rows per class)."""
    if len(idx) <= cap:
        return idx
    keep = []
    classes, counts = np.unique(cls[idx], return_counts=True)
    small = classes[counts <= min_keep]
    small_total = counts[counts <= min_keep].sum()
    f_small = min(1.0, max_small_frac * cap / max(small_total, 1))
    for c in small:
        ic = idx[cls[idx] == c]
        k = max(min(5, len(ic)), int(round(len(ic) * f_small)))
        keep.append(rng.choice(ic, min(k, len(ic)), replace=False))
    rest = idx[~np.isin(cls[idx], small)]
    budget = cap - sum(len(k) for k in keep)
    if budget > 0 and len(rest):
        frac = min(1.0, budget / len(rest))
        for c in np.unique(cls[rest]):
            ic = rest[cls[rest] == c]
            k = max(1, int(round(len(ic) * frac)))
            keep.append(rng.choice(ic, min(k, len(ic)), replace=False))
    return np.sort(np.concatenate(keep))


def split(ds: Dataset, seed: int, train_cap=200_000, test_cap=200_000):
    """Stratified 70/10/20 split (or official test partition + seeded validation)."""
    from sklearn.model_selection import train_test_split
    rng = np.random.default_rng(seed)
    idx = np.arange(len(ds.y))
    strat = ds.cls
    # classes with < 5 samples cannot be stratified; merge them for splitting only
    u, cnt = np.unique(strat, return_counts=True)
    strat = np.where(np.isin(strat, u[cnt < 5]), "__rare__", strat)
    if ds.official_test is not None:
        te = idx[ds.official_test]
        trv = idx[~ds.official_test]
        tr, va = train_test_split(trv, test_size=0.125, random_state=seed, stratify=strat[trv])
    else:
        trv, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=strat)
        tr, va = train_test_split(trv, test_size=0.125, random_state=seed, stratify=strat[trv])
    tr = _cap_stratified(tr, ds.cls, train_cap, rng)
    va = _cap_stratified(va, ds.cls, max(train_cap // 7, 1000), rng)
    te = _cap_stratified(te, ds.cls, test_cap, rng)
    return tr, va, te


def evasion_subset(ds: Dataset, te, schema, n, seed, min_per_class=30):
    """Malicious test flows of the evasion classes, balanced so that every class
    contributes at least min_per_class flows when available."""
    rng = np.random.default_rng(1000 + seed)
    if hasattr(schema, "is_evasion"):
        ev = np.array([schema.is_evasion(c) for c in ds.cls[te]])
    else:
        ev = np.isin(ds.cls[te], list(schema.evasion_classes))
    pool = te[ev & (ds.y[te] == 1) & schema.editable(ds.X[te])]
    if len(pool) <= n:
        return pool
    classes = np.unique(ds.cls[pool])
    take = []
    for c in classes:
        ic = pool[ds.cls[pool] == c]
        take.append(rng.choice(ic, min(len(ic), min_per_class), replace=False))
    taken = np.concatenate(take)
    rest = np.setdiff1d(pool, taken)
    k = n - len(taken)
    if k > 0:
        taken = np.concatenate([taken, rng.choice(rest, min(k, len(rest)), replace=False)])
    return np.sort(taken[:n])
