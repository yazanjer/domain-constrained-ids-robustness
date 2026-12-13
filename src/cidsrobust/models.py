"""Detectors with a uniform interface on raw features.

Every detector exposes `proba(X_raw) -> P(malicious)`; neural detectors also expose
`logit_t(X_raw_tensor)` so gradient attacks differentiate through the internal
preprocessing (signed log1p + standardisation + one-hot of categorical columns).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None


def _device():
    return "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"


# ----------------------------------------------------------------------------
# tree ensembles
# ----------------------------------------------------------------------------
class TreeDetector:
    kind = "tree"

    def __init__(self, name: str, params: Optional[dict] = None, seed: int = 0, n_jobs: int = -1):
        self.name, self.seed, self.n_jobs = name, seed, n_jobs
        self.params = params or {}
        self.model = None

    def _make(self):
        p = dict(self.params)
        if self.name == "xgb":
            import xgboost as xgb
            base = dict(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.9,
                        colsample_bytree=0.9, tree_method="hist", eval_metric="logloss")
            base.update(p)
            return xgb.XGBClassifier(random_state=self.seed, n_jobs=self.n_jobs, **base)
        if self.name == "lgbm":
            import lightgbm as lgb
            # reg_lambda=1 (the XGBoost default): without L2 the leaf values diverge on
            # near-separable flow data (raw scores ~1e6, test AUC 0.75 on CIC-IDS2017).
            base = dict(n_estimators=300, num_leaves=63, learning_rate=0.1, subsample=0.9,
                        subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0, verbose=-1)
            base.update(p)
            return lgb.LGBMClassifier(random_state=self.seed, n_jobs=self.n_jobs, **base)
        if self.name == "rf":
            from sklearn.ensemble import RandomForestClassifier
            base = dict(n_estimators=200, max_depth=20, min_samples_leaf=2, max_features="sqrt")
            base.update(p)
            return RandomForestClassifier(random_state=self.seed, n_jobs=self.n_jobs, **base)
        if self.name == "groot":
            from groot.model import GrootRandomForestClassifier
            base = dict(n_estimators=50, max_depth=10, min_samples_leaf=2)
            eps = p.pop("attack_model")
            base.update(p)
            return GrootRandomForestClassifier(attack_model=eps, random_state=self.seed, n_jobs=self.n_jobs, **base)
        raise ValueError(self.name)

    def fit(self, X, y, Xv=None, yv=None, sample_weight=None):
        self.model = self._make()
        t = time.time()
        if sample_weight is not None and self.name != "groot":
            self.model.fit(X, y, sample_weight=sample_weight)
        else:
            self.model.fit(X, y)
        self.fit_seconds = time.time() - t
        return self

    def proba(self, X):
        return self.model.predict_proba(np.asarray(X, float))[:, 1]


# ----------------------------------------------------------------------------
# neural detectors
# ----------------------------------------------------------------------------
class Pre(nn.Module if torch is not None else object):
    """Differentiable preprocessing: signed log1p, standardisation, one-hot categoricals."""

    def __init__(self, X: np.ndarray, cat_idx: Sequence[int] = (), max_vocab: int = 32):
        super().__init__()
        self.cat_idx = list(cat_idx)
        self.num_idx = [i for i in range(X.shape[1]) if i not in self.cat_idx]
        Z = np.sign(X[:, self.num_idx]) * np.log1p(np.abs(X[:, self.num_idx]))
        mu, sd = Z.mean(0), Z.std(0) + 1e-6
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))
        self.vocabs = []
        for j in self.cat_idx:
            vals, cnt = np.unique(X[:, j], return_counts=True)
            self.vocabs.append(vals[np.argsort(-cnt)][:max_vocab - 1])
        self.cat_card = [len(v) + 1 for v in self.vocabs]

    def num(self, x):
        z = torch.sign(x[:, self.num_idx]) * torch.log1p(torch.abs(x[:, self.num_idx]))
        return (z - self.mu) / self.sd

    def cat_codes(self, x):
        if not self.cat_idx:
            return None
        cols = []
        for j, vocab in zip(self.cat_idx, self.vocabs):
            v = torch.tensor(vocab, dtype=x.dtype, device=x.device)
            eq = (x[:, j:j + 1] == v[None, :])
            code = torch.where(eq.any(1), eq.float().argmax(1) + 1, torch.zeros_like(eq[:, 0], dtype=torch.long))
            cols.append(code.long())
        return torch.stack(cols, 1)

    def onehot(self, x):
        codes = self.cat_codes(x)
        if codes is None:
            return self.num(x)
        oh = [torch.nn.functional.one_hot(codes[:, i], c).float() for i, c in enumerate(self.cat_card)]
        return torch.cat([self.num(x)] + oh, 1)


class MLPNet(nn.Module if torch is not None else object):
    def __init__(self, pre: Pre, hidden=(256, 256, 128), dropout=0.1):
        super().__init__()
        self.pre = pre
        d_in = len(pre.num_idx) + sum(pre.cat_card)
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(self.pre.onehot(x)).squeeze(-1)


class FTNet(nn.Module if torch is not None else object):
    def __init__(self, pre: Pre, n_blocks=3, d_block=128, heads=8, dropout=0.1):
        super().__init__()
        from rtdl_revisiting_models import FTTransformer
        self.pre = pre
        self.ft = FTTransformer(
            n_cont_features=len(pre.num_idx), cat_cardinalities=pre.cat_card, d_out=1,
            n_blocks=n_blocks, d_block=d_block, attention_n_heads=heads,
            attention_dropout=dropout, ffn_d_hidden=None, ffn_d_hidden_multiplier=4 / 3,
            ffn_dropout=dropout, residual_dropout=0.0)

    def forward(self, x):
        return self.ft(self.pre.num(x), self.pre.cat_codes(x)).squeeze(-1)


class NNDetector:
    kind = "nn"

    def __init__(self, name: str, params: Optional[dict] = None, seed: int = 0, cat_idx: Sequence[int] = ()):
        self.name, self.seed, self.cat_idx = name, seed, list(cat_idx)
        self.params = dict(epochs=20, batch=1024, lr=1e-3, wd=1e-5, patience=4)
        if name == "ft":
            self.params.update(epochs=12, batch=512, lr=3e-4)
        self.params.update(params or {})
        self.net = None
        self.dev = _device()

    def _build(self, X):
        torch.manual_seed(self.seed)
        pre = Pre(X, self.cat_idx)
        if self.name == "mlp":
            return MLPNet(pre, hidden=self.params.get("hidden", (256, 256, 128)),
                          dropout=self.params.get("dropout", 0.1))
        return FTNet(pre, n_blocks=self.params.get("n_blocks", 3), d_block=self.params.get("d_block", 128),
                     dropout=self.params.get("dropout", 0.1))

    def fit(self, X, y, Xv=None, yv=None, adv_fn=None, sample_weight=None):
        """adv_fn(net, xb, yb) -> xb_adv lets defences inject on-the-fly adversarial batches."""
        from sklearn.metrics import roc_auc_score
        P = self.params
        self.net = self._build(X).to(self.dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=P["lr"], weight_decay=P["wd"])
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        pos = float(y.mean())
        pw = torch.tensor((1 - pos) / max(pos, 1e-6), device=self.dev).clamp(max=10.0)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = -1.0, None, 0
        t0 = time.time()
        for ep in range(P["epochs"]):
            self.net.train()
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), P["batch"]):
                idx = perm[i:i + P["batch"]]
                xb, yb = Xt[idx].to(self.dev), yt[idx].to(self.dev)
                if adv_fn is not None:
                    xb = adv_fn(self.net, xb, yb)
                    self.net.train()
                loss = lossf(self.net(xb), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if Xv is not None:
                auc = roc_auc_score(yv, self.proba(Xv))
                if auc > best + 1e-5:
                    best, best_state, bad = auc, copy.deepcopy(self.net.state_dict()), 0
                else:
                    bad += 1
                    if bad >= P["patience"]:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.fit_seconds = time.time() - t0
        self.net.eval()
        return self

    def logit_t(self, x):
        return self.net(x)

    @torch.no_grad()
    def proba(self, X, bs: int | None = None):
        bs = bs or (1024 if self.name == "ft" else 8192)
        self.net.eval()
        out = []
        for i in range(0, len(X), bs):
            xb = torch.tensor(np.asarray(X[i:i + bs]), dtype=torch.float32, device=self.dev)
            out.append(torch.sigmoid(self.net(xb)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def make_detector(name: str, seed: int, cat_idx=(), params=None):
    if name in ("xgb", "lgbm", "rf", "groot"):
        return TreeDetector(name, params, seed)
    return NNDetector(name, params, seed, cat_idx)


# Small, fixed tuning grids (validation ROC-AUC on a 50k subsample, seed 0 only).
GRIDS: Dict[str, List[dict]] = {
    "xgb": [dict(max_depth=d, learning_rate=lr) for d in (6, 10) for lr in (0.05, 0.2)],
    "lgbm": [dict(num_leaves=nl, learning_rate=lr) for nl in (31, 127) for lr in (0.05, 0.2)],
    "rf": [dict(max_depth=d, min_samples_leaf=m) for d in (16, None) for m in (1, 4)],
    "mlp": [dict(hidden=h, dropout=dp) for h in ((256, 128), (512, 256, 128)) for dp in (0.0, 0.2)],
    "ft": [dict(d_block=db, n_blocks=nb) for db in (64, 128) for nb in (2, 3)],
}
