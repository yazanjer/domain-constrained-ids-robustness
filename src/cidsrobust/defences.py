"""Defences.

RESA-AT (proposed): iterative edit-space augmentation, the same procedure for tree
ensembles and neural networks: train -> craft realisable adversarial flows for a
sample of malicious training flows with RESA -> add them with the malicious label ->
retrain from scratch. Rounds and budgets are identical across model families.

PGD-AT (neural baseline): on-the-fly L_inf PGD in the shared z-space (T0).
GROOT (tree baseline): robust random forest of Vos & Verwer trained on z-space features
with an L_inf attack model (T0).
"""
from __future__ import annotations

import numpy as np

from .attacks.resa import resa


def resa_at(make_det, schema, Xtr, ytr, Xv, yv, pool_idx, eps, rounds=2, n_aug=5000, queries=150, seed=0, log=print):
    rng = np.random.default_rng(seed)
    det = make_det().fit(Xtr, ytr, Xv, yv)
    Xa, ya = Xtr, ytr
    for r in range(rounds):
        pick = rng.choice(pool_idx, min(n_aug, len(pool_idx)), replace=False)
        res = resa(det.proba, schema, Xtr[pick], eps, queries=queries, seed=seed + 17 * r)
        asr = float(np.mean(res.p < 0.5))
        log(f"RESA-AT round {r}: train-pool ASR {asr:.3f}")
        Xa = np.concatenate([Xa, res.X_adv])
        ya = np.concatenate([ya, np.ones(len(res.X_adv), ya.dtype)])
        det = make_det().fit(Xa, ya, Xv, yv)
    return det


def pgd_adv_fn(zs, eps, steps=5, frac=0.5):
    """On-the-fly PGD (T0) for malicious rows of each batch."""
    import torch

    def fn(net, xb, yb):
        mal = (yb > 0.5).nonzero().squeeze(-1)
        if len(mal) == 0:
            return xb
        mal = mal[torch.randperm(len(mal), device=mal.device)[: max(1, int(frac * len(mal)))]]
        x0 = xb[mal]
        z0 = zs.to_z_t(x0)
        delta = (torch.rand_like(z0) * 2 - 1) * eps
        net.eval()
        alpha = 2.5 * eps / steps
        for _ in range(steps):
            delta.requires_grad_(True)
            logit = net(zs.from_z_t(z0 + delta))
            g, = torch.autograd.grad(logit.sum(), delta)
            delta = (delta.detach() - alpha * g.sign()).clamp(-eps, eps)
        xb = xb.clone()
        xb[mal] = zs.from_z_t(z0 + delta).detach()
        return xb
    return fn


class GrootDetector:
    kind = "tree"
    name = "groot"

    def __init__(self, zs, eps, seed=0, n_train=20000, n_estimators=50, max_depth=10, n_jobs=-1):
        self.zs, self.eps, self.seed, self.n_train = zs, eps, seed, n_train
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth, n_jobs=n_jobs)

    def fit(self, X, y, Xv=None, yv=None):
        import sys, types
        if "numpy.lib.function_base" not in sys.modules:  # groot-trees 0.0.17 imports a numpy<2 path
            shim = types.ModuleType("numpy.lib.function_base")
            shim.iterable = np.iterable
            sys.modules["numpy.lib.function_base"] = shim
        from groot.model import GrootRandomForestClassifier
        rng = np.random.default_rng(self.seed)
        if len(X) > self.n_train:
            idx = np.concatenate([rng.choice(np.where(y == c)[0], min((y == c).sum(), self.n_train // 2), replace=False)
                                  for c in (0, 1)])
            X, y = X[idx], y[idx]
        Z = self.zs.to_z(X)
        am = [0.0 if j in self.zs.cat_idx else self.eps for j in range(Z.shape[1])]
        self.model = GrootRandomForestClassifier(attack_model=am, random_state=self.seed, **self.kw)
        self.model.fit(Z, y)
        return self

    def proba(self, X):
        return self.model.predict_proba(self.zs.to_z(np.asarray(X, float)))[:, 1]
