"""Model-independent standardised space used by the T0 / T1 threat models.

u = sign(x) log1p|x|, z = (u - mu) / sd, fitted on the training split. An L_inf ball
of radius eps in z defines T0 for every model family alike; the map is invertible,
so tree ensembles receive the same raw-space points as neural networks.
"""
from __future__ import annotations

import numpy as np


class ZSpace:
    def __init__(self, X_train: np.ndarray, cat_idx=()):
        u = np.sign(X_train) * np.log1p(np.abs(X_train))
        self.mu = u.mean(0)
        self.sd = u.std(0) + 1e-6
        self.lo = u.min(0)
        self.hi = u.max(0)
        self.cat_idx = list(cat_idx)

    def to_z(self, X):
        u = np.sign(X) * np.log1p(np.abs(X))
        return (u - self.mu) / self.sd

    def from_z(self, Z):
        u = Z * self.sd + self.mu
        u = np.clip(u, self.lo, self.hi)
        X = np.sign(u) * np.expm1(np.abs(u))
        if self.cat_idx:
            X[:, self.cat_idx] = np.round(X[:, self.cat_idx])
        return X

    def to_z_t(self, X):
        import torch
        mu = torch.tensor(self.mu, dtype=X.dtype, device=X.device)
        sd = torch.tensor(self.sd, dtype=X.dtype, device=X.device)
        return (torch.sign(X) * torch.log1p(torch.abs(X)) - mu) / sd

    def from_z_t(self, Z):
        import torch
        mu = torch.tensor(self.mu, dtype=Z.dtype, device=Z.device)
        sd = torch.tensor(self.sd, dtype=Z.dtype, device=Z.device)
        lo = torch.tensor(self.lo, dtype=Z.dtype, device=Z.device)
        hi = torch.tensor(self.hi, dtype=Z.dtype, device=Z.device)
        u = torch.max(torch.min(Z * sd + mu, hi), lo)
        X = torch.sign(u) * torch.expm1(torch.abs(u))
        if self.cat_idx:
            X = X.clone()
            X[:, self.cat_idx] = torch.round(X[:, self.cat_idx]).detach()
        return X

    def finalize(self, X0, Xadv, mask=None, integer_idx=()):
        """Restore categorical/immutable columns, round integer columns."""
        X = Xadv.copy()
        keep = np.zeros(X.shape[1], bool)
        keep[self.cat_idx] = True
        if mask is not None:
            keep |= ~mask
        X[:, keep] = X0[:, keep]
        if len(integer_idx):
            X[:, list(integer_idx)] = np.round(X[:, list(integer_idx)])
        return X
