"""Common interface for dataset schemas.

A schema couples a raw feature table with
  * the attacker-controllable edit space (T2 threat model),
  * the exact/approximate recomputation of dependent features under edits,
  * the feature-space constraint set (T1 threat model), and
  * an independent checker that tests realisability of any adversarial flow.

All arrays are float64 numpy arrays in the *raw* feature space (the units of the
released CSV files). Models consume raw features and apply their own monotone
transforms internally, so attacks never have to invert a preprocessing step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

FAMILIES = ("F1_bytes", "F2_packets", "F3_duration", "F4_protocol", "F5_direction")


@dataclass
class EditSpace:
    names: List[str]
    low: np.ndarray
    high: np.ndarray
    integer: np.ndarray  # bool mask
    grid_points: int = 9

    @property
    def dim(self) -> int:
        return len(self.names)

    def clip(self, E: np.ndarray) -> np.ndarray:
        E = np.clip(E, self.low, self.high)
        E[:, self.integer] = np.round(E[:, self.integer])
        return E

    def grid(self, points: int | None = None) -> np.ndarray:
        p = points or self.grid_points
        axes = []
        for j in range(self.dim):
            if self.integer[j]:
                a = np.unique(np.round(np.linspace(self.low[j], self.high[j], p)))
            else:
                a = np.linspace(self.low[j], self.high[j], p)
            axes.append(a)
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        E = rng.uniform(self.low, self.high, size=(n, self.dim))
        return self.clip(E)


@dataclass
class CheckResult:
    ok: np.ndarray                      # (n,) bool, all families satisfied
    per_family: Dict[str, np.ndarray]   # family -> (n,) bool
    detail: Dict[str, np.ndarray] = field(default_factory=dict)  # rule -> (n,) bool


class Schema:
    """Base class. Subclasses fill the attributes and implement the methods."""

    name: str = "base"
    features: List[str] = []
    label_col: str = "Label"
    benign_label: str = "BENIGN"
    evasion_classes: Sequence[str] = ()
    excluded_classes: Sequence[str] = ()
    immutable: List[str] = []
    edit_space: EditSpace

    # ---- indexing helpers -------------------------------------------------
    def idx(self, col: str) -> int:
        return self._index[col]

    def col(self, X: np.ndarray, name: str) -> np.ndarray:
        return X[:, self._index[name]]

    def setcol(self, X: np.ndarray, name: str, v: np.ndarray) -> None:
        X[:, self._index[name]] = v

    def _build_index(self) -> None:
        self._index = {c: i for i, c in enumerate(self.features)}

    def cat_idx(self):
        return []

    @staticmethod
    def _combine(X, F, F0, rtol=1e-6, atol=1e-9):
        """Merge the analytic recomputation F = g_hat(x, e) with the released record X.
        Where the released value equals the zero-edit recomputation F0 (the record follows the
        extractor definition), the exact recomputed value F is used, which preserves nonlinear
        identities; elsewhere the released value is rescaled by F / F0 (relative form, or the change
        F - F0 is added when the ratio is undefined), so extractor anomalies never act as
        perturbations and the record's relative deviation from each identity is preserved. Only changed entries are clipped at zero
        (released data use -1 sentinels)."""
        exact = np.abs(F0 - X) <= atol + rtol * np.abs(X)
        # inexact entries: preserve the record's relative deviation from the definition where possible
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where((np.abs(F0) > atol) & (X * F0 > 0), X / F0, np.nan)
        upd = np.where(np.isfinite(ratio), F * ratio, X + (F - F0))
        Y = np.where(F == F0, X, np.where(exact, F, upd))
        ch = Y != X
        Y[ch] = np.maximum(Y[ch], 0.0)
        return Y

    # ---- to be implemented ------------------------------------------------
    def editable(self, X: np.ndarray) -> np.ndarray:
        """(n,) bool: flows for which edits are defined (e.g. TCP/UDP only)."""
        raise NotImplementedError

    def apply_edits(self, X: np.ndarray, E: np.ndarray, relax: Sequence[str] = ()) -> np.ndarray:
        """Return X' obtained from X by applying edit vectors E (n, m).

        `relax` lists constraint families whose dependent-feature updates are
        deliberately skipped (ablation A1: what an attacker that ignores that
        family would produce)."""
        raise NotImplementedError

    def overhead(self, X: np.ndarray, E: np.ndarray) -> np.ndarray:
        """Relative traffic overhead of the edits (max of byte and time overhead)."""
        raise NotImplementedError

    def check(self, X0: np.ndarray, X1: np.ndarray) -> CheckResult:
        """Independent realisability checker for adversarial flows X1 derived from X0."""
        raise NotImplementedError

    # ---- feature-space constraints for T1 attacks ---------------------------
    def mutable_mask(self) -> np.ndarray:
        m = np.ones(len(self.features), dtype=bool)
        for c in self.immutable:
            m[self._index[c]] = False
        return m

    def repair(self, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
        """Project a feature-space perturbation back to the closest point that
        satisfies the T1 relational constraints (used by C-PGD/CAPGD/MoEvA2).
        Default: restore immutable features and clip to non-negative."""
        X = X1.copy()
        X = np.where((X < 0) & (X0 >= 0), 0.0, X)   # no negative values where the original was non-negative
        imm = ~self.mutable_mask()
        X[:, imm] = X0[:, imm]
        return X

    def t1_violation(self, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
        """Continuous constraint-violation score (0 = satisfied); MoEvA2 objective."""
        res = self.check(X0, X1)
        v = np.zeros(len(X0))
        for k, ok in res.detail.items():
            v += (~ok).astype(float)
        return v


def rel_close(a: np.ndarray, b: np.ndarray, rtol: float = 1e-3, atol: float = 1e-6) -> np.ndarray:
    return np.abs(a - b) <= atol + rtol * np.maximum(np.abs(a), np.abs(b))


def sums_from_stats(n: np.ndarray, mean: np.ndarray, std: np.ndarray, ddof: int = 1):
    """Recover (sum, sum of squares) from count, mean and standard deviation."""
    s1 = n * mean
    var = std ** 2
    denom = np.maximum(n - ddof, 0)
    s2 = denom * var + n * mean ** 2
    return s1, s2


def stats_from_sums(n: np.ndarray, s1: np.ndarray, s2: np.ndarray, ddof: int = 1):
    """(mean, std) from count, sum and sum of squares; zero where undefined."""
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n > 0, s1 / np.maximum(n, 1), 0.0)
        var = np.where(n > ddof, (s2 - n * mean ** 2) / np.maximum(n - ddof, 1), 0.0)
    var = np.maximum(var, 0.0)
    return mean, np.sqrt(var)
