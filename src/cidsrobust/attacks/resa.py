"""RESA: Realisable Edit-Space Attack (proposed), its grid oracle and a random-search baseline.

The attacker searches the low-dimensional edit vector e of a schema (padding,
appended forward packets, spacing, TTL) under a traffic-overhead budget eps. Every
candidate flow is produced by `schema.apply_edits`, so all dependent features are
recomputed and every candidate is realisable by construction. Only model scores
are used, hence the same queries are issued to tree ensembles and neural networks.

Phases (per flow, batched over flows):
  1. scrambled Sobol initial design over the normalised edit cube, projected onto
     the budget;
  2. (1+lambda) evolution strategy with per-flow step-size adaptation (1/5 rule);
  3. overhead minimisation: for successful flows, a bisection along the ray to the
     zero edit returns the smallest scaling that still evades.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EditResult:
    X_adv: np.ndarray
    E: np.ndarray
    p: np.ndarray
    overhead: np.ndarray
    queries: np.ndarray


def _scalable(schema):
    es = schema.edit_space
    m = np.ones(es.dim, bool)
    for j, n in enumerate(es.names):
        if n.startswith("ttl"):
            m[j] = False
    return m


def _anchor(schema):
    """Edit vector representing 'no change' for the scalable components."""
    es = schema.edit_space
    a = es.low.copy()
    for j, n in enumerate(es.names):
        if n == "ttl_shift":
            a[j] = 0.0
    return a


def project_budget(schema, X0, E, eps, iters=12):
    """Scale scalable components towards the anchor until overhead <= eps."""
    E = schema.feasible_edits(X0, E)
    oh = schema.overhead(X0, E)
    bad = oh > eps
    if not bad.any():
        return E
    sc, anc = _scalable(schema), _anchor(schema)
    lo = np.zeros(bad.sum())
    hi = np.ones(bad.sum())
    Eb = E[bad]
    Xb = X0[bad]
    for _ in range(iters):
        mid = (lo + hi) / 2
        Em = Eb.copy()
        Em[:, sc] = anc[sc] + mid[:, None] * (Eb[:, sc] - anc[sc])
        ok = schema.overhead(Xb, schema.feasible_edits(Xb, Em)) <= eps
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    Em = Eb.copy()
    Em[:, sc] = anc[sc] + lo[:, None] * (Eb[:, sc] - anc[sc])
    Em = schema.feasible_edits(Xb, Em)
    # integer rounding can push the overhead slightly above eps: floor scalable integers
    still = schema.overhead(Xb, Em) > eps
    if still.any():
        ints = schema.edit_space.integer & sc
        Em[np.ix_(still, ints)] = np.maximum(np.floor(Em[np.ix_(still, ints)] - 1), schema.edit_space.low[ints])
        Em = schema.feasible_edits(Xb, Em)
        still = schema.overhead(Xb, Em) > eps
        Em[still] = np.where(sc, anc, Em[still])
    E[bad] = Em
    return E


def _eval(proba, schema, X0, E, relax=()):
    Xe = schema.apply_edits(X0, E, relax)
    return proba(Xe), Xe


def resa(proba, schema, X0, eps, queries=500, seed=0, thresh=0.5, lam=8, n_init=None,
         use_init=True, use_es=True, use_min=True, relax=()):
    rng = np.random.default_rng(seed)
    es = schema.edit_space
    n, m = len(X0), es.dim
    span = es.high - es.low
    span = np.where(span > 0, span, 1.0)   # fixed components (ablation A4) have zero range
    used = np.zeros(n, int)
    E0 = np.tile(_anchor(schema), (n, 1))
    p_best, _ = _eval(proba, schema, X0, E0, relax)
    used += 1
    E_best = E0.copy()
    U_best = (E0 - es.low) / span

    # phase 1: Sobol initial design
    n_init = n_init or max(8, min(64, queries // 4))
    if use_init:
        from scipy.stats import qmc
        U = qmc.Sobol(m, scramble=True, seed=seed).random(n_init)
    else:
        U = rng.random((n_init, m))
    for u in U:
        E = project_budget(schema, X0, np.tile(es.low + u * span, (n, 1)), eps)
        p, _ = _eval(proba, schema, X0, E, relax)
        used += 1
        better = p < p_best
        p_best[better], E_best[better] = p[better], E[better]
        U_best[better] = (E[better] - es.low) / span

    # phase 2: (1+lambda)-ES with per-flow step sizes
    sigma = np.full(n, 0.2)
    reserve = 8 if use_min else 0
    while True:
        active = (p_best >= thresh) & (used + lam + reserve <= queries)
        if not active.any():
            break
        idx = np.where(active)[0]
        imp = np.zeros(len(idx))
        for _ in range(lam):
            if use_es:
                Uc = np.clip(U_best[idx] + sigma[idx, None] * rng.standard_normal((len(idx), m)), 0, 1)
            else:
                Uc = rng.random((len(idx), m))
            E = project_budget(schema, X0[idx], es.low + Uc * span, eps)
            p, _ = _eval(proba, schema, X0[idx], E, relax)
            used[idx] += 1
            better = p < p_best[idx]
            imp += better
            sel = idx[better]
            p_best[sel], E_best[sel] = p[better], E[better]
            U_best[sel] = (E[better] - es.low) / span
        rate = imp / lam
        sigma[idx] = np.clip(np.where(rate >= 0.2, sigma[idx] * 1.5, sigma[idx] * 0.8), 0.01, 0.5)

    # phase 3: overhead minimisation for successful flows
    if use_min:
        succ = np.where(p_best < thresh)[0]
        if len(succ):
            sc, anc = _scalable(schema), _anchor(schema)
            lo, hi = np.zeros(len(succ)), np.ones(len(succ))
            Eb = E_best[succ].copy()
            for _ in range(min(reserve, 8)):
                mid = (lo + hi) / 2
                Em = Eb.copy()
                Em[:, sc] = anc[sc] + mid[:, None] * (Eb[:, sc] - anc[sc])
                Em = schema.feasible_edits(X0[succ], Em)
                p, _ = _eval(proba, schema, X0[succ], Em, relax)
                used[succ] += 1
                ok = p < thresh
                hi = np.where(ok, mid, hi)
                lo = np.where(ok, lo, mid)
            Em = Eb.copy()
            Em[:, sc] = anc[sc] + hi[:, None] * (Eb[:, sc] - anc[sc])
            Em = schema.feasible_edits(X0[succ], Em)
            p, _ = _eval(proba, schema, X0[succ], Em, relax)
            keep = p < thresh
            E_best[succ[keep]] = Em[keep]
            p_best[succ[keep]] = p[keep]

    X_adv = schema.apply_edits(X0, E_best, relax)
    return EditResult(X_adv, E_best, p_best, schema.overhead(X0, E_best), used)


def random_search(proba, schema, X0, eps, queries=500, seed=0, thresh=0.5):
    return resa(proba, schema, X0, eps, queries, seed, thresh, use_init=False, use_es=False, use_min=False)


def grid_oracle(proba, schema, X0, eps, points=None, chunk_rows=100_000):
    """Exhaustive evaluation of the edit grid (projected onto the budget). Exact worst
    case at grid resolution, identical for every model family."""
    G = schema.edit_space.grid(points)
    n = len(X0)
    p_best = np.full(n, np.inf)
    E_best = np.tile(_anchor(schema), (n, 1))
    per = max(1, chunk_rows // len(G))
    for i in range(0, n, per):
        Xi = X0[i:i + per]
        k = len(Xi)
        Xr = np.repeat(Xi, len(G), 0)
        Er = project_budget(schema, Xr, np.tile(G, (k, 1)), eps)
        p = proba(schema.apply_edits(Xr, Er)).reshape(k, len(G))
        j = p.argmin(1)
        p_best[i:i + k] = p[np.arange(k), j]
        E_best[i:i + k] = Er.reshape(k, len(G), -1)[np.arange(k), j]
    X_adv = schema.apply_edits(X0, E_best)
    return EditResult(X_adv, E_best, p_best, schema.overhead(X0, E_best), np.full(n, len(G)))
