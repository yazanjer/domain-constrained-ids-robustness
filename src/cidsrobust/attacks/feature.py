"""Feature-space attacks: T0 (unconstrained) and T1 (mutable-mask / constraint-aware).

All attacks return raw-space adversarial points; success is decided afterwards by the
evaluator with the target model, the budget and the realisability checker.
"""
from __future__ import annotations

import contextlib
import signal

import numpy as np

from .space import ZSpace


class AttackTimeout(Exception):
    pass


@contextlib.contextmanager
def time_limit(seconds):
    """Wall-clock limit for one sample (main thread only); the sample is then left unperturbed."""
    if not seconds:
        yield
        return

    def handler(signum, frame):
        raise AttackTimeout()
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# ----------------------------------------------------------------------------
# gradient attacks for neural detectors (white box)
# ----------------------------------------------------------------------------
def pgd(det, zs: ZSpace, X0: np.ndarray, eps: float, steps: int = 50, alpha: float | None = None,
        mask: np.ndarray | None = None, rand_init: bool = True, seed: int = 0, bs: int = 2048):
    """L_inf PGD in z-space minimising the malicious logit. steps=1, rand_init=False -> FGSM."""
    import torch
    alpha = alpha if alpha is not None else (eps if steps == 1 else 2.5 * eps / steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    m = np.ones(X0.shape[1], bool) if mask is None else mask.copy()
    m[zs.cat_idx] = False
    out = []
    for i in range(0, len(X0), bs):
        x0 = torch.tensor(X0[i:i + bs], dtype=torch.float32, device=det.dev)
        z0 = zs.to_z_t(x0)
        mt = torch.tensor(m, device=det.dev).float()
        delta = torch.zeros_like(z0)
        if rand_init:
            delta = (torch.rand(z0.shape, generator=g).to(det.dev) * 2 - 1) * eps * mt
        best = x0.clone()
        best_logit = det.logit_t(x0).detach()
        for _ in range(steps):
            delta.requires_grad_(True)
            x = zs.from_z_t(z0 + delta)
            x = torch.where(mt.bool()[None, :], x, x0)
            logit = det.logit_t(x)
            grad, = torch.autograd.grad(logit.sum(), delta)
            with torch.no_grad():
                delta = (delta - alpha * grad.sign() * mt).clamp(-eps, eps)
                better = logit.detach() < best_logit
                best[better] = x.detach()[better]
                best_logit = torch.minimum(best_logit, logit.detach())
        with torch.no_grad():
            x = zs.from_z_t(z0 + delta)
            x = torch.where(mt.bool()[None, :], x, x0)
            logit = det.logit_t(x)
            better = logit < best_logit
            best[better] = x[better]
        out.append(best.cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def fgsm(det, zs, X0, eps, mask=None):
    return pgd(det, zs, X0, eps, steps=1, rand_init=False, mask=mask)


# ----------------------------------------------------------------------------
# decision-based black box (any model)
# ----------------------------------------------------------------------------
def _single_thread(det):
    """Inside a worker process: make the wrapped tree model predict single-threaded
    (thread start-up dominates the cost of the small query batches of black-box attacks)."""
    for obj in (getattr(det, "model", None),):
        if obj is not None and hasattr(obj, "set_params"):
            try:
                obj.set_params(n_jobs=1)
            except Exception:
                pass


def _benign_init(predict, z0, Zb, m):
    """Starting point for HopSkipJump: the benign pool point closest to z0 (L_inf in z-space) that the
    detector classifies as benign, with immutable/masked coordinates kept at z0. None if no pool point evades."""
    C = np.where(m[None, :], Zb, z0[None, :])
    ok = predict(C)[:, 1] < 0.5
    if not ok.any():
        return None
    C = C[ok]
    return C[np.argmin(np.abs(C - z0[None, :]).max(1))]


def _hsj_chunk(det, zs, Z0, idx, m, max_iter, max_eval, init_eval, seed, per_sample_seconds, in_worker, Zb=None):
    from art.attacks.evasion import HopSkipJump
    from art.estimators.classification import BlackBoxClassifier
    if in_worker:
        _single_thread(det)
    d = Z0.shape[1]

    def predict(Z):
        p = det.proba(zs.from_z(Z))
        return np.stack([1 - p, p], 1)

    clf = BlackBoxClassifier(predict, input_shape=(d,), nb_classes=2,
                             clip_values=(float(np.min(Z0) - 10), float(np.max(Z0) + 10)))
    atk = HopSkipJump(clf, targeted=False, norm=np.inf, max_iter=max_iter, max_eval=max_eval,
                      init_eval=min(init_eval, max_eval // 2), init_size=100, verbose=False)
    out, n_to = [], 0
    for i in idx:
        np.random.seed(seed + int(i))          # per-sample seed: result independent of the chunking
        try:
            with time_limit(per_sample_seconds):
                kw = {}
                if Zb is not None:
                    init = _benign_init(predict, Z0[i], Zb, m)
                    if init is not None:
                        kw["x_adv_init"] = init[None, :]
                out.append(atk.generate(Z0[i:i + 1], y=np.ones(1, int), mask=m.astype(float)[None, :], **kw)[0])
        except AttackTimeout:
            out.append(Z0[i].copy())
            n_to += 1
    return list(idx), out, n_to


def hopskipjump(det, zs: ZSpace, X0, eps, mask=None, max_iter=20, max_eval=500, init_eval=50, seed=0,
                per_sample_seconds=120, stats=None, n_jobs=1, X_benign=None):
    """ART HopSkipJump (L_inf) in z-space; points beyond eps are projected back to the
    eps-ball (the evaluator counts success only for misclassified points).
    Tree detectors are attacked in parallel over samples (one chunk per worker process,
    single-threaded prediction inside each worker); neural detectors run in-process on the GPU."""
    from joblib import Parallel, delayed, cpu_count
    d = X0.shape[1]
    m = np.ones(d, bool) if mask is None else mask.copy()
    m[zs.cat_idx] = False
    Z0 = zs.to_z(X0)
    n = len(Z0)
    workers = cpu_count() if n_jobs in (-1, None) else int(n_jobs)
    workers = max(1, min(workers, n))
    args = (m, max_iter, max_eval, init_eval, seed, per_sample_seconds)
    Zb = zs.to_z(X_benign) if X_benign is not None else None   # benign starting points ; None = ART random init
    if getattr(det, "kind", "") == "tree" and workers > 1:
        chunks = [c for c in np.array_split(np.arange(n), workers) if len(c)]
        res = Parallel(n_jobs=len(chunks), backend="loky")(
            delayed(_hsj_chunk)(det, zs, Z0, c, *args, True, Zb=Zb) for c in chunks)
    else:
        res = [_hsj_chunk(det, zs, Z0, np.arange(n), *args, False, Zb=Zb)]
    Zadv = Z0.copy()
    n_to = 0
    for idx, out, t in res:
        Zadv[idx] = np.array(out)
        n_to += t
    if stats is not None:
        stats["timeouts"] = n_to
    Zadv = Z0 + np.clip(Zadv - Z0, -eps, eps) * m
    return zs.from_z(Zadv)


# ----------------------------------------------------------------------------
# MoEvA2 (Simonetto et al., IJCAI 2022): NSGA-III with three objectives
# ----------------------------------------------------------------------------
def moeva2(det, schema, zs: ZSpace, X0, eps, pop=100, gens=50, seed=0, n_jobs=1, per_sample_seconds=300):
    """Per-sample multi-objective search over mutable features in z-space.
    Objectives: P(malicious), L_inf distance (z), number of violated constraints.
    Returns the best individual per sample (lexicographic: feasible & benign first)."""
    from joblib import Parallel, delayed
    mask = schema.mutable_mask()
    mask[zs.cat_idx] = False
    idx = np.where(mask)[0]
    Z0 = zs.to_z(X0)

    import os
    main_pid = os.getpid()

    def one(i):
        if os.getpid() != main_pid:
            _single_thread(det)
        from pymoo.algorithms.moo.nsga3 import NSGA3
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize
        from pymoo.util.ref_dirs import get_reference_directions
        z0, x0 = Z0[i], X0[i:i + 1]

        class P(Problem):
            def __init__(self):
                super().__init__(n_var=len(idx), n_obj=3, xl=-eps, xu=eps)

            def _evaluate(self, D, out, *a, **k):
                Z = np.repeat(z0[None, :], len(D), 0)
                Z[:, idx] += D
                X = zs.from_z(Z)
                X = schema.repair(np.repeat(x0, len(D), 0), X)
                p = det.proba(X)
                viol = schema.t1_violation(np.repeat(x0, len(D), 0), X)
                out["F"] = np.stack([p, np.abs(D).max(1), viol], 1)

        ref = get_reference_directions("energy", 3, pop, seed=seed)
        try:
            with time_limit(per_sample_seconds):
                res = minimize(P(), NSGA3(ref_dirs=ref, pop_size=pop), ("n_gen", gens), seed=seed + i, verbose=False)
        except AttackTimeout:
            return x0[0].copy()
        Dpop = res.pop.get("X")
        F = res.pop.get("F")
        order = np.lexsort((F[:, 1], F[:, 0], F[:, 2]))  # fewest violations, then lowest p, then distance
        Z = z0.copy()
        Z[idx] += Dpop[order[0]]
        return schema.repair(x0, zs.from_z(Z[None, :]))[0]

    # one task per worker (a list of samples each): the detector is pickled once per worker
    # instead of once per sample (per-sample pickling of a large RF filled the pod disk)
    from joblib import cpu_count
    workers = cpu_count() if n_jobs in (-1, None) else max(1, int(n_jobs))
    chunks = [c for c in np.array_split(np.arange(len(X0)), min(workers, len(X0))) if len(c)]
    if len(chunks) == 1:
        return np.array([one(i) for i in chunks[0]])
    parts = Parallel(n_jobs=len(chunks))(delayed(lambda c: [one(i) for i in c])(c) for c in chunks)
    return np.array([r for part in parts for r in part])
