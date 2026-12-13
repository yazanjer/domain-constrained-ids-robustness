"""Exact evasion of tree ensembles by mixed-integer programming (Kantchelian et al., 2016).

For a flow x0 and a box [lo, hi] (the T0 or T1-mask threat model mapped to raw space),
the MILP minimises the ensemble score over all points of the box. Leaves unreachable
from the box are pruned, so only splits whose threshold falls inside the box create
binary predicates. Solved with HiGHS through scipy.optimize.milp with a time limit;
the returned point is always re-verified with the real model.
"""
from __future__ import annotations

import json
from typing import List

import numpy as np


class _Tree:
    __slots__ = ("feat", "thr", "left", "right", "leaf")

    def __init__(self, feat, thr, left, right, leaf):
        self.feat, self.thr, self.left, self.right, self.leaf = feat, thr, left, right, leaf


def trees_from_xgb(model) -> tuple[List[_Tree], float, bool]:
    booster = model.get_booster()
    dumps = booster.get_dump(dump_format="json")
    cfg = json.loads(booster.save_config())
    base = float(str(cfg["learner"]["learner_model_param"]["base_score"]).strip("[]"))
    base_margin = np.log(base / (1 - base))
    out = []
    for d in dumps:
        nodes = {}

        def walk(n):
            nodes[n["nodeid"]] = n
            for c in n.get("children", []):
                walk(c)
        walk(json.loads(d))
        N = max(nodes) + 1
        feat = np.full(N, -1); thr = np.zeros(N); left = np.full(N, -1); right = np.full(N, -1); leaf = np.zeros(N)
        for i, n in nodes.items():
            if "leaf" in n:
                leaf[i] = n["leaf"]
            else:
                feat[i] = int(str(n["split"]).lstrip("f"))
                thr[i] = n["split_condition"]
                left[i], right[i] = n["yes"], n["no"]
        out.append(_Tree(feat, thr, left, right, leaf))
    return out, base_margin, True  # strict: x < thr goes left


def trees_from_rf(model) -> tuple[List[_Tree], float, bool]:
    out = []
    T = len(model.estimators_)
    for est in model.estimators_:
        t = est.tree_
        v = t.value[:, 0, :]
        p1 = v[:, 1] / np.maximum(v.sum(1), 1e-12)
        out.append(_Tree(t.feature.copy(), t.threshold.copy(), t.children_left.copy(),
                         t.children_right.copy(), p1 / T))
    return out, 0.0, False  # x <= thr goes left


def milp_attack(trees, base, strict, x0, lo, hi, time_limit=30.0):
    """Return (x_adv, score, status). score is the ensemble margin (XGB) or mean
    probability (RF) of x_adv according to the MILP model."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    def goes_left_fixed(f, t):
        # returns +1 if the whole box goes left, -1 if right, 0 if undetermined
        if strict:
            if hi[f] < t:
                return 1
            if lo[f] >= t:
                return -1
        else:
            if hi[f] <= t:
                return 1
            if lo[f] > t:
                return -1
        return 0

    # collect reachable leaves and undetermined splits
    pred_index = {}
    tree_leaves, tree_splits = [], []
    for tr in trees:
        leaves, splits = [], []
        stack = [(0, [])]
        while stack:
            node, path = stack.pop()
            if tr.left[node] == -1:
                leaves.append((node, path))
                continue
            f, t = int(tr.feat[node]), float(tr.thr[node])
            g = goes_left_fixed(f, t)
            if g == 1:
                stack.append((tr.left[node], path))
            elif g == -1:
                stack.append((tr.right[node], path))
            else:
                key = (f, t)
                if key not in pred_index:
                    pred_index[key] = len(pred_index)
                stack.append((tr.left[node], path + [(pred_index[key], 1)]))
                stack.append((tr.right[node], path + [(pred_index[key], 0)]))
        tree_leaves.append(leaves)
        tree_splits.append(tr)
    P = len(pred_index)
    L = sum(len(l) for l in tree_leaves)
    nvar = P + L
    c = np.zeros(nvar)
    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0
    off = P
    for tr, leaves in zip(trees, tree_leaves):
        ids = []
        for j, (node, path) in enumerate(leaves):
            c[off + j] = tr.leaf[node]
            ids.append(off + j)
        rows += [r] * len(ids); cols += ids; vals += [1.0] * len(ids); lb.append(1.0); ub.append(1.0); r += 1
        # path consistency: leaf l with predicate p (go left) requires p = 1; go right requires p = 0
        for j, (node, path) in enumerate(leaves):
            for pi, side in path:
                if side == 1:   # l <= p
                    rows += [r, r]; cols += [off + j, pi]; vals += [1.0, -1.0]; lb.append(-np.inf); ub.append(0.0)
                else:           # l <= 1 - p
                    rows += [r, r]; cols += [off + j, pi]; vals += [1.0, 1.0]; lb.append(-np.inf); ub.append(1.0)
                r += 1
        off += len(leaves)
    # ordering of predicates on the same feature: thr_a < thr_b  =>  p_a <= p_b
    byf = {}
    for (f, t), i in pred_index.items():
        byf.setdefault(f, []).append((t, i))
    for f, lst in byf.items():
        lst.sort()
        for (ta, ia), (tb, ib) in zip(lst[:-1], lst[1:]):
            rows += [r, r]; cols += [ia, ib]; vals += [1.0, -1.0]; lb.append(-np.inf); ub.append(0.0); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    integrality = np.r_[np.ones(P), np.zeros(L)]
    res = milp(c, constraints=LinearConstraint(A, lb, ub), integrality=integrality,
               bounds=Bounds(np.zeros(nvar), np.ones(nvar)), options={"time_limit": time_limit, "disp": False})
    if res.x is None:
        return x0.copy(), np.inf, int(res.status)
    p = np.round(res.x[:P])
    x = x0.astype(float).copy()
    for f, lst in byf.items():
        a, b = lo[f], hi[f]
        for t, i in lst:
            if p[i] == 1:    # x < t (strict) or x <= t
                b = min(b, t)
            else:
                a = max(a, t)
        # choose a point in the interval, as close to x0 as possible
        if strict:
            b_eff = np.nextafter(np.float32(b), np.float32(-np.inf)) if b < hi[f] else b
            a_eff = a
        else:
            b_eff = b
            a_eff = np.nextafter(a, np.inf) if a > lo[f] else a
        x[f] = float(np.clip(x0[f], a_eff, b_eff))
    return x, float(res.fun + base), int(res.status)


MILP_CRASHED = -11   # status recorded when the solver process dies (HiGHS segfault observed on CIC-IoT2023 RF)


def _milp_child(conn, args):
    try:
        conn.send(milp_attack(*args))
    finally:
        conn.close()


def _run_isolated(arg_list, n_workers, time_limit):
    """Run milp_attack for each argument tuple in its own forked process (copy-on-write, no
    pickling of the tree model). A crashed or hung solver yields None instead of killing the batch."""
    import multiprocessing as mp
    import time as _time
    ctx = mp.get_context("fork")
    out = [None] * len(arg_list)
    pending = list(range(len(arg_list)))
    active = {}
    hard = 3 * time_limit + 120
    while pending or active:
        while pending and len(active) < n_workers:
            i = pending.pop(0)
            r, w = ctx.Pipe(duplex=False)
            pr = ctx.Process(target=_milp_child, args=(w, arg_list[i]), daemon=True)
            pr.start()
            w.close()
            active[i] = (pr, r, _time.time())
        for i, (pr, r, t0) in list(active.items()):
            done = False
            if r.poll():
                try:
                    out[i] = r.recv()
                except EOFError:
                    out[i] = None
                done = True
            elif not pr.is_alive():
                done = True
            elif _time.time() - t0 > hard:
                pr.kill()
                done = True
            if done:
                pr.join(timeout=5)
                r.close()
                del active[i]
        _time.sleep(0.02)
    return out


def milp_batch(det, zs, X0, eps, mask=None, time_limit=30.0, n_jobs=1):
    from joblib import cpu_count
    name = det.name
    trees, base, strict = trees_from_xgb(det.model) if name == "xgb" else trees_from_rf(det.model)
    Z0 = zs.to_z(X0)
    m = np.ones(X0.shape[1], bool) if mask is None else mask.copy()
    m[zs.cat_idx] = False
    LO = np.where(m, zs.from_z(Z0 - eps), X0)
    HI = np.where(m, zs.from_z(Z0 + eps), X0)
    LO, HI = np.minimum(LO, X0), np.maximum(HI, X0)
    workers = cpu_count() if n_jobs in (-1, None) else max(1, int(n_jobs))
    args = [(trees, base, strict, X0[i], LO[i], HI[i], time_limit) for i in range(len(X0))]
    out = _run_isolated(args, workers, time_limit)
    Xadv = np.array([o[0] if o is not None else X0[i].copy() for i, o in enumerate(out)])
    status = np.array([o[2] if o is not None else MILP_CRASHED for o in out])
    return Xadv, status
