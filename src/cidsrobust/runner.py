"""Experiment runner: python -m cidsrobust.runner --dataset cic2017 --seeds 0 1 2 3 4 --out outputs

Stages per (dataset, seed): train (+ tuning on seed 0), attack (T0 / T1 / T2), transfer,
defend (RESA-AT, PGD-AT, GROOT) with re-attack, ablate (A1-A4). Every record is
appended to <out>/<dataset>/results.jsonl together with config, seed and git commit.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import joblib
import numpy as np
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from . import data as D
from .attacks import feature as FA
from .attacks.milp import milp_batch
from .attacks.resa import grid_oracle, random_search, resa
from .attacks.space import ZSpace
from .defences import GrootDetector, pgd_adv_fn, resa_at
from .models import GRIDS, make_detector

FAMILIES = ("F1_bytes", "F2_packets", "F3_duration", "F4_protocol", "F5_direction")


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=os.path.dirname(__file__)).decode().strip()
    except Exception:
        return "unknown"


class Run:
    def __init__(self, cfg, dataset, seed, out):
        self.cfg, self.dataset, self.seed = cfg, dataset, seed
        self.dir = os.path.join(out, dataset, f"seed{seed}")
        os.makedirs(os.path.join(self.dir, "arrays"), exist_ok=True)
        os.makedirs(os.path.join(self.dir, "models"), exist_ok=True)
        self.res_path = os.path.join(out, dataset, "results.jsonl")
        self.commit = git_commit()
        self.t0 = time.time()

    def log(self, *a):
        msg = f"[{self.dataset} s{self.seed} {time.time() - self.t0:7.0f}s] " + " ".join(str(x) for x in a)
        print(msg, flush=True)
        with open(os.path.join(self.dir, "log.txt"), "a") as f:
            f.write(msg + "\n")

    def record(self, rec):
        rec = dict(dataset=self.dataset, seed=self.seed, commit=self.commit, **rec)
        with open(self.res_path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")


# ---------------------------------------------------------------------------
def clean_metrics(det, X, y):
    p = det.proba(X)
    yh = (p >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, yh), prec=precision_score(y, yh, zero_division=0),
                rec=recall_score(y, yh, zero_division=0), f1=f1_score(y, yh, zero_division=0),
                auc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"))


def score_attack(R: Run, schema, det, X0, Xadv, attack, threat, eps, extra=None, defence="none", tag=""):
    t = time.time()
    p0 = det.proba(X0)
    pa = det.proba(Xadv)
    det0 = p0 >= 0.5
    succ = (pa < 0.5) & det0
    chk = schema.check(X0, Xadv)
    rec = dict(model=det.name, defence=defence, attack=attack, threat=threat, eps=eps, n=len(X0),
               clean_detect=float(det0.mean()), robust_detect=float((pa >= 0.5).mean()),
               rd_detected=float((det0 & (pa >= 0.5)).mean()),   # detected before and after the attack
               asr=float(succ.sum() / max(det0.sum(), 1)),
               realisable_among_success=float(chk.ok[succ].mean()) if succ.any() else float("nan"),
               real_asr=float((succ & chk.ok).sum() / max(det0.sum(), 1)),
               realisable_all=float(chk.ok.mean()))
    for f in FAMILIES:
        rec[f"viol_{f}"] = float((~chk.per_family[f][succ]).mean()) if succ.any() else float("nan")
    rec["viol_rules"] = {k: float((~v[succ]).mean()) for k, v in chk.detail.items() if succ.any() and (~v[succ]).any()}
    if threat.startswith("T2") and threat != "T2-relaxed" and not chk.ok.all():
        R.log(f"WARNING realisability breach in {attack}: {rec['viol_rules']}")
    if extra:
        rec.update(extra)
    rec["score_seconds"] = time.time() - t
    R.record(rec)
    np.savez_compressed(os.path.join(R.dir, "arrays", f"{det.name}_{defence}_{attack}_{eps}{tag}.npz"),
                        p0=p0.astype(np.float32), pa=pa.astype(np.float32), ok=chk.ok)
    R.log(f"{det.name:6s} {defence:8s} {attack:14s} eps={eps}: detect {rec['clean_detect']:.3f} -> "
          f"{rec['robust_detect']:.3f}  ASR {rec['asr']:.3f}  realASR {rec['real_asr']:.3f}  realisable|succ {rec['realisable_among_success']:.3f}")
    return rec


# ---------------------------------------------------------------------------
def tune(R, cfg, ds, schema, tr, va, models):
    path = os.path.join(R.dir, "..", "tuned.json")
    if os.path.exists(path):
        return json.load(open(path))
    rng = np.random.default_rng(0)
    sub = rng.choice(tr, min(len(tr), cfg["tune_rows"]), replace=False)
    best = {}
    for m in models:
        scores = []
        for g in GRIDS[m]:
            det = make_detector(m, 0, schema.cat_idx(), dict(g, **({"epochs": 6} if m in ("mlp", "ft") else {})))
            det.fit(ds.X[sub], ds.y[sub], ds.X[va], ds.y[va])
            auc = roc_auc_score(ds.y[va], det.proba(ds.X[va]))
            scores.append(auc)
            R.log(f"tune {m} {g}: val AUC {auc:.5f}")
        best[m] = GRIDS[m][int(np.argmax(scores))]
    json.dump(best, open(path, "w"), indent=1, default=str)
    return best


def attack_battery(R, cfg, schema, zs, det, Xe, defence="none", light=False):
    eps_z, eps_oh = cfg["eps_z"], cfg["eps_oh"]
    n_small, n_milp = cfg["n_eval_small"], cfg["n_eval_milp"]
    mask = schema.mutable_mask()
    nj = cfg["n_jobs"]
    out = []
    # ---- T0 / T1-mask ---------------------------------------------------
    if det.kind == "nn":
        t = time.time(); Xa = FA.fgsm(det, zs, Xe, eps_z)
        out.append(score_attack(R, schema, det, Xe, Xa, "FGSM", "T0", eps_z, dict(seconds=time.time() - t), defence))
        t = time.time(); Xa = FA.pgd(det, zs, Xe, eps_z, steps=cfg["pgd_steps"], seed=R.seed)
        out.append(score_attack(R, schema, det, Xe, Xa, "PGD", "T0", eps_z, dict(seconds=time.time() - t), defence))
        t = time.time(); Xa = FA.pgd(det, zs, Xe, eps_z, steps=cfg["pgd_steps"], mask=mask, seed=R.seed)
        out.append(score_attack(R, schema, det, Xe, Xa, "PGD-mask", "T1-mask", eps_z, dict(seconds=time.time() - t), defence))
    if not light:
        Xs = Xe[:n_small]
        for nm, mk, th in (("HSJ", None, "T0"), ("HSJ-mask", mask, "T1-mask")):
            st = {}
            t = time.time(); Xa = FA.hopskipjump(det, zs, Xs, eps_z, mask=mk, max_iter=cfg["hsj_iter"], max_eval=cfg["hsj_eval"],
                                                 seed=R.seed, per_sample_seconds=cfg.get("hsj_seconds", 120), stats=st, n_jobs=nj)
            out.append(score_attack(R, schema, det, Xs, Xa, nm, th, eps_z, dict(seconds=time.time() - t, timeouts=st.get("timeouts", 0)), defence))
    if det.name in ("xgb", "rf") and defence == "none":
        Xm = Xe[:n_milp]
        for nm, mk in (("MILP", None), ("MILP-mask", mask)):
            t = time.time(); Xa, st = milp_batch(det, zs, Xm, eps_z, mask=mk, time_limit=cfg["milp_seconds"], n_jobs=nj)
            out.append(score_attack(R, schema, det, Xm, Xa, nm, "T0" if mk is None else "T1-mask", eps_z,
                                    dict(seconds=time.time() - t, milp_optimal=float(np.mean(st == 0)),
                                         milp_crashed=float(np.mean(st == -11))), defence))
    # ---- T1-full: MoEvA2 ------------------------------------------------
    Xs = Xe[:n_small]
    t = time.time()
    Xa = FA.moeva2(det, schema, zs, Xs, eps_z, pop=cfg["moeva_pop"], gens=cfg["moeva_gens"], seed=R.seed,
                   n_jobs=nj if det.kind == "tree" else 1)
    out.append(score_attack(R, schema, det, Xs, Xa, "MoEvA2", "T1", eps_z, dict(seconds=time.time() - t), defence))
    # ---- T2: RESA, random search, grid oracle -----------------------------
    t = time.time(); r = resa(det.proba, schema, Xe, eps_oh, queries=cfg["resa_queries"], seed=R.seed)
    out.append(score_attack(R, schema, det, Xe, r.X_adv, "RESA", "T2", eps_oh,
                            dict(seconds=time.time() - t, queries=float(r.queries.mean()),
                                 med_overhead=float(np.median(r.overhead[r.p < 0.5])) if (r.p < 0.5).any() else float("nan")), defence))
    t = time.time(); r = random_search(det.proba, schema, Xe, eps_oh, queries=cfg["resa_queries"], seed=R.seed)
    out.append(score_attack(R, schema, det, Xe, r.X_adv, "Random-edit", "T2", eps_oh,
                            dict(seconds=time.time() - t, queries=float(r.queries.mean())), defence))
    t = time.time(); r = grid_oracle(det.proba, schema, Xe, eps_oh)
    out.append(score_attack(R, schema, det, Xe, r.X_adv, "Grid-oracle", "T2", eps_oh,
                            dict(seconds=time.time() - t, queries=float(r.queries.mean())), defence))
    return out


def run_seed(cfg, name, seed, out, stages, split="random"):
    schema = D.get_schema(name)
    split_info = {}
    if split == "random":
        ds = D.load(name, schema)
        R = Run(cfg, name, seed, out)
        tr, va, te = D.split(ds, seed, cfg["train_cap"], cfg["test_cap"])
        tpath = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "tuned", f"{name}.json")
        if cfg.get("use_tuned") and os.path.exists(tpath) and not os.path.exists(os.path.join(out, name, "tuned.json")):
            import shutil
            shutil.copy(tpath, os.path.join(out, name, "tuned.json"))
    else:                                                   # independent partitions
        from . import splits as SP
        ds = SP.load_meta(name, schema)
        R = Run(cfg, f"{name}-{split}", seed, out)
        tr, va, te, split_info = SP.split_mode(ds, seed, split, cfg["train_cap"], cfg["test_cap"])
        R.record(dict(model="-", attack="split-info", split=split, n_total=int(len(ds.y)), n_train=len(tr), n_val=len(va),
                      n_test=len(te), overlap_test_in_train=SP.overlap(ds.X, tr, te), overlap_val_in_train=SP.overlap(ds.X, tr, va),
                      classes_train=SP.class_counts(ds.cls, tr), classes_val=SP.class_counts(ds.cls, va),
                      classes_test=SP.class_counts(ds.cls, te), **split_info))
        R.log("split", split, json.dumps(split_info, default=str))
        tpath = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "tuned", f"{name}.json")
        os.makedirs(os.path.join(out, f"{name}-{split}"), exist_ok=True)
        if os.path.exists(tpath) and not os.path.exists(os.path.join(out, f"{name}-{split}", "tuned.json")):
            import shutil
            shutil.copy(tpath, os.path.join(out, f"{name}-{split}", "tuned.json"))   # same hyperparameters as the main runs
    rates = schema.calibrate(ds.X[tr])
    R.log("calibration (clean pass rates):", json.dumps(rates), "disabled:", list(schema.disabled_rules))
    R.record(dict(model="-", attack="calibration", rates=rates, disabled=list(schema.disabled_rules),
                  n_train=len(tr), n_val=len(va), n_test=len(te)))
    # self-check on real data: random feasible edits must always pass the independent checker
    rng = np.random.default_rng(seed)
    probe = ds.X[rng.choice(tr, min(5000, len(tr)), replace=False)]
    G = schema.edit_space.grid(3)                      # corners and midpoints of the edit box
    Ep = np.vstack([schema.edit_space.sample(len(probe), rng), G[rng.integers(0, len(G), len(probe))]])
    probe = np.vstack([probe, probe])
    chk = schema.check(probe, schema.apply_edits(probe, Ep))
    failing = {k: float(1 - v.mean()) for k, v in chk.detail.items() if not v.all()}
    R.log(f"edit self-check on {len(probe)} training flows: realisable {chk.ok.mean():.4f}; failing rules {failing}")
    R.record(dict(model="-", attack="edit-selfcheck", realisable=float(chk.ok.mean()), failing=failing))
    if stages == ["selfcheck"]:
        return
    zs = ZSpace(ds.X[tr], schema.cat_idx())
    ev = D.evasion_subset(ds, te, schema, cfg["n_eval"], seed)
    Xe = ds.X[ev]
    R.log(f"train {len(tr)} val {len(va)} test {len(te)} evasion-eval {len(ev)} classes:",
          dict(zip(*np.unique(ds.cls[ev], return_counts=True))))
    models = cfg["models"]
    params = tune(R, cfg, ds, schema, tr, va, models)
    mk = lambda m: (lambda: make_detector(m, seed, schema.cat_idx(), params.get(m)))
    dets = {}
    for m in models:
        path = os.path.join(R.dir, "models", f"{m}.joblib")
        if os.path.exists(path):
            dets[m] = joblib.load(path)
            if dets[m].kind == "nn":
                dets[m].net.to(dets[m].dev)
            continue
        det = mk(m)().fit(ds.X[tr], ds.y[tr], ds.X[va], ds.y[va])
        cm = clean_metrics(det, ds.X[te], ds.y[te])
        R.log(f"clean {m}: {cm} fit {det.fit_seconds:.0f}s")
        if cm["auc"] < 0.9:
            R.log(f"WARNING: clean test AUC of {m} is {cm['auc']:.3f}; inspect before using its attack results")
        R.record(dict(model=m, defence="none", attack="clean", fit_seconds=det.fit_seconds, **cm))
        dets[m] = det
        save_model(det, path)

    if "labels" in stages:
        # per-class analysis: class label, per-flow traffic-edit feasibility per group and budget,
        # and basic flow statistics of the evaluation flows (same order as every stored attack array)
        from .attacks.resa import project_budget, _anchor
        es = schema.edit_space
        anc = _anchor(schema)
        groups = [g for g in cfg["edit_groups"][schema.name] if not any(n.startswith("ttl") for n in g)]
        eps_l = list(cfg["eps_sweep"])
        feas = np.zeros((len(eps_l), len(groups), len(Xe)), bool)
        for a, e in enumerate(eps_l):
            for b, g in enumerate(groups):
                E = np.tile(anc, (len(Xe), 1))
                for n in g:
                    E[:, es.names.index(n)] = es.high[es.names.index(n)]
                Ep = project_budget(schema, Xe, E, e)
                feas[a, b] = np.any(np.abs(schema.apply_edits(Xe, Ep) - Xe) > 1e-9, axis=1)
        stats = {}
        for nm in ("Total Fwd Packet", "Flow Duration", "spkts", "dur", "Number", "IAT"):
            try:
                stats[nm] = schema.col(Xe, nm).astype(np.float64)
            except Exception:
                pass
        np.savez_compressed(os.path.join(R.dir, "arrays", "eval_labels.npz"), cls=np.asarray(ds.cls[ev]).astype(str),
                            ev=ev, feas=feas, eps=np.array(eps_l), groups=np.array(["+".join(g) for g in groups]),
                            **{f"stat_{k.replace(' ', '_')}": v for k, v in stats.items()})
        R.record(dict(model="-", attack="eval-labels", n=int(len(ev))))
        R.log(f"labels: {len(ev)} evaluation flows, classes {dict(zip(*np.unique(ds.cls[ev], return_counts=True)))}")

    if "scores" in stages:
        # equal-FPR analysis: validation and test scores of every undefended detector, so that
        # thresholds at a common false-positive rate can be chosen on validation benign flows and applied offline
        for m in models:
            np.savez_compressed(os.path.join(R.dir, "arrays", f"{m}_scores.npz"),
                                p_val=dets[m].proba(ds.X[va]).astype(np.float32), y_val=ds.y[va].astype(np.uint8),
                                p_test=dets[m].proba(ds.X[te]).astype(np.float32), y_test=ds.y[te].astype(np.uint8),
                                p_eval=dets[m].proba(Xe).astype(np.float32))
            R.record(dict(model=m, attack="scores", n_val=int(len(va)), n_test=int(len(te))))
            R.log(f"scores {m}: val {len(va)} test {len(te)}")

    if "attack" in stages:
        for m in models:
            attack_battery(R, cfg, schema, zs, dets[m], Xe)

    if "transfer" in stages:
        # black-box transfer: surrogate MLP trained on the validation split + half of train (disjoint seed)
        rng = np.random.default_rng(seed + 99)
        half = rng.choice(tr, len(tr) // 2, replace=False)
        sur = make_detector("mlp", seed + 99, schema.cat_idx(), params.get("mlp"))
        sur.fit(ds.X[half], ds.y[half], ds.X[va], ds.y[va])
        sur.name = "surrogate"
        Xp = FA.pgd(sur, zs, Xe, cfg["eps_z"], steps=cfg["pgd_steps"], seed=seed)
        Xpm = FA.pgd(sur, zs, Xe, cfg["eps_z"], steps=cfg["pgd_steps"], mask=schema.mutable_mask(), seed=seed)
        rr = resa(sur.proba, schema, Xe, cfg["eps_oh"], queries=cfg["resa_queries"], seed=seed)
        for m in models:
            score_attack(R, schema, dets[m], Xe, Xp, "Transfer-PGD", "T0", cfg["eps_z"])
            score_attack(R, schema, dets[m], Xe, Xpm, "Transfer-PGD-mask", "T1-mask", cfg["eps_z"])
            score_attack(R, schema, dets[m], Xe, rr.X_adv, "Transfer-RESA", "T2", cfg["eps_oh"])

    if "defend" in stages:
        pool = tr[(ds.y[tr] == 1) & np.array([(schema.is_evasion(c) if hasattr(schema, "is_evasion")
                                                else c in schema.evasion_classes) for c in ds.cls[tr]])
                  & schema.editable(ds.X[tr])]
        for m in models:
            path = os.path.join(R.dir, "models", f"{m}_resaat.joblib")
            pool_local = np.where(np.isin(tr, pool))[0]
            det = resa_at(mk(m), schema, ds.X[tr], ds.y[tr], ds.X[va], ds.y[va], pool_local, cfg["eps_oh"], rounds=cfg["at_rounds"],
                          n_aug=cfg["at_n_aug"], queries=cfg["at_queries"], seed=seed, log=R.log)
            cm = clean_metrics(det, ds.X[te], ds.y[te])
            R.record(dict(model=m, defence="RESA-AT", attack="clean", **cm))
            R.log(f"clean {m} RESA-AT: {cm}")
            save_model(det, path)
            attack_battery(R, cfg, schema, zs, det, Xe, defence="RESA-AT", light=True)
        for m in [x for x in models if x in ("mlp", "ft")]:
            det = mk(m)()
            det.fit(ds.X[tr], ds.y[tr], ds.X[va], ds.y[va], adv_fn=pgd_adv_fn(zs, cfg["eps_z"]))
            cm = clean_metrics(det, ds.X[te], ds.y[te])
            R.record(dict(model=m, defence="PGD-AT", attack="clean", **cm))
            R.log(f"clean {m} PGD-AT: {cm}")
            save_model(det, os.path.join(R.dir, "models", f"{m}_pgdat.joblib"))
            attack_battery(R, cfg, schema, zs, det, Xe, defence="PGD-AT", light=True)
        det = GrootDetector(zs, cfg["eps_z"], seed=seed, n_jobs=cfg["n_jobs"]).fit(ds.X[tr], ds.y[tr])
        cm = clean_metrics(det, ds.X[te], ds.y[te])
        R.record(dict(model="groot", defence="GROOT", attack="clean", **cm))
        R.log(f"clean groot: {cm}")
        save_model(det, os.path.join(R.dir, "models", "groot.joblib"))
        attack_battery(R, cfg, schema, zs, det, Xe, defence="GROOT", light=True)

    if "principal" in stages:
        principal(R, cfg, ds, schema, zs, dets, Xe, ev, va, te, tr)
    if "defctl" in stages:
        defence_controls(R, cfg, ds, schema, mk, models, Xe, ev, va, te, tr)
    if "ablate" in stages:
        ablations(R, cfg, schema, dets, Xe)
    if "revision" in stages:
        revision(R, cfg, ds, schema, zs, dets, Xe, ev, te, tr)
    R.log("done")


def ablations(R, cfg, schema, dets, Xe):
    Q, eps = cfg["resa_queries"], cfg["eps_oh"]
    for m, det in dets.items():
        # A1: an attacker that ignores one constraint family
        for fam in ("F1_bytes", "F2_packets", "F3_duration", "F4_protocol"):
            r = resa(det.proba, schema, Xe, eps, queries=Q, seed=R.seed, relax=(fam,))
            score_attack(R, schema, det, Xe, r.X_adv, f"A1-relax-{fam}", "T2-relaxed", eps, tag="_A1")
        # A2: RESA components
        for nm, kw in (("A2-no-init", dict(use_init=False)), ("A2-no-es", dict(use_es=False)),
                       ("A2-no-min", dict(use_min=False)), ("A2-4xQ", dict(queries=4 * Q))):
            kw = dict(dict(queries=Q), **kw)
            r = resa(det.proba, schema, Xe, eps, seed=R.seed, **kw)
            score_attack(R, schema, det, Xe, r.X_adv, nm, "T2", eps,
                         dict(med_overhead=float(np.median(r.overhead[r.p < 0.5])) if (r.p < 0.5).any() else float("nan")), tag="_A2")
        # A3: budget sweep
        for e in cfg["eps_sweep"]:
            r = resa(det.proba, schema, Xe, e, queries=Q, seed=R.seed)
            score_attack(R, schema, det, Xe, r.X_adv, "A3-RESA", "T2", e, tag="_A3")
        # A4: edit-operator subsets
        es = schema.edit_space
        lo0, hi0 = es.low.copy(), es.high.copy()
        for gi, names in enumerate(cfg["edit_groups"][schema.name]):
            keep = np.array([n in names for n in es.names])
            es.high = np.where(keep, hi0, lo0)
            if "ttl_shift" in es.names:
                j = es.names.index("ttl_shift")
                if not keep[j]:
                    es.low[j] = es.high[j] = 0.0
            r = resa(det.proba, schema, Xe, eps, queries=Q, seed=R.seed)
            score_attack(R, schema, det, Xe, r.X_adv, "A4-" + "+".join(names), "T2", eps, tag=f"_A4{gi}")
            es.low, es.high = lo0.copy(), hi0.copy()


def stratified_subset(cls, n, rng):
    """Class-stratified random subset (proportional allocation, largest remainders) of positions 0..len(cls)-1."""
    idx = np.arange(len(cls))
    if n >= len(cls):
        return idx
    classes, counts = np.unique(cls, return_counts=True)
    quota = counts / counts.sum() * n
    alloc = np.floor(quota).astype(int)
    alloc[np.argsort(-(quota - alloc))[: n - alloc.sum()]] += 1
    take = [rng.choice(idx[cls == c], min(a, int((cls == c).sum())), replace=False) for c, a in zip(classes, alloc) if a > 0]
    return np.sort(np.concatenate(take))


def revision(R, cfg, ds, schema, zs, dets, Xe, ev, te, tr):
    """Extended evaluation: feature-space attacks on class-stratified random subsets with an
    adequate HopSkipJump budget, random edits and grid search at larger budgets, edit feasibility per budget,
    and (UNSW-NB15) coverage and agreement of the TTL -> ct_state_ttl lookup. Models are the deposited ones."""
    rv = cfg["revision"]
    eps_z, nj = cfg["eps_z"], cfg["n_jobs"]
    mask = schema.mutable_mask()
    rng = np.random.default_rng(2000 + R.seed)
    cls = ds.cls[ev]
    i_small = stratified_subset(cls, cfg["n_eval_small"], rng)
    i_milp = i_small[stratified_subset(cls[i_small], cfg["n_eval_milp"], rng)]
    np.savez_compressed(os.path.join(R.dir, "arrays", "revision_subsets.npz"), i_small=i_small, i_milp=i_milp, ev=ev)
    comp = lambda ii: {str(k): int(v) for k, v in zip(*np.unique(cls[ii], return_counts=True))}
    R.record(dict(model="-", attack="revision-subsets", n_small=len(i_small), n_milp=len(i_milp),
                  classes_all=comp(np.arange(len(cls))), classes_small=comp(i_small), classes_milp=comp(i_milp)))
    R.log("revision subsets:", comp(i_small))
    Xs, Xm = Xe[i_small], Xe[i_milp]
    ben = tr[ds.y[tr] == 0]
    Xb = ds.X[rng.choice(ben, min(rv.get("hsj_pool", 500), len(ben)), replace=False)]   # HSJ starting points
    for m, det in dets.items():
        # clean scores of the deposited model on all evaluation flows (to verify identity with the first run)
        np.savez_compressed(os.path.join(R.dir, "arrays", f"{m}_revision_p0.npz"), p0=det.proba(Xe).astype(np.float32))
        for nm, mk_, th in (("HSJ", None, "T0"), ("HSJ-mask", mask, "T1-mask")):
            st = {}
            t = time.time()
            Xa = FA.hopskipjump(det, zs, Xs, eps_z, mask=mk_, max_iter=rv["hsj_iter"], max_eval=rv["hsj_eval"],
                                seed=R.seed, per_sample_seconds=rv["hsj_seconds"], stats=st, n_jobs=nj, X_benign=Xb)
            score_attack(R, schema, det, Xs, Xa, "rev-" + nm, th, eps_z,
                         dict(seconds=time.time() - t, timeouts=st.get("timeouts", 0), subset="stratified"), tag="_rev")
        if det.name in ("xgb", "rf"):
            for nm, mk_ in (("MILP", None), ("MILP-mask", mask)):
                t = time.time()
                Xa, st = milp_batch(det, zs, Xm, eps_z, mask=mk_, time_limit=cfg["milp_seconds"], n_jobs=nj)
                score_attack(R, schema, det, Xm, Xa, "rev-" + nm, "T0" if mk_ is None else "T1-mask", eps_z,
                             dict(seconds=time.time() - t, milp_optimal=float(np.mean(st == 0)),
                                  milp_crashed=float(np.mean(st == -11)), subset="stratified"), tag="_rev")
        t = time.time()
        Xa = FA.moeva2(det, schema, zs, Xs, eps_z, pop=cfg["moeva_pop"], gens=cfg["moeva_gens"], seed=R.seed,
                       n_jobs=nj if det.kind == "tree" else 1)
        score_attack(R, schema, det, Xs, Xa, "rev-MoEvA2", "T1", eps_z, dict(seconds=time.time() - t, subset="stratified"), tag="_rev")
        # edit-space baselines at larger budgets (RESA at these budgets exists from ablation A3)
        for e in rv["eps_large"]:
            t = time.time(); r = random_search(det.proba, schema, Xe, e, queries=cfg["resa_queries"], seed=R.seed)
            score_attack(R, schema, det, Xe, r.X_adv, "rev-Random-edit", "T2", e, dict(seconds=time.time() - t), tag="_rev")
            t = time.time(); r = grid_oracle(det.proba, schema, Xe, e)
            score_attack(R, schema, det, Xe, r.X_adv, "rev-Grid", "T2", e, dict(seconds=time.time() - t), tag="_rev")
    # edit feasibility per budget: does any edit group change at least one feature within the budget?
    es = schema.edit_space
    from .attacks.resa import project_budget, _anchor, _scalable
    anc, sc = _anchor(schema), _scalable(schema)
    groups = [g for g in cfg["edit_groups"][schema.name] if not any(n.startswith("ttl") for n in g)]
    for e in cfg["eps_sweep"]:
        any_ok = np.zeros(len(Xe), bool)
        per = {}
        for g in groups:
            E = np.tile(anc, (len(Xe), 1))
            for n in g:
                j = es.names.index(n)
                E[:, j] = es.high[j]
            Ep = project_budget(schema, Xe, E, e)
            ok = np.any(np.abs(schema.apply_edits(Xe, Ep) - Xe) > 1e-9, axis=1)
            per["+".join(g)] = float(ok.mean())
            any_ok |= ok
        R.record(dict(model="-", attack="rev-feasibility", eps=e, traffic_edit_feasible=float(any_ok.mean()), per_group=per))
    if schema.name == "unsw":
        st_, sttl, dttl, ct = (schema.col(ds.X[te], n) for n in ("state", "sttl", "dttl", "ct_state_ttl"))
        hit = np.array([(a, b, c) in schema.ttl_lookup for a, b, c in zip(st_, sttl, dttl)])
        agree = np.array([schema.ttl_lookup.get((a, b, c), np.nan) == v for a, b, c, v in zip(st_, sttl, dttl, ct)])
        ste, dte, ste_ttl = schema.col(Xe, "state"), schema.col(Xe, "dttl"), schema.col(Xe, "sttl")
        cov = np.array([any((a, v, c) in schema.ttl_lookup and v != b for v in schema.ttl_values)
                        for a, b, c in zip(ste, ste_ttl, dte)])
        R.record(dict(model="-", attack="rev-ttl-lookup", test_key_coverage=float(hit.mean()),
                      test_agreement_on_covered=float(agree[hit].mean()) if hit.any() else float("nan"),
                      evasion_ttl_edit_defined=float(cov.mean()), n_test=int(len(te))))


def _save_scores(R, tag, det, ds, va, te, Xe):
    np.savez_compressed(os.path.join(R.dir, "arrays", f"{tag}_scores.npz"),
                        p_val=det.proba(ds.X[va]).astype(np.float32), y_val=ds.y[va].astype(np.uint8),
                        p_test=det.proba(ds.X[te]).astype(np.float32), y_test=ds.y[te].astype(np.uint8),
                        cls_test=np.asarray(ds.cls[te]).astype(str), p_eval=det.proba(Xe).astype(np.float32))


def principal(R, cfg, ds, schema, zs, dets, Xe, ev, va, te, tr):
    """the principal comparison (clean, equal-FPR scores, grid search over budgets, RESA and random
    edits at the default budget, FGSM/PGD and benign-initialised HSJ on a stratified subset) on an
    independent partition. Thresholds at equal FPR are set offline from the stored validation scores."""
    pc = cfg["principal"]
    eps_z, nj = cfg["eps_z"], cfg["n_jobs"]
    cls = ds.cls[ev]
    rng = np.random.default_rng(3000 + R.seed)
    i_small = stratified_subset(cls, pc["n_hsj"], rng)
    np.savez_compressed(os.path.join(R.dir, "arrays", "principal_eval.npz"), ev=ev, cls=np.asarray(cls).astype(str),
                        i_small=i_small, capture=getattr(ds, "capture", np.zeros(len(ds.y), int))[ev],
                        groups=getattr(ds, "groups", np.zeros(len(ds.y), int))[ev])
    ben = tr[ds.y[tr] == 0]
    Xb = ds.X[rng.choice(ben, min(500, len(ben)), replace=False)]
    for m, det in dets.items():
        _save_scores(R, m, det, ds, va, te, Xe)
        if det.kind == "nn":
            Xa = FA.fgsm(det, zs, Xe, eps_z); score_attack(R, schema, det, Xe, Xa, "FGSM", "T0", eps_z)
            Xa = FA.pgd(det, zs, Xe, eps_z, steps=cfg["pgd_steps"], seed=R.seed); score_attack(R, schema, det, Xe, Xa, "PGD", "T0", eps_z)
        st = {}
        Xa = FA.hopskipjump(det, zs, Xe[i_small], eps_z, max_iter=pc["hsj_iter"], max_eval=pc["hsj_eval"], seed=R.seed,
                            per_sample_seconds=pc["hsj_seconds"], stats=st, n_jobs=nj, X_benign=Xb)
        score_attack(R, schema, det, Xe[i_small], Xa, "HSJ", "T0", eps_z, dict(timeouts=st.get("timeouts", 0), subset="stratified"))
        r = resa(det.proba, schema, Xe, cfg["eps_oh"], queries=cfg["resa_queries"], seed=R.seed)
        score_attack(R, schema, det, Xe, r.X_adv, "RESA", "T2", cfg["eps_oh"])
        r = random_search(det.proba, schema, Xe, cfg["eps_oh"], queries=cfg["resa_queries"], seed=R.seed)
        score_attack(R, schema, det, Xe, r.X_adv, "Random-edit", "T2", cfg["eps_oh"])
        for e in pc["eps_grid"]:
            r = grid_oracle(det.proba, schema, Xe, e)
            score_attack(R, schema, det, Xe, r.X_adv, "Grid-oracle", "T2", e)


def defence_controls(R, cfg, ds, schema, mk, models, Xe, ev, va, te, tr):
    """edit-space adversarial training (EAT) against a plain detector and a data-volume-matched
    augmentation control, all fitted with the same training sample; thresholds are set offline on a calibration
    partition (half of the validation partition, disjoint from the half used for early stopping)."""
    from sklearn.model_selection import train_test_split
    from .attacks.resa import project_budget
    dc = cfg["defctl"]
    va_fit, cal = train_test_split(va, test_size=0.5, random_state=R.seed, stratify=ds.cls[va] if
                                   np.unique(ds.cls[va], return_counts=True)[1].min() >= 2 else ds.y[va])
    np.savez_compressed(os.path.join(R.dir, "arrays", "defctl_partitions.npz"), va_fit=va_fit, cal=cal, ev=ev,
                        cls_eval=np.asarray(ds.cls[ev]).astype(str))
    pool = tr[(ds.y[tr] == 1) & np.array([(schema.is_evasion(c) if hasattr(schema, "is_evasion")
                                            else c in schema.evasion_classes) for c in ds.cls[tr]])
              & schema.editable(ds.X[tr])]
    pool_local = np.where(np.isin(tr, pool))[0]
    n_extra = cfg["at_rounds"] * min(cfg["at_n_aug"], len(pool_local))
    Xtr, ytr, Xv, yv = ds.X[tr], ds.y[tr], ds.X[va_fit], ds.y[va_fit]
    for m in [x for x in models if x in dc["models"]]:
        rng = np.random.default_rng(R.seed + 5)
        variants = {}
        variants["plain"] = mk(m)().fit(Xtr, ytr, Xv, yv)
        variants["EAT"] = resa_at(mk(m), schema, Xtr, ytr, Xv, yv, pool_local, cfg["eps_oh"], rounds=cfg["at_rounds"],
                                  n_aug=cfg["at_n_aug"], queries=cfg["at_queries"], seed=R.seed, log=R.log)
        pick = rng.choice(pool_local, n_extra, replace=True)
        variants["DUP-AUG"] = mk(m)().fit(np.concatenate([Xtr, Xtr[pick]]), np.concatenate([ytr, np.ones(n_extra, ytr.dtype)]), Xv, yv)
        pick = rng.choice(pool_local, n_extra, replace=True)
        E = project_budget(schema, Xtr[pick], schema.edit_space.sample(n_extra, rng), cfg["eps_oh"])
        Xr = schema.apply_edits(Xtr[pick], E)
        variants["RAND-AUG"] = mk(m)().fit(np.concatenate([Xtr, Xr]), np.concatenate([ytr, np.ones(n_extra, ytr.dtype)]), Xv, yv)
        for vname, det in variants.items():
            det.name = m
            np.savez_compressed(os.path.join(R.dir, "arrays", f"{m}_{vname}_ctl_scores.npz"),
                                p_cal=det.proba(ds.X[cal]).astype(np.float32), y_cal=ds.y[cal].astype(np.uint8),
                                p_test=det.proba(ds.X[te]).astype(np.float32), y_test=ds.y[te].astype(np.uint8),
                                p_eval=det.proba(Xe).astype(np.float32))
            cm = clean_metrics(det, ds.X[te], ds.y[te])
            R.record(dict(model=m, defence=f"ctl-{vname}", attack="clean", n_extra=int(n_extra if vname != "plain" else 0), **cm))
            for e in dc["eps"]:
                r = grid_oracle(det.proba, schema, Xe, e)
                score_attack(R, schema, det, Xe, r.X_adv, "Grid-oracle", "T2", e, defence=f"ctl-{vname}", tag="_ctl")


def save_model(det, path):
    if getattr(det, "kind", "") == "nn":
        det.net.to("cpu")
        joblib.dump(det, path, compress=3)
        det.net.to(det.dev)
    else:
        joblib.dump(det, path, compress=3)


def main():
    import faulthandler
    import sys
    # Tracebacks on fatal signals only. The periodic dump_traceback_later watchdog segfaulted
    # all three GPU runs (2026-11-28) when it fired while worker threads were inside sklearn C code.
    faulthandler.enable(file=sys.stderr)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "..", "configs", "default.yaml"))
    ap.add_argument("--stages", nargs="+", default=["attack", "transfer", "defend", "ablate"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--split", default="random", choices=["random", "group", "chrono", "dedup"])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.smoke:
        cfg.update(cfg["smoke"])
    for s in a.seeds:
        run_seed(cfg, a.dataset, s, a.out, a.stages, a.split)


if __name__ == "__main__":
    main()
