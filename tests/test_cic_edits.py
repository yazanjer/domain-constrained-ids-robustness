import sys, numpy as np
sys.path.insert(0, "src")
from cidsrobust.schemas.cic2017 import CIC2017Schema, FEATURES
from cidsrobust.schemas.synth_cic import synthetic_dataset, flow_features, edit_packets
S = CIC2017Schema()
X, y, cls, flows = synthetic_dataset(400, seed=1)
rates = S.calibrate(X)
print("ddof", S.ddof, "floor", S._downup_floor, "disabled", S.disabled_rules)
rng = np.random.default_rng(0)
E = S.edit_space.sample(len(X), rng); E = S.feasible_edits(X, E)
Xa = S.apply_edits(X, E)
Xp = np.array([flow_features(edit_packets(pk, *e)) for pk, e in zip(flows, E)])
rel = np.abs(Xa - Xp) / (np.abs(Xp) + 1.0)
bad = rel.max(0)
for i in np.argsort(-bad)[:12]: print(f"{FEATURES[i]:32s} max rel err {bad[i]:.2e}  mean {rel[:,i].mean():.2e}")
res = S.check(X, Xa); print("checker on analytic edits:", res.ok.mean(), {k: v.mean() for k, v in res.per_family.items()})
res = S.check(X, Xp); print("checker on packet-level edits:", res.ok.mean())
# unconstrained random perturbation should violate
Xr = X * (1 + 0.1 * rng.standard_normal(X.shape)); res = S.check(X, np.maximum(Xr, 0))
print("checker on random noise:", res.ok.mean(), {k: round(v.mean(), 3) for k, v in res.per_family.items()})
print("overhead median", np.median(S.overhead(X, E)))
