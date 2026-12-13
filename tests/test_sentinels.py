import sys, numpy as np
sys.path.insert(0, "src")
from cidsrobust.schemas.cic2017 import CIC2017Schema
from cidsrobust.schemas.synth_cic import synthetic_dataset
S = CIC2017Schema()
X, y, c, _ = synthetic_dataset(300, seed=2)
X[:, S.idx('FWD Init Win Bytes')] = -1; X[:150, S.idx('Bwd Init Win Bytes')] = -1   # CICFlowMeter sentinels
S.calibrate(X)
E = S.edit_space.sample(len(X), np.random.default_rng(0))
r = S.check(X, S.apply_edits(X, E))
print("edits with -1 sentinels realisable:", r.ok.mean())
assert r.ok.mean() == 1.0
print("repair keeps immutables:", np.allclose(S.repair(X, X * 1.1)[:, ~S.mutable_mask()], X[:, ~S.mutable_mask()]))
