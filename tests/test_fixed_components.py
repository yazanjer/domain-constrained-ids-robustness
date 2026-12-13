import sys, numpy as np
sys.path.insert(0, "src")
from cidsrobust.schemas.cic2017 import CIC2017Schema
from cidsrobust.schemas.synth_cic import synthetic_dataset
from cidsrobust.attacks.resa import resa
S = CIC2017Schema(); X, y, c, _ = synthetic_dataset(200, seed=4); S.calibrate(X)
es = S.edit_space; es.high = es.low.copy(); es.high[0] = 512   # padding only
r = resa(lambda Z: 1 / (1 + np.exp(-(Z[:, 5] - 300) / 50)), S, X, 0.2, queries=60)
assert np.isfinite(r.E).all() and S.check(X, r.X_adv).ok.all() and np.all(r.E[:, 1] == 0)
print("fixed-component RESA ok")


def test_lgbm_leaf_values_bounded_on_separable_data():
    """LightGBM without L2 diverges on near-separable, heavy-tailed data; reg_lambda keeps it bounded."""
    from cidsrobust.models import make_detector
    rng = np.random.default_rng(0)
    n = 20000
    y = (rng.random(n) < 0.25).astype(int)
    X = np.abs(rng.standard_cauchy((n, 6))) * 1e6
    X[:, 0] = np.where(y == 1, 5e7 + rng.random(n), rng.random(n) * 1e3)
    d = make_detector("lgbm", 0, [], dict(num_leaves=31, learning_rate=0.2)).fit(X, y)
    raw = d.model.predict(X, raw_score=True)
    assert np.abs(raw).max() < 100
