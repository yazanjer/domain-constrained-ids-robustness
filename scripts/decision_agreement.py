"""do discrepancies between the analytic recomputation and an independent
packet-level extractor change detector decisions? (CPU only)

Per seed: independently generated synthetic SSH-like TCP sessions (scripts/validate_problem_space.py) are edited at
packet level and both traces are processed with the Python CICFlowMeter. All 83 CIC-IDS2017 features are filled
from the extractor where it reports them (time features converted to microseconds; Protocol 6, Dst Port 22; the
remaining features copied from the original flow). The analytic recomputation g(x, e) of the original flow is
compared with the features extracted from the edited traffic by the decisions of CIC-IDS2017 detectors trained with
the configuration of the main runs on the same seed's training partition, at tau = 0.5 and at the validation-
calibrated 1 % FPR threshold. The sessions come from a different extractor and generator than the training data, so
the clean decisions themselves are not meaningful; only the agreement between the two feature vectors is.

Usage: python scripts/decision_agreement.py OUT_DIR MODEL [MODEL ...] [--seeds 0 1 2 3 4] [--n 400]
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import validate_problem_space as V  # noqa: E402
from cidsrobust import data as D  # noqa: E402
from cidsrobust.models import make_detector  # noqa: E402

EXTRA = {'bwd_pkt_len_min': 'Bwd Packet Length Min', 'bwd_pkt_len_std': 'Bwd Packet Length Std',
         'bwd_iat_std': 'Bwd IAT Std', 'bwd_iat_max': 'Bwd IAT Max', 'bwd_iat_min': 'Bwd IAT Min',
         'bwd_psh_flags': 'Bwd PSH Flags', 'fwd_urg_flags': 'Fwd URG Flags', 'bwd_urg_flags': 'Bwd URG Flags',
         'pkt_len_min': 'Packet Length Min', 'pkt_len_var': 'Packet Length Variance', 'fin_flag_cnt': 'FIN Flag Count',
         'syn_flag_cnt': 'SYN Flag Count', 'rst_flag_cnt': 'RST Flag Count', 'urg_flag_cnt': 'URG Flag Count',
         'cwr_flag_count': 'CWR Flag Count', 'ece_flag_cnt': 'ECE Flag Count', 'fwd_seg_size_avg': 'Fwd Segment Size Avg',
         'bwd_seg_size_avg': 'Bwd Segment Size Avg', 'fwd_byts_b_avg': 'Fwd Bytes/Bulk Avg',
         'fwd_pkts_b_avg': 'Fwd Packet/Bulk Avg', 'fwd_blk_rate_avg': 'Fwd Bulk Rate Avg',
         'bwd_byts_b_avg': 'Bwd Bytes/Bulk Avg', 'bwd_pkts_b_avg': 'Bwd Packet/Bulk Avg',
         'bwd_blk_rate_avg': 'Bwd Bulk Rate Avg', 'subflow_bwd_pkts': 'Subflow Bwd Packets',
         'subflow_bwd_byts': 'Subflow Bwd Bytes', 'init_fwd_win_byts': 'FWD Init Win Bytes',
         'init_bwd_win_byts': 'Bwd Init Win Bytes', 'fwd_seg_size_min': 'Fwd Seg Size Min',
         'active_mean': 'Active Mean', 'active_std': 'Active Std', 'active_max': 'Active Max', 'active_min': 'Active Min',
         'idle_mean': 'Idle Mean', 'idle_std': 'Idle Std', 'idle_max': 'Idle Max', 'idle_min': 'Idle Min'}
TIME = ('flow_duration', 'flow_iat', 'fwd_iat', 'bwd_iat', 'active', 'idle')


def traces(seed, n):
    rng = np.random.default_rng(1000 + seed)          # independent of the training seeds and of the earlier check
    S = D.get_schema("cic2017")
    edits, orig, edited = [], [], []
    for i in range(n):
        mal = rng.random() < 0.5
        st = rng.bit_generator.state
        o = [p for p, *_ in V.session(rng, i, mal)]
        rng.bit_generator.state = st
        e = (float(rng.integers(0, 200)), float(rng.integers(0, 6)), float(rng.integers(1, 1000)), float(rng.uniform(1, 300)))
        rng.bit_generator.state = st
        ed = V.session(rng, i, mal, edit=e)
        orig += o; edited += ed; edits.append(e)
    with tempfile.TemporaryDirectory() as td:
        A = V.extract(orig, os.path.join(td, "orig")); B = V.extract(edited, os.path.join(td, "edit"))
    A = A[A.dst_port == 22].set_index("src_port").sort_index()
    B = B[B.dst_port == 22].set_index("src_port").sort_index()
    common = A.index.intersection(B.index)
    E = np.array(edits)[np.array(common) - 20000]
    X = np.zeros((len(common), len(S.features))); Xb = np.zeros_like(X)
    for c, f in {**V.MAP, **EXTRA}.items():
        if c not in A.columns:
            continue
        sc = 1e6 if c.startswith(TIME) else 1.0
        X[:, S.features.index(f)] = A.loc[common, c].to_numpy(float) * sc
        Xb[:, S.features.index(f)] = B.loc[common, c].to_numpy(float) * sc
    for f, v in (('Protocol', 6), ('Dst Port', 22)):
        X[:, S.features.index(f)] = Xb[:, S.features.index(f)] = v
    Em = E.copy(); Em[:, 2] = E[:, 2] + V.HDR
    best = None
    for dd in (0, 1):
        S.ddof = dd
        P = S.apply_edits(X, Em)
        err = np.nanmedian(np.abs(P - Xb) / (np.abs(Xb) + 1e-9))
        if best is None or err < best[0]:
            best = (err, P)
    return X, best[1], Xb


def thr_at(p_benign, alpha):
    s = np.sort(p_benign)[::-1]
    k = int(np.floor(alpha * len(s)))
    return s[k] + 1e-12 if k < len(s) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("models", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4]); ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    schema = D.get_schema("cic2017"); ds = D.load("cic2017", schema)
    params = json.load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "tuned", "cic2017.json")))
    rows = []
    for s in a.seeds:
        X, P, Xb = traces(s, a.n)
        tr, va, te = D.split(ds, s, 200_000, 200_000)
        for m in a.models:
            det = make_detector(m, s, schema.cat_idx(), params.get(m))
            det.fit(ds.X[tr], ds.y[tr], ds.X[va], ds.y[va])
            t1 = thr_at(det.proba(ds.X[va][ds.y[va] == 0]), 0.01)
            pP, pB, pX = det.proba(P), det.proba(Xb), det.proba(X)
            from scipy.stats import spearmanr
            rho = float(spearmanr(pP, pB).correlation)
            qs = {f"q{int(q * 100)} of original scores": float(np.quantile(pX, q)) for q in (0.25, 0.5, 0.75)}
            for name, t in (("tau=0.5", 0.5), ("FPR=1% (val)", t1), *qs.items()):
                dP, dB = pP >= t, pB >= t
                rows.append(dict(seed=s, model=m, threshold=name, n=len(P), agree=float(np.mean(dP == dB)),
                                 alert_analytic=float(dP.mean()), alert_extracted=float(dB.mean()),
                                 alert_original=float((pX >= t).mean()),
                                 median_abs_score_diff=float(np.median(np.abs(pP - pB))), spearman=rho, threshold_value=float(t)))
            print(pd.DataFrame(rows[-5:]).round(4).to_string(index=False), flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, f"decision_agreement_{'_'.join(a.models)}.csv"), index=False)


if __name__ == "__main__":
    main()
