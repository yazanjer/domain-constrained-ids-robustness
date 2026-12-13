"""Reference packet-level flow model for the CICFlowMeter schema.

Used for (i) unit tests of the analytic edit recomputation against packet-level
edits and (ii) synthetic data for CPU smoke tests. It is not a replacement for
CICFlowMeter; the problem-space validation uses the Python CICFlowMeter package.
"""
from __future__ import annotations

import numpy as np

from .cic2017 import FEATURES

ACTIVITY_TIMEOUT = 5e6  # microseconds


def _stats(v, ddof=1):
    v = np.asarray(v, float)
    if len(v) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    std = float(np.std(v, ddof=ddof)) if len(v) > ddof else 0.0
    return float(v.sum()), float(v.mean()), std, float(v.max()), float(v.min())


def flow_features(pk, proto=6, dport=22, ddof=1):
    """pk: list of (t_us, dir(+1 fwd/-1 bwd), payload_len, header_len, flags_set)."""
    pk = sorted(pk, key=lambda p: p[0])
    t = np.array([p[0] for p in pk], float)
    dr = np.array([p[1] for p in pk])
    ln = np.array([p[2] for p in pk], float)
    hd = np.array([p[3] for p in pk], float)
    fl = [p[4] for p in pk]
    f, b = dr > 0, dr < 0
    F = dict.fromkeys(FEATURES, 0.0)
    F['Dst Port'], F['Protocol'] = dport, proto
    D = t[-1] - t[0]
    F['Flow Duration'] = D
    nf, nb = int(f.sum()), int(b.sum())
    F['Total Fwd Packet'], F['Total Bwd packets'] = nf, nb
    sf, mf, stf, xf, nf_ = _stats(ln[f], ddof)
    sb, mb, stb, xb, nb_ = _stats(ln[b], ddof)
    F['Total Length of Fwd Packet'], F['Total Length of Bwd Packet'] = sf, sb
    F['Fwd Packet Length Max'], F['Fwd Packet Length Min'] = xf, nf_
    F['Fwd Packet Length Mean'], F['Fwd Packet Length Std'] = mf, stf
    F['Bwd Packet Length Max'], F['Bwd Packet Length Min'] = xb, nb_
    F['Bwd Packet Length Mean'], F['Bwd Packet Length Std'] = mb, stb
    Ds = max(D, 1.0) / 1e6
    F['Flow Bytes/s'] = (sf + sb) / Ds if D > 0 else 0.0
    F['Flow Packets/s'] = (nf + nb) / Ds if D > 0 else 0.0
    iat = np.diff(t)
    _, F['Flow IAT Mean'], F['Flow IAT Std'], F['Flow IAT Max'], F['Flow IAT Min'] = _stats(iat, ddof)
    fi = np.diff(t[f])
    F['Fwd IAT Total'], F['Fwd IAT Mean'], F['Fwd IAT Std'], F['Fwd IAT Max'], F['Fwd IAT Min'] = _stats(fi, ddof)
    bi = np.diff(t[b])
    F['Bwd IAT Total'], F['Bwd IAT Mean'], F['Bwd IAT Std'], F['Bwd IAT Max'], F['Bwd IAT Min'] = _stats(bi, ddof)
    has = lambda flag, mask: float(sum(1 for i in np.where(mask)[0] if flag in fl[i]))
    F['Fwd PSH Flags'], F['Bwd PSH Flags'] = has('P', f), has('P', b)
    F['Fwd URG Flags'], F['Bwd URG Flags'] = has('U', f), has('U', b)
    F['Fwd RST Flags'], F['Bwd RST Flags'] = has('R', f), has('R', b)
    F['Fwd Header Length'], F['Bwd Header Length'] = hd[f].sum(), hd[b].sum()
    F['Fwd Packets/s'] = nf / Ds if D > 0 else 0.0
    F['Bwd Packets/s'] = nb / Ds if D > 0 else 0.0
    _, F['Packet Length Mean'], F['Packet Length Std'], F['Packet Length Max'], F['Packet Length Min'] = _stats(ln, ddof)
    F['Packet Length Variance'] = F['Packet Length Std'] ** 2
    allm = np.ones(len(pk), bool)
    for nm, fg in [('FIN', 'F'), ('SYN', 'S'), ('RST', 'R'), ('PSH', 'P'), ('ACK', 'A'), ('URG', 'U'), ('CWR', 'C'), ('ECE', 'E')]:
        F[f'{nm} Flag Count'] = has(fg, allm)
    F['Down/Up Ratio'] = nb / nf if nf > 0 else 0.0
    F['Average Packet Size'] = (sf + sb) / len(pk)
    F['Fwd Segment Size Avg'], F['Bwd Segment Size Avg'] = mf, mb
    F['Subflow Fwd Packets'], F['Subflow Fwd Bytes'] = nf, sf
    F['Subflow Bwd Packets'], F['Subflow Bwd Bytes'] = nb, sb
    F['FWD Init Win Bytes'], F['Bwd Init Win Bytes'] = 64240.0, 65160.0
    F['Fwd Act Data Pkts'] = float(np.sum(ln[f] > 0))
    F['Fwd Seg Size Min'] = hd[f].min() if nf else 0.0
    gaps = iat > ACTIVITY_TIMEOUT
    if gaps.any():
        starts = np.r_[0, np.where(gaps)[0] + 1]
        ends = np.r_[np.where(gaps)[0], len(t) - 1]
        act = t[ends] - t[starts]
        idle = iat[gaps]
        _, F['Active Mean'], F['Active Std'], F['Active Max'], F['Active Min'] = _stats(act, ddof)
        _, F['Idle Mean'], F['Idle Std'], F['Idle Max'], F['Idle Min'] = _stats(idle, ddof)
    else:
        F['Active Mean'] = F['Active Max'] = F['Active Min'] = D
    F['Total TCP Flow Time'] = D if proto == 6 else 0.0
    return np.array([F[c] for c in FEATURES], float)


def edit_packets(pk, b, k, s, d_ms, hdr=32):
    """Packet-level realisation of an edit: pad forward data packets by b bytes;
    append k forward packets of s bytes spaced d ms after the last packet."""
    out = [(t, dr, ln + (b if (dr > 0 and ln > 0) else 0), h, fl) for (t, dr, ln, h, fl) in pk]
    t_last = max(p[0] for p in pk)
    for j in range(1, int(k) + 1):
        out.append((t_last + j * d_ms * 1000.0, +1, s, hdr, {'P', 'A'}))
    return out


def random_flow(rng, malicious: bool):
    """Toy generator: brute-force-like (malicious) versus web-like (benign) TCP sessions."""
    t = 0.0
    pk = [(t, +1, 0, 32, {'S'}), (t + 100, -1, 0, 32, {'S', 'A'}), (t + 150, +1, 0, 32, {'A'})]
    t += 150
    n = rng.integers(3, 14) if malicious else rng.integers(3, 30)
    for _ in range(n):
        t += rng.exponential(1.2e5 if malicious else 6e4)
        pk.append((t, +1, int(rng.integers(20, 300) if malicious else rng.integers(60, 1200)), 32, {'P', 'A'}))
        t += rng.exponential(1e3)
        pk.append((t, -1, int(rng.integers(20, 120) if malicious else rng.integers(500, 1460)), 32, {'P', 'A'}))
    t += rng.exponential(1e3)
    pk.append((t, +1, int(rng.integers(20, 90) if malicious else rng.integers(100, 400)), 32, {'P', 'A'}))  # last packet forward
    return pk


def synthetic_dataset(n=4000, seed=0, frac_mal=0.4):
    rng = np.random.default_rng(seed)
    X, y, cls, flows = [], [], [], []
    for i in range(n):
        m = rng.random() < frac_mal
        pk = random_flow(rng, m)
        X.append(flow_features(pk, dport=22))
        y.append(int(m))
        cls.append('SSH-Patator' if m else 'BENIGN')
        flows.append(pk)
    return np.array(X), np.array(y), np.array(cls), flows
