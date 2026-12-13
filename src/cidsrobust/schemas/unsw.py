"""UNSW-NB15 official partitions (Argus/Bro features).

Identities verified on the released data (RunPod probe, 2026-11-27):
  rate  = (spkts + dpkts - 1) / dur                 (99.98 % within 1e-2)
  sload = 8 sbytes (spkts - 1) / (spkts dur)         (99.9 %)
  smean = sbytes / spkts (rounded)                   (98.2 %)
  tcprtt = synack + ackdat                           (100 %)
sjit/djit (undocumented jitter estimator) and stcpb/dtcpb (random initial sequence
numbers) cannot be recomputed under edits and are removed from the feature set.

Edit space (source = attacker):
  k   appended source packets (int)
  s   wire size of appended packets (bytes, int)
  d   spacing of appended packets (ms)
  ttl index into the set of initial-TTL values observed in the training data (0 = keep)
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .base import FAMILIES, CheckResult, EditSpace, Schema, rel_close

CATEGORICAL = ['proto', 'service', 'state']
FEATURES = ['dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate',
            'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss', 'sinpkt', 'dinpkt', 'swin', 'dwin',
            'tcprtt', 'synack', 'ackdat', 'smean', 'dmean', 'trans_depth', 'response_body_len',
            'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
            'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd', 'ct_flw_http_mthd', 'ct_src_ltm',
            'ct_srv_dst', 'is_sm_ips_ports']
BACKWARD = ['dpkts', 'dbytes', 'dttl', 'dloss', 'dinpkt', 'dwin', 'dmean', 'trans_depth', 'response_body_len']
IMMUTABLE = ['proto', 'service', 'state', 'sloss', 'swin', 'tcprtt', 'synack', 'ackdat', 'ct_srv_src',
             'ct_dst_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'is_ftp_login',
             'ct_ftp_cmd', 'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports'] + BACKWARD
EVASION = ['Generic', 'Exploits', 'Fuzzers', 'DoS', 'Reconnaissance', 'Analysis', 'Backdoor', 'Shellcode', 'Worms']
MTU = 1500.0


class UNSWSchema(Schema):
    name = "unsw"
    features = FEATURES
    label_col = "attack_cat"
    benign_label = "Normal"
    evasion_classes = EVASION
    excluded_classes = ()
    immutable = IMMUTABLE

    def __init__(self, k_max=40, d_max_ms=1000.0):
        self._build_index()
        self.ttl_values = np.array([254.0, 62.0, 31.0, 63.0, 29.0, 32.0, 255.0, 30.0])
        self.ttl_lookup: Dict[tuple, float] = {}
        self.edit_space = EditSpace(
            names=["n_dummy", "dummy_size", "dummy_gap_ms", "ttl_choice"],
            low=np.array([0.0, 60.0, 0.0, 0.0]),
            high=np.array([k_max, MTU, d_max_ms, float(len(self.ttl_values))]),
            integer=np.array([True, True, False, True]), grid_points=9)
        self.disabled_rules: Dict[str, float] = {}

    def cat_idx(self):
        return [self.idx(c) for c in CATEGORICAL]

    def editable(self, X):
        return self.col(X, 'spkts') >= 1

    def feasible_edits(self, X, E):
        E = self.edit_space.clip(E.copy())
        E[~self.editable(X)] = np.array([0.0, 60.0, 0.0, 0.0])
        return E

    def _ttl_after(self, X, choice):
        sttl = self.col(X, 'sttl').copy()
        ct = self.col(X, 'ct_state_ttl').copy()
        st, dt = self.col(X, 'state'), self.col(X, 'dttl')
        for i in np.where(choice > 0)[0]:
            v = self.ttl_values[int(choice[i]) - 1]
            key = (st[i], v, dt[i])
            if key in self.ttl_lookup:
                sttl[i], ct[i] = v, self.ttl_lookup[key]
        return sttl, ct

    def apply_edits(self, X, E, relax: Sequence[str] = ()):
        E = self.feasible_edits(X, E)
        F = self._recompute(X, E, relax)
        Z = np.zeros_like(E); Z[:, 1] = 60.0
        F0 = self._recompute(X, Z, relax)
        Y = self._combine(X, F, F0)
        # smean is the rounded mean packet size: recompute it exactly wherever the record satisfies it
        sm, sb, sp = self.idx('smean'), self.idx('sbytes'), self.idx('spkts')
        held = np.abs(X[:, sm] - X[:, sb] / np.maximum(X[:, sp], 1)) <= 1.0
        chg = held & (Y[:, sb] != X[:, sb]) & ("F1_bytes" not in relax)
        Y[chg, sm] = np.round(Y[chg, sb] / np.maximum(Y[chg, sp], 1))
        return Y

    def _recompute(self, X, E, relax=()):
        k, s, d, ch = E[:, 0], E[:, 1], E[:, 2], E[:, 3]
        c = lambda n: self.col(X, n)
        Y = X.copy()
        put = lambda n, v: self.setcol(Y, n, v)
        sp, dp, sb, db, dur = c('spkts'), c('dpkts'), c('sbytes'), c('dbytes'), c('dur')
        sp_n, sb_n = sp + k, sb + k * s
        if "F2_packets" not in relax:
            put('spkts', sp_n)
        if "F1_bytes" not in relax:
            put('sbytes', sb_n)
            put('smean', np.where(sp_n > 0, np.round(sb_n / np.maximum(sp_n, 1)), 0.0))   # released as integer
        if "F3_duration" not in relax:
            dur_n = dur + k * d / 1000.0
            pos = dur_n > 0
            put('dur', dur_n)
            put('rate', np.where(pos, (sp_n + dp - 1) / np.maximum(dur_n, 1e-9), c('rate')))
            put('sload', np.where(pos & (sp_n > 0), 8 * sb_n * (sp_n - 1) / (np.maximum(sp_n, 1) * np.maximum(dur_n, 1e-9)), c('sload')))
            put('dload', np.where(pos & (dp > 0), 8 * db * (dp - 1) / (np.maximum(dp, 1) * np.maximum(dur_n, 1e-9)), c('dload')))
            put('sinpkt', np.where(sp_n > 1, (c('sinpkt') * np.maximum(sp - 1, 0) + k * d) / np.maximum(sp_n - 1, 1), c('sinpkt')))
        if "F4_protocol" not in relax:
            sttl, ct = self._ttl_after(X, ch)
            put('sttl', sttl)
            put('ct_state_ttl', ct)
        else:
            put('sttl', np.where(ch > 0, self.ttl_values[np.maximum(ch.astype(int) - 1, 0)], c('sttl')))
        return Y

    def overhead(self, X, E):
        E = self.feasible_edits(X, E)
        k, s, d = E[:, 0], E[:, 1], E[:, 2]
        byte_oh = k * s / np.maximum(self.col(X, 'sbytes'), 1.0)
        pkt_oh = k / np.maximum(self.col(X, 'spkts'), 1.0)
        time_oh = k * d / 1000.0 / np.maximum(self.col(X, 'dur'), 1.0)
        return np.maximum(np.maximum(byte_oh, pkt_oh), time_oh)

    def _rules(self, X0, X1):
        c0 = lambda n: self.col(X0, n)
        c1 = lambda n: self.col(X1, n)
        R = {}
        ix = lambda L: [self.idx(n) for n in L]
        R['dir_unchanged'] = ("F5_direction", np.all(np.isclose(X1[:, ix(BACKWARD)], X0[:, ix(BACKWARD)]), axis=1))
        imm = [n for n in IMMUTABLE if n not in BACKWARD]
        R['proto_immutable'] = ("F4_protocol", np.all(np.isclose(X1[:, ix(imm)], X0[:, ix(imm)]), axis=1))
        allowed = np.isin(c1('sttl'), np.r_[self.ttl_values]) | np.isclose(c1('sttl'), c0('sttl'))
        R['ttl_valid'] = ("F4_protocol", allowed & (c1('sttl') <= 255))
        if self.ttl_lookup:
            look = np.array([self.ttl_lookup.get((a, b_, e), np.nan) for a, b_, e in
                             zip(c1('state'), c1('sttl'), c1('dttl'))])
            R['ct_state_ttl'] = ("F4_protocol", np.isnan(look) & np.isclose(c1('sttl'), c0('sttl')) | np.isclose(look, c1('ct_state_ttl')))
        R['mtu'] = ("F4_protocol", c1('smean') <= np.maximum(MTU, c0('smean')) + 1)
        sp1 = c1('spkts')
        R['spkts_int_monotone'] = ("F2_packets", (np.abs(sp1 - np.round(sp1)) < 1e-6) & (sp1 >= c0('spkts') - 1e-9))
        R['sbytes_monotone'] = ("F1_bytes", c1('sbytes') >= c0('sbytes') - 1e-9)
        R['smean_identity'] = ("F1_bytes", np.abs(c1('smean') - c1('sbytes') / np.maximum(sp1, 1)) <= 1.0 + 1e-6)
        dur1 = c1('dur')
        R['dur_monotone'] = ("F3_duration", dur1 >= c0('dur') - 1e-12)
        pos = dur1 > 0
        R['rate_identity'] = ("F3_duration", ~pos | rel_close(c1('rate'), (sp1 + c1('dpkts') - 1) / np.maximum(dur1, 1e-9), 1e-2, 1e-3))
        R['sload_identity'] = ("F3_duration", ~pos | (sp1 <= 0) | rel_close(
            c1('sload'), 8 * c1('sbytes') * (sp1 - 1) / (np.maximum(sp1, 1) * np.maximum(dur1, 1e-9)), 1e-2, 1e-3))
        R['sinpkt_le_dur'] = ("F3_duration", c1('sinpkt') * np.maximum(sp1 - 1, 0) <= dur1 * 1000.0 * 1.05 + 1.0)
        return R

    def check(self, X0, X1):
        R1, R0 = self._rules(X0, X1), self._rules(X0, X0)
        detail, fam = {}, {f: np.ones(len(X0), bool) for f in FAMILIES}
        for name, (family, ok1) in R1.items():
            if name in self.disabled_rules:
                continue
            ok = ok1 | ~R0[name][1]
            detail[name] = ok
            fam[family] &= ok
        allok = np.ones(len(X0), bool)
        for f in FAMILIES:
            allok &= fam[f]
        return CheckResult(ok=allok, per_family=fam, detail=detail)

    def calibrate(self, X, min_pass=0.98):
        # TTL -> ct_state_ttl lookup (majority value per (state, sttl, dttl))
        from collections import Counter, defaultdict
        cnt = defaultdict(Counter)
        for a, b_, e, v in zip(self.col(X, 'state'), self.col(X, 'sttl'), self.col(X, 'dttl'), self.col(X, 'ct_state_ttl')):
            cnt[(a, b_, e)][v] += 1
        self.ttl_lookup = {k_: c_.most_common(1)[0][0] for k_, c_ in cnt.items()}
        R = self._rules(X, X)
        rates = {n: float(np.mean(ok)) for n, (_, ok) in R.items()}
        self.disabled_rules = {n: r for n, r in rates.items() if r < min_pass}
        return rates
