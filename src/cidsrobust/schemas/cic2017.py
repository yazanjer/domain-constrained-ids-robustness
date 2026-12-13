"""CIC-IDS2017 (improved release, Engelen et al.) - fixed CICFlowMeter features.

Units: durations and inter-arrival times in microseconds; lengths in payload bytes.

Edit space (forward direction = attacker side of the flow):
  b : padding bytes added to every forward data-carrying packet (int)
  k : number of appended forward data packets (int), inserted before teardown
  s : payload size of each appended packet (int, bytes)
  d : spacing of the appended packets (ms, float)
Realisation: protocol-level no-op messages (e.g. SSH_MSG_IGNORE, FTP NOOP,
HTTP header padding, TCP payload ignored by the application) sent by the attacker.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .base import (FAMILIES, CheckResult, EditSpace, Schema, rel_close,
                   stats_from_sums, sums_from_stats)

MSS_TCP = 1460.0
MSS_UDP = 1472.0

FEATURES = [
    'Dst Port', 'Protocol', 'Flow Duration', 'Total Fwd Packet', 'Total Bwd packets',
    'Total Length of Fwd Packet', 'Total Length of Bwd Packet', 'Fwd Packet Length Max',
    'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std',
    'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean',
    'Bwd Packet Length Std', 'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std',
    'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max',
    'Fwd IAT Min', 'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags', 'Fwd RST Flags',
    'Bwd RST Flags', 'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s',
    'Packet Length Min', 'Packet Length Max', 'Packet Length Mean', 'Packet Length Std',
    'Packet Length Variance', 'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count',
    'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count', 'CWR Flag Count', 'ECE Flag Count',
    'Down/Up Ratio', 'Average Packet Size', 'Fwd Segment Size Avg', 'Bwd Segment Size Avg',
    'Fwd Bytes/Bulk Avg', 'Fwd Packet/Bulk Avg', 'Fwd Bulk Rate Avg', 'Bwd Bytes/Bulk Avg',
    'Bwd Packet/Bulk Avg', 'Bwd Bulk Rate Avg', 'Subflow Fwd Packets', 'Subflow Fwd Bytes',
    'Subflow Bwd Packets', 'Subflow Bwd Bytes', 'FWD Init Win Bytes', 'Bwd Init Win Bytes',
    'Fwd Act Data Pkts', 'Fwd Seg Size Min', 'Active Mean', 'Active Std', 'Active Max',
    'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min', 'ICMP Code', 'ICMP Type',
    'Total TCP Flow Time',
]

BACKWARD_PRIMITIVES = [
    'Total Bwd packets', 'Total Length of Bwd Packet', 'Bwd Packet Length Max',
    'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Bwd Packet Length Std',
    'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'Bwd PSH Flags', 'Bwd URG Flags', 'Bwd RST Flags', 'Bwd Header Length',
    'Bwd Segment Size Avg', 'Bwd Bytes/Bulk Avg', 'Bwd Packet/Bulk Avg', 'Bwd Bulk Rate Avg',
    'Subflow Bwd Packets', 'Subflow Bwd Bytes', 'Bwd Init Win Bytes',
]

IMMUTABLE = ['Dst Port', 'Protocol', 'ICMP Code', 'ICMP Type', 'FWD Init Win Bytes',
             'Fwd Seg Size Min', 'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count',
             'URG Flag Count', 'CWR Flag Count', 'ECE Flag Count', 'Fwd URG Flags',
             'Fwd RST Flags'] + BACKWARD_PRIMITIVES

EVASION = ['FTP-Patator', 'SSH-Patator', 'Botnet', 'Portscan', 'Infiltration',
           'Infiltration - Portscan', 'Web Attack - Brute Force', 'Web Attack - XSS',
           'Web Attack - SQL Injection', 'DoS Slowloris', 'DoS Slowhttptest']
EXCLUDED = ['DDoS', 'DoS Hulk', 'DoS GoldenEye', 'Heartbleed']


class CIC2017Schema(Schema):
    name = "cic2017"
    features = FEATURES
    label_col = "Label"
    benign_label = "BENIGN"
    evasion_classes = EVASION
    excluded_classes = EXCLUDED
    immutable = IMMUTABLE
    ddof = 1  # sample standard deviation (Apache commons-math); recalibrated on data

    def __init__(self, b_max: float = 512, k_max: float = 40, d_max_ms: float = 1000.0):
        self._build_index()
        self.edit_space = EditSpace(
            names=["pad_bytes", "n_dummy", "dummy_size", "dummy_gap_ms"],
            low=np.array([0.0, 0.0, 1.0, 0.0]),
            high=np.array([b_max, k_max, MSS_TCP, d_max_ms]),
            integer=np.array([True, True, True, False]),
            grid_points=9,
        )
        self.disabled_rules: Dict[str, float] = {}

    # ------------------------------------------------------------------
    def editable(self, X):
        p = self.col(X, 'Protocol')
        return (p == 6) | (p == 17)

    def _mss(self, X):
        return np.where(self.col(X, 'Protocol') == 17, MSS_UDP, MSS_TCP)

    def feasible_edits(self, X, E):
        """Per-flow clipping: padding and appended size must respect the MSS."""
        E = self.edit_space.clip(E.copy())
        mss = self._mss(X)
        fmax = self.col(X, 'Fwd Packet Length Max')
        E[:, 0] = np.minimum(E[:, 0], np.maximum(mss - fmax, 0))
        E[:, 2] = np.minimum(E[:, 2], mss)
        E[~self.editable(X)] = 0.0
        E[~self.editable(X), 2] = 1.0
        return E

    # ------------------------------------------------------------------
    def apply_edits(self, X: np.ndarray, E: np.ndarray, relax: Sequence[str] = ()) -> np.ndarray:
        """Delta form: Y = X + f(X, E) - f(X, 0). A zero edit reproduces X exactly, so
        extractor quirks in the released features never act as spurious perturbations."""
        E = self.feasible_edits(X, E)
        F = self._recompute(X, E, relax)
        F0 = self._recompute(X, np.where(np.arange(E.shape[1]) == 2, 1.0, 0.0) * np.ones_like(E), relax)
        Y = self._combine(X, F, F0)
        # a sample standard deviation never exceeds the range: clamp records whose released
        # statistics deviate from the extractor definition (keeps F1 consistent)
        for sd, mx, mn in (('Fwd Packet Length Std', 'Fwd Packet Length Max', 'Fwd Packet Length Min'),
                           ('Packet Length Std', 'Packet Length Max', 'Packet Length Min')):
            i, a, b = self.idx(sd), self.idx(mx), self.idx(mn)
            rng_ = np.maximum(Y[:, a] - Y[:, b], 0.0)
            over = (Y[:, i] > rng_) & (Y[:, i] != X[:, i])
            Y[over, i] = rng_[over]
        iv, isd = self.idx('Packet Length Variance'), self.idx('Packet Length Std')
        chg = (Y[:, isd] != X[:, isd]) | (Y[:, iv] != X[:, iv])
        held = rel_close(X[chg, iv], X[chg, isd] ** 2, 1e-3, 1e-3)   # same tolerance as the checker rule
        Y[chg, iv] = np.where(held, Y[chg, isd] ** 2, Y[chg, iv])
        return Y

    def _recompute(self, X: np.ndarray, E: np.ndarray, relax: Sequence[str] = ()) -> np.ndarray:
        b, k, s, d_ms = E[:, 0], E[:, 1], E[:, 2], E[:, 3]
        d = d_ms * 1000.0  # microseconds
        c = lambda n: self.col(X, n)
        Y = X.copy()
        put = lambda n, v: self.setcol(Y, n, v)
        dd = self.ddof
        tcp = c('Protocol') == 6

        # ---------------- forward lengths (F1) ----------------
        nf, nb = c('Total Fwd Packet'), c('Total Bwd packets')
        nfd = np.minimum(c('Fwd Act Data Pkts'), nf)
        Lf, Lb = c('Total Length of Fwd Packet'), c('Total Length of Bwd Packet')
        s1f, s2f = sums_from_stats(nf, c('Fwd Packet Length Mean'), c('Fwd Packet Length Std'), dd)
        s1f = Lf  # exact total
        # padding of the nfd data packets
        s2f_p = s2f + 2 * b * Lf + nfd * b ** 2
        Lf_p = Lf + b * nfd
        # appended packets
        nf_n = nf + k
        Lf_n = Lf_p + k * s
        s2f_n = s2f_p + k * s ** 2
        if "F1_bytes" not in relax:
            mean_f, std_f = stats_from_sums(nf_n, Lf_n, s2f_n, dd)
            fmax = np.where(nfd > 0, c('Fwd Packet Length Max') + b, c('Fwd Packet Length Max'))
            fmax = np.where(k > 0, np.maximum(fmax, s), fmax)
            all_data = nfd >= nf
            fmin = np.where(all_data & (nf > 0), c('Fwd Packet Length Min') + b, c('Fwd Packet Length Min'))
            fmin = np.where((k > 0) & (nf > 0), np.minimum(fmin, s), np.where(k > 0, s, fmin))
            put('Total Length of Fwd Packet', Lf_n)
            put('Fwd Packet Length Max', fmax)
            put('Fwd Packet Length Min', fmin)
            put('Fwd Packet Length Mean', mean_f)
            put('Fwd Packet Length Std', std_f)
            put('Fwd Segment Size Avg', mean_f)
            # both directions
            s1b, s2b = sums_from_stats(nb, c('Bwd Packet Length Mean'), c('Bwd Packet Length Std'), dd)
            s1b = Lb
            n_all = nf_n + nb
            mean_a, std_a = stats_from_sums(n_all, Lf_n + s1b, s2f_n + s2b, dd)
            put('Packet Length Mean', mean_a)
            put('Packet Length Std', std_a)
            put('Packet Length Variance', std_a ** 2)
            put('Packet Length Max', np.where(nb > 0, np.maximum(fmax, c('Bwd Packet Length Max')), fmax))
            put('Packet Length Min', np.where(nb > 0, np.minimum(fmin, c('Bwd Packet Length Min')), fmin))
            put('Average Packet Size', np.where(n_all > 0, (Lf_n + Lb) / np.maximum(n_all, 1), 0.0))
            sf = np.where(c('Subflow Fwd Packets') > 0, nf / np.maximum(c('Subflow Fwd Packets'), 1e-9), 1.0)
            put('Subflow Fwd Bytes', np.where(c('Subflow Fwd Packets') > 0, Lf_n / sf, c('Subflow Fwd Bytes')))

        # ---------------- forward packet counts (F2) ----------------
        if "F2_packets" not in relax:
            put('Total Fwd Packet', nf_n)
            put('Fwd Act Data Pkts', c('Fwd Act Data Pkts') + k * (s > 0))
            h = np.where(nf > 0, c('Fwd Header Length') / np.maximum(nf, 1), np.where(tcp, 32.0, 8.0))
            put('Fwd Header Length', c('Fwd Header Length') + k * np.round(h))
            put('PSH Flag Count', c('PSH Flag Count') + k * tcp)
            put('Fwd PSH Flags', c('Fwd PSH Flags') + k * tcp)
            put('ACK Flag Count', c('ACK Flag Count') + k * tcp)
            sf = np.where(c('Subflow Fwd Packets') > 0, nf / np.maximum(c('Subflow Fwd Packets'), 1e-9), 1.0)
            put('Subflow Fwd Packets', np.where(c('Subflow Fwd Packets') > 0, nf_n / sf, c('Subflow Fwd Packets')))
            ratio_floor = self._downup_floor
            du = np.where(nf_n > 0, nb / np.maximum(nf_n, 1), 0.0)
            put('Down/Up Ratio', np.floor(du) if ratio_floor else du)

        # ---------------- timing (F3) ----------------
        D = c('Flow Duration')
        D_n = D + k * d
        if "F3_duration" not in relax:
            m = np.maximum(nf + nb - 1, 0)
            s1, s2 = sums_from_stats(m, c('Flow IAT Mean'), c('Flow IAT Std'), dd)
            s1 = np.where(m > 0, D, 0.0)
            m_n = m + k
            mean_i, std_i = stats_from_sums(m_n, s1 + k * d, s2 + k * d ** 2, dd)
            put('Flow Duration', D_n)
            put('Flow IAT Mean', mean_i)
            put('Flow IAT Std', std_i)
            put('Flow IAT Max', np.where(k > 0, np.maximum(c('Flow IAT Max'), d), c('Flow IAT Max')))
            put('Flow IAT Min', np.where((k > 0) & (m > 0), np.minimum(c('Flow IAT Min'), d),
                                         np.where(k > 0, d, c('Flow IAT Min'))))
            mf = np.maximum(nf - 1, 0)
            t1, t2 = sums_from_stats(mf, c('Fwd IAT Mean'), c('Fwd IAT Std'), dd)
            t1 = c('Fwd IAT Total')
            mf_n = mf + k
            mean_fi, std_fi = stats_from_sums(mf_n, t1 + k * d, t2 + k * d ** 2, dd)
            put('Fwd IAT Total', t1 + k * d)
            put('Fwd IAT Mean', mean_fi)
            put('Fwd IAT Std', std_fi)
            put('Fwd IAT Max', np.where(k > 0, np.maximum(c('Fwd IAT Max'), d), c('Fwd IAT Max')))
            put('Fwd IAT Min', np.where((k > 0) & (mf > 0), np.minimum(c('Fwd IAT Min'), d),
                                        np.where(k > 0, d, c('Fwd IAT Min'))))
            Ds = np.maximum(D_n, 1.0) / 1e6
            Lf_cur = Y[:, self.idx('Total Length of Fwd Packet')]
            nf_cur = Y[:, self.idx('Total Fwd Packet')]
            put('Flow Bytes/s', np.where(D_n > 0, (Lf_cur + Lb) / Ds, c('Flow Bytes/s')))
            put('Flow Packets/s', np.where(D_n > 0, (nf_cur + nb) / Ds, c('Flow Packets/s')))
            put('Fwd Packets/s', np.where(D_n > 0, nf_cur / Ds, c('Fwd Packets/s')))
            put('Bwd Packets/s', np.where(D_n > 0, nb / Ds, c('Bwd Packets/s')))
            put('Total TCP Flow Time', np.where(tcp & (c('Total TCP Flow Time') > 0),
                                                c('Total TCP Flow Time') + k * d, c('Total TCP Flow Time')))
            # Active/Idle: single active period (no idle gap) -> the period grows with the flow.
            single = c('Idle Max') <= 0
            for nm in ('Active Mean', 'Active Max', 'Active Min'):
                put(nm, np.where(single & (c(nm) > 0), c(nm) + k * d, c(nm)))
        return Y

    _downup_floor = False

    def overhead(self, X, E):
        E = self.feasible_edits(X, E)
        b, k, s, d = E[:, 0], E[:, 1], E[:, 2], E[:, 3] * 1000.0
        nf = self.col(X, 'Total Fwd Packet')
        nfd = np.minimum(self.col(X, 'Fwd Act Data Pkts'), nf)
        wire = self.col(X, 'Total Length of Fwd Packet') + self.col(X, 'Fwd Header Length')
        added = b * nfd + k * s
        byte_oh = added / np.maximum(wire, 1.0)
        pkt_oh = k / np.maximum(nf, 1.0)
        time_oh = k * d / np.maximum(self.col(X, 'Flow Duration'), 1e6)
        return np.maximum(np.maximum(byte_oh, pkt_oh), time_oh)

    # ------------------------------------------------------------------
    def _rules(self, X0, X1) -> Dict[str, tuple]:
        """rule name -> (family, ok array) evaluated on X1 (with X0 as reference)."""
        c0 = lambda n: self.col(X0, n)
        c1 = lambda n: self.col(X1, n)
        dd = self.ddof
        R: Dict[str, tuple] = {}
        R['dir_unchanged'] = ("F5_direction", np.all(np.isclose(
            X1[:, [self.idx(n) for n in BACKWARD_PRIMITIVES]],
            X0[:, [self.idx(n) for n in BACKWARD_PRIMITIVES]], rtol=1e-6, atol=1e-6), axis=1))
        imm_nb = [n for n in IMMUTABLE if n not in BACKWARD_PRIMITIVES]
        R['proto_immutable'] = ("F4_protocol", np.all(np.isclose(
            X1[:, [self.idx(n) for n in imm_nb]], X0[:, [self.idx(n) for n in imm_nb]]), axis=1))
        mss = np.maximum(self._mss(X0), c0('Fwd Packet Length Max'))
        R['mss'] = ("F4_protocol", c1('Fwd Packet Length Max') <= mss + 1e-6)
        udp = c0('Protocol') == 17
        flags = ['PSH Flag Count', 'ACK Flag Count', 'Fwd PSH Flags']
        R['udp_no_new_flags'] = ("F4_protocol", ~udp | np.all(np.isclose(
            X1[:, [self.idx(n) for n in flags]], X0[:, [self.idx(n) for n in flags]]), axis=1))
        nf1, nb1 = c1('Total Fwd Packet'), c1('Total Bwd packets')
        R['fwd_count_int_monotone'] = ("F2_packets", (np.abs(nf1 - np.round(nf1)) < 1e-6) & (nf1 >= c0('Total Fwd Packet') - 1e-9))
        R['data_pkts_le_total'] = ("F2_packets", c1('Fwd Act Data Pkts') <= nf1 + 1e-9)
        R['hdr_monotone'] = ("F2_packets", c1('Fwd Header Length') >= c0('Fwd Header Length') - 1e-9)
        R['flags_le_packets'] = ("F2_packets", (c1('Fwd PSH Flags') <= nf1 + 1e-9) &
                                 (c1('ACK Flag Count') <= nf1 + nb1 + 1e-9))
        R['subflow_ratio'] = ("F2_packets", rel_close(
            c1('Subflow Fwd Packets') * np.maximum(c0('Total Fwd Packet'), 1),
            c0('Subflow Fwd Packets') * np.maximum(nf1, 1), 1e-3, 1e-3))
        Lf1 = c1('Total Length of Fwd Packet')
        R['fwd_bytes_monotone'] = ("F1_bytes", Lf1 >= c0('Total Length of Fwd Packet') - 1e-9)
        R['fwd_mean_total'] = ("F1_bytes", rel_close(c1('Fwd Packet Length Mean') * nf1, Lf1, 1e-3, 1e-2))
        R['fwd_min_mean_max'] = ("F1_bytes", (c1('Fwd Packet Length Min') <= c1('Fwd Packet Length Mean') + 1e-6) &
                                 (c1('Fwd Packet Length Mean') <= c1('Fwd Packet Length Max') + 1e-6))
        R['fwd_std_range'] = ("F1_bytes", c1('Fwd Packet Length Std') <=
                              (c1('Fwd Packet Length Max') - c1('Fwd Packet Length Min')) * (1 + 1e-2) + 1e-6)
        n_all = nf1 + nb1
        R['pkt_mean_total'] = ("F1_bytes", rel_close(c1('Packet Length Mean') * n_all,
                                                     Lf1 + c1('Total Length of Bwd Packet'), 1e-3, 1e-2))
        R['pkt_var_std'] = ("F1_bytes", rel_close(c1('Packet Length Variance'), c1('Packet Length Std') ** 2, 1e-3, 1e-3))
        R['pkt_max'] = ("F1_bytes", np.isclose(c1('Packet Length Max'),
                                               np.where(nb1 > 0, np.maximum(c1('Fwd Packet Length Max'), c1('Bwd Packet Length Max')),
                                                        c1('Fwd Packet Length Max'))))
        R['seg_avg'] = ("F1_bytes", rel_close(c1('Fwd Segment Size Avg'), c1('Fwd Packet Length Mean'), 1e-3, 1e-3))
        D1 = c1('Flow Duration')
        R['duration_monotone'] = ("F3_duration", D1 >= c0('Flow Duration') - 1e-9)
        Ds = np.maximum(D1, 1.0) / 1e6
        R['flow_bytes_rate'] = ("F3_duration", (D1 <= 0) | rel_close(c1('Flow Bytes/s'), (Lf1 + c1('Total Length of Bwd Packet')) / Ds, 1e-2, 1e-2))
        R['flow_pkts_rate'] = ("F3_duration", (D1 <= 0) | rel_close(c1('Flow Packets/s'), n_all / Ds, 1e-2, 1e-2))
        R['fwd_pkts_rate'] = ("F3_duration", (D1 <= 0) | rel_close(c1('Fwd Packets/s'), nf1 / Ds, 1e-2, 1e-2))
        R['bwd_pkts_rate'] = ("F3_duration", (D1 <= 0) | rel_close(c1('Bwd Packets/s'), nb1 / Ds, 1e-2, 1e-2))
        R['iat_sum_duration'] = ("F3_duration", (n_all <= 1) | rel_close(c1('Flow IAT Mean') * (n_all - 1), D1, 1e-2, 1.0))
        R['iat_max_le_duration'] = ("F3_duration", c1('Flow IAT Max') <= D1 + 1.0)
        R['fwd_iat_total_le_duration'] = ("F3_duration", c1('Fwd IAT Total') <= D1 + 1.0)
        R['fwd_iat_mean_total'] = ("F3_duration", (nf1 <= 1) | rel_close(c1('Fwd IAT Mean') * (nf1 - 1), c1('Fwd IAT Total'), 1e-2, 1.0))
        R['iat_order'] = ("F3_duration", (c1('Flow IAT Min') <= c1('Flow IAT Mean') + 1e-6) & (c1('Flow IAT Mean') <= c1('Flow IAT Max') + 1e-6))
        return R

    def check(self, X0, X1) -> CheckResult:
        R1 = self._rules(X0, X1)
        R0 = self._rules(X0, X0)
        detail, fam = {}, {f: np.ones(len(X0), bool) for f in FAMILIES}
        for name, (family, ok1) in R1.items():
            if name in self.disabled_rules:
                continue
            ok0 = R0[name][1]
            ok = ok1 | ~ok0  # a rule is only required where it holds on the original flow
            detail[name] = ok
            fam[family] &= ok
        allok = np.ones(len(X0), bool)
        for f in FAMILIES:
            allok &= fam[f]
        return CheckResult(ok=allok, per_family=fam, detail=detail)

    def calibrate(self, X: np.ndarray, min_pass: float = 0.98) -> Dict[str, float]:
        """Clean-data pass rate of each identity; rules below min_pass are disabled
        (extractor quirks) and reported. Also chooses ddof and Down/Up convention."""
        best = None
        for dd in (0, 1):
            self.ddof = dd
            for fl in (False, True):
                self._downup_floor = fl
                Z = np.zeros((len(X), self.edit_space.dim)); Z[:, 2] = 1.0
                Y = self._recompute(X, Z)
                err = np.nanmean(np.abs(Y - X) / (np.abs(X) + 1.0))
                if best is None or err < best[0]:
                    best = (err, dd, fl)
        _, self.ddof, self._downup_floor = best
        R = self._rules(X, X)
        rates = {n: float(np.mean(ok)) for n, (_, ok) in R.items()}
        self.disabled_rules = {n: r for n, r in rates.items() if r < min_pass}
        return rates
