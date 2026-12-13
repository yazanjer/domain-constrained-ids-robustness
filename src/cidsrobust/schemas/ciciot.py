"""CIC-IoT2023 (per-pcap CSV release, 39 window-aggregate features over ~10 packets).

The released features aggregate both directions inside a packet window, so the
attacker's share of each window is unknown. The edit model therefore assumes that
the attacker controls every packet of a window of its own attack traffic; it is an
over-approximation of attacker capability (an upper bound on T2 vulnerability) and
results on this dataset are reported separately from the exact T2 datasets.

Edit space: b padding bytes per packet (int), d added inter-packet delay (ms),
t TTL shift (int, result clipped to [1, 255]).
Identities (verified on the release): Tot sum = AVG x Number; Tot size = AVG;
Variance = Std^2.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .base import FAMILIES, CheckResult, EditSpace, Schema, rel_close

FEATURES = ['Header_Length', 'Protocol Type', 'Time_To_Live', 'Rate', 'fin_flag_number',
            'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number',
            'ece_flag_number', 'cwr_flag_number', 'ack_count', 'syn_count', 'fin_count',
            'rst_count', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 'TCP', 'UDP',
            'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC', 'Tot sum', 'Min', 'Max', 'AVG', 'Std',
            'Tot size', 'IAT', 'Number', 'Variance']
STRUCTURAL = ['Header_Length', 'Protocol Type', 'fin_flag_number', 'syn_flag_number', 'rst_flag_number',
              'psh_flag_number', 'ack_flag_number', 'ece_flag_number', 'cwr_flag_number', 'ack_count',
              'syn_count', 'fin_count', 'rst_count', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC',
              'TCP', 'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC', 'Number', 'Std', 'Variance']
EVASION_PREFIX = ('Recon', 'SqlInjection', 'XSS', 'CommandInjection', 'BrowserHijacking',
                  'Backdoor_Malware', 'Uploading_Attack', 'DictionaryBruteForce', 'DNS_Spoofing',
                  'MITM-ArpSpoofing', 'VulnerabilityScan')
EXCLUDED_PREFIX = ('DDoS', 'DoS', 'Mirai')
FRAME_MAX = 1514.0


class CICIoTSchema(Schema):
    name = "ciciot"
    features = FEATURES
    label_col = "Label"
    benign_label = "BENIGN"
    immutable = STRUCTURAL

    def __init__(self, b_max=512, d_max_ms=50.0, ttl_max=64):
        self._build_index()
        self.edit_space = EditSpace(
            names=["pad_bytes", "delay_ms", "ttl_shift"],
            low=np.array([0.0, 0.0, -float(ttl_max)]), high=np.array([float(b_max), d_max_ms, float(ttl_max)]),
            integer=np.array([True, False, True]), grid_points=13)
        self.disabled_rules: Dict[str, float] = {}

    @staticmethod
    def is_evasion(cls_name: str) -> bool:
        return cls_name.startswith(EVASION_PREFIX)

    @staticmethod
    def is_excluded(cls_name: str) -> bool:
        return cls_name.startswith(EXCLUDED_PREFIX)

    def editable(self, X):
        return self.col(X, 'Number') >= 1

    def feasible_edits(self, X, E):
        E = self.edit_space.clip(E.copy())
        mx = self.col(X, 'Max')
        E[:, 0] = np.where(mx < FRAME_MAX, np.minimum(E[:, 0], FRAME_MAX - mx), 0.0)
        return E

    def apply_edits(self, X, E, relax: Sequence[str] = ()):
        E = self.feasible_edits(X, E)
        b, d, t = E[:, 0], E[:, 1] / 1000.0, E[:, 2]
        c = lambda n: self.col(X, n)
        Y = X.copy()
        put = lambda n, v: self.setcol(Y, n, v)
        if "F1_bytes" not in relax:
            for n in ('Min', 'Max', 'AVG', 'Tot size'):
                put(n, c(n) + b)
            put('Tot sum', c('Tot sum') + b * c('Number'))
        if "F3_duration" not in relax:
            iat = c('IAT')
            put('IAT', iat + d)
            put('Rate', np.where(d > 0, 1.0 / (1.0 / np.maximum(c('Rate'), 1e-9) + d), c('Rate')))
        put('Time_To_Live', np.clip(c('Time_To_Live') + t, 1.0, 255.0) if "F4_protocol" not in relax
            else c('Time_To_Live') + t)
        ch = Y != X
        Y[ch] = np.maximum(Y[ch], 0.0)
        return Y

    def overhead(self, X, E):
        E = self.feasible_edits(X, E)
        byte_oh = E[:, 0] / np.maximum(self.col(X, 'AVG'), 1.0)
        time_oh = (E[:, 1] / 1000.0) / np.maximum(self.col(X, 'IAT'), 1e-3)
        return np.maximum(byte_oh, time_oh)

    def _rules(self, X0, X1):
        c0 = lambda n: self.col(X0, n)
        c1 = lambda n: self.col(X1, n)
        ix = lambda L: [self.idx(n) for n in L]
        R = {}
        R['structural_unchanged'] = ("F5_direction", np.all(np.isclose(X1[:, ix(STRUCTURAL)], X0[:, ix(STRUCTURAL)]), axis=1))
        R['ttl_range'] = ("F4_protocol", (c1('Time_To_Live') >= 0) & (c1('Time_To_Live') <= 255))
        R['frame_max'] = ("F4_protocol", c1('Max') <= np.maximum(FRAME_MAX, c0('Max')) + 1e-6)
        R['totsum_identity'] = ("F1_bytes", rel_close(c1('Tot sum'), c1('AVG') * c1('Number'), 1e-2, 1.0))
        R['totsize_identity'] = ("F1_bytes", rel_close(c1('Tot size'), c1('AVG'), 1e-3, 1e-3))
        R['min_avg_max'] = ("F1_bytes", (c1('Min') <= c1('AVG') + 1e-6) & (c1('AVG') <= c1('Max') + 1e-6))
        R['bytes_monotone'] = ("F1_bytes", c1('Tot sum') >= c0('Tot sum') - 1e-6)
        R['var_std'] = ("F1_bytes", rel_close(c1('Variance'), c1('Std') ** 2, 5e-2, 1.0))
        R['iat_monotone'] = ("F3_duration", c1('IAT') >= c0('IAT') - 1e-12)
        R['rate_monotone'] = ("F3_duration", c1('Rate') <= c0('Rate') * (1 + 1e-6) + 1e-9)
        R['packets_fixed'] = ("F2_packets", np.isclose(c1('Number'), c0('Number')))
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
        R = self._rules(X, X)
        rates = {n: float(np.mean(ok)) for n, (_, ok) in R.items()}
        self.disabled_rules = {n: r for n, r in rates.items() if r < min_pass}
        return rates
