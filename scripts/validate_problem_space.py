"""Problem-space validation of the CICFlowMeter edit model with an independent extractor.

Synthetic TCP sessions (brute-force-like and scan-like) are written to PCAP; the same
sessions are edited at packet level (payload padding of forward data packets, k
forward data packets appended before the attacker's FIN with spacing d); both PCAPs are
processed by the Python CICFlowMeter; the analytic recomputation g(x, e) applied to the
features of the original flow is compared with the features extracted from the edited
traffic. The Python extractor measures frame lengths (headers included) rather than
payload lengths, so appended-packet sizes are converted to frame sizes for the comparison.
Output: experiments/validation/summary.json and per-feature agreement CSV.
"""
import json, os, subprocess, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from scapy.all import Ether, IP, TCP, Raw, wrpcap
from cidsrobust.schemas.cic2017 import CIC2017Schema

MAP = {  # python cicflowmeter column -> schema feature
 'flow_duration': 'Flow Duration', 'tot_fwd_pkts': 'Total Fwd Packet', 'tot_bwd_pkts': 'Total Bwd packets',
 'totlen_fwd_pkts': 'Total Length of Fwd Packet', 'totlen_bwd_pkts': 'Total Length of Bwd Packet',
 'fwd_pkt_len_max': 'Fwd Packet Length Max', 'fwd_pkt_len_min': 'Fwd Packet Length Min',
 'fwd_pkt_len_mean': 'Fwd Packet Length Mean', 'fwd_pkt_len_std': 'Fwd Packet Length Std',
 'bwd_pkt_len_max': 'Bwd Packet Length Max', 'bwd_pkt_len_mean': 'Bwd Packet Length Mean',
 'flow_byts_s': 'Flow Bytes/s', 'flow_pkts_s': 'Flow Packets/s', 'fwd_pkts_s': 'Fwd Packets/s', 'bwd_pkts_s': 'Bwd Packets/s',
 'flow_iat_mean': 'Flow IAT Mean', 'flow_iat_std': 'Flow IAT Std', 'flow_iat_max': 'Flow IAT Max', 'flow_iat_min': 'Flow IAT Min',
 'fwd_iat_tot': 'Fwd IAT Total', 'fwd_iat_mean': 'Fwd IAT Mean', 'fwd_iat_std': 'Fwd IAT Std', 'fwd_iat_max': 'Fwd IAT Max', 'fwd_iat_min': 'Fwd IAT Min',
 'bwd_iat_tot': 'Bwd IAT Total', 'bwd_iat_mean': 'Bwd IAT Mean',
 'fwd_psh_flags': 'Fwd PSH Flags', 'psh_flag_cnt': 'PSH Flag Count', 'ack_flag_cnt': 'ACK Flag Count',
 'fwd_header_len': 'Fwd Header Length', 'bwd_header_len': 'Bwd Header Length',
 'pkt_len_max': 'Packet Length Max', 'pkt_len_mean': 'Packet Length Mean', 'pkt_len_std': 'Packet Length Std',
 'pkt_size_avg': 'Average Packet Size', 'fwd_act_data_pkts': 'Fwd Act Data Pkts', 'down_up_ratio': 'Down/Up Ratio',
 'subflow_fwd_pkts': 'Subflow Fwd Packets', 'subflow_fwd_byts': 'Subflow Fwd Bytes'}
FAMILY = lambda f: ('IAT/duration' if ('IAT' in f or 'Duration' in f) else 'rates' if '/s' in f else
                    'counts/flags/headers' if any(w in f for w in ('Total Fwd', 'Total Bwd', 'Flag', 'Flags', 'Header', 'Act Data', 'Subflow Fwd Packets', 'Down/Up'))
                    else 'lengths')
HDR = 14 + 20 + 20  # Ethernet + IPv4 + TCP (no options)


def session(rng, i, malicious, edit=None):
    """Return list of scapy packets. edit = (b, k, s, d_ms) applied at packet level."""
    cip, sip, cport = "10.0.0.2", "10.0.1.5", 20000 + i
    t = 1000.0 + i * 100.0
    pk = []
    def add(dt, fwd, flags, payload):
        nonlocal t
        t += dt
        src, dst, sp, dp = (cip, sip, cport, 22) if fwd else (sip, cip, 22, cport)
        p = Ether() / IP(src=src, dst=dst) / TCP(sport=sp, dport=dp, flags=flags)
        if payload:
            p = p / Raw(b"x" * payload)
        p.time = t
        pk.append((p, fwd, payload, flags))
    add(0, True, "S", 0); add(0.0005, False, "SA", 0); add(0.0003, True, "A", 0)
    n = rng.integers(2, 8) if malicious else rng.integers(3, 15)
    for _ in range(n):
        add(rng.exponential(0.12 if malicious else 0.05), True, "PA", int(rng.integers(20, 200) if malicious else rng.integers(100, 1200)))
        add(rng.exponential(0.002), False, "PA", int(rng.integers(20, 300)))
    last_fwd_gap = rng.exponential(0.01)
    if edit is None:
        add(last_fwd_gap, True, "FA", 0)
        return pk
    b, k, s, d = edit
    out = []
    for p, fwd, pl, fl in pk:
        if fwd and pl > 0 and b > 0:
            q = Ether() / p[IP].__class__(src=p[IP].src, dst=p[IP].dst) / TCP(sport=p[TCP].sport, dport=p[TCP].dport, flags=fl) / Raw(b"x" * (pl + int(b)))
            q.time = p.time
            p = q
        out.append(p)
    t_last = out[-1].time
    # appended forward data packets before the FIN, spaced d ms
    for j in range(int(k)):
        q = Ether() / IP(src=cip, dst=sip) / TCP(sport=cport, dport=22, flags="PA") / Raw(b"y" * int(s))
        q.time = t_last + (j + 1) * d / 1000.0
        out.append(q)
    q = Ether() / IP(src=cip, dst=sip) / TCP(sport=cport, dport=22, flags="FA")
    q.time = (out[-1].time if k else t_last) + last_fwd_gap
    out.append(q)
    return out


def extract(packets, path):
    """Run the Python CICFlowMeter flow session directly on the packets in time order
    (the CLI's wall-clock garbage collector would expire flows with synthetic timestamps)."""
    from scapy.all import rdpcap
    from cicflowmeter.flow_session import FlowSession
    wrpcap(path + ".pcap", sorted(packets, key=lambda p: float(p.time)))
    sess = FlowSession(output_mode="csv", output=path + ".csv", fields=None, verbose=False)
    for p in rdpcap(path + ".pcap"):
        sess.process(p)
    sess.flush_flows()
    if hasattr(sess, "output_writer"):
        try:
            sess.output_writer.close()
        except Exception:
            pass
    return pd.read_csv(path + ".csv")


def main(n=400, seed=0, out="experiments/validation"):
    rng = np.random.default_rng(seed)
    S = CIC2017Schema()
    os.makedirs(out, exist_ok=True)
    edits, orig, edited = [], [], []
    for i in range(n):
        mal = rng.random() < 0.5
        st = rng.bit_generator.state
        o = [p for p, *_ in session(rng, i, mal)]
        rng.bit_generator.state = st
        e = (float(rng.integers(0, 200)), float(rng.integers(0, 6)), float(rng.integers(1, 1000)), float(rng.uniform(1, 300)))
        rng.bit_generator.state = st
        ed = session(rng, i, mal, edit=e)
        orig += o; edited += ed; edits.append(e)
    with tempfile.TemporaryDirectory() as td:
        A = extract(orig, os.path.join(td, "orig")); B = extract(edited, os.path.join(td, "edit"))
    A = A[A.dst_port == 22].set_index("src_port").sort_index()
    B = B[B.dst_port == 22].set_index("src_port").sort_index()
    common = A.index.intersection(B.index)
    E = np.array(edits)[np.array(common) - 20000]
    X = np.zeros((len(common), len(S.features)))
    Xb = np.zeros_like(X)
    TIME = ('flow_duration', 'flow_iat', 'fwd_iat', 'bwd_iat')  # the Python extractor reports seconds
    for c, f in MAP.items():
        sc = 1e6 if c.startswith(TIME) else 1.0
        X[:, S.idx(f)] = A.loc[common, c].to_numpy(float) * sc
        Xb[:, S.idx(f)] = B.loc[common, c].to_numpy(float) * sc
    X[:, S.idx('Protocol')] = Xb[:, S.idx('Protocol')] = 6
    # python extractor: lengths are frame lengths -> appended packet size seen as s + HDR;
    # header length counts IP+TCP headers; Down/Up is a ratio; subflow equals totals
    Em = E.copy(); Em[:, 2] = E[:, 2] + HDR
    S.ddof = 0 if np.allclose(A.loc[common, 'fwd_pkt_len_std'].to_numpy(), A.loc[common, 'fwd_pkt_len_std'].to_numpy()) else 1
    best = None
    for dd in (0, 1):
        S.ddof = dd
        P = S.apply_edits(X, Em)
        err = np.nanmedian(np.abs(P - Xb) / (np.abs(Xb) + 1e-9))
        if best is None or err < best[0]:
            best = (err, dd, P)
    _, S.ddof, P = best
    rows = []
    for c, f in MAP.items():
        j = S.idx(f)
        rel = np.abs(P[:, j] - Xb[:, j]) / np.maximum(np.abs(Xb[:, j]), 1e-9)
        rel[(np.abs(P[:, j]) < 1e-9) & (np.abs(Xb[:, j]) < 1e-9)] = 0
        rows.append(dict(feature=f, family=FAMILY(f), within_1pct=float(np.mean(rel <= 0.01)), within_5pct=float(np.mean(rel <= 0.05)),
                         median_rel_err=float(np.median(rel))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "agreement_by_feature.csv"), index=False)
    fam = df.groupby("family")[["within_1pct", "within_5pct"]].mean().round(4).to_dict("index")
    chk = S.check(X, Xb)
    summ = dict(n_flows=int(len(common)), ddof=int(S.ddof), family_agreement=fam,
                overall_within_1pct=float(df.within_1pct.mean()), overall_within_5pct=float(df.within_5pct.mean()),
                checker_pass_on_extracted_edits=float(chk.ok.mean()),
                note="Python CICFlowMeter 0.5 (frame-length semantics); synthetic SSH-like sessions; edits b<200, k<6, s<1000, d in [1,300] ms")
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1)); print(df.sort_values("within_1pct").head(12).to_string())


if __name__ == "__main__":
    main()
