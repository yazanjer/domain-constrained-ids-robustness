"""data record and checker coverage of the main (random / official) partitions (CPU only).

per dataset and seed, partition sizes and class counts after splitting and capping,
cross-partition overlap (exact feature-vector duplicates of test and validation rows in the training partition),
duplicates within the test partition, and the SHA-256 of the cached dataset file.
checker coverage. The checker is calibrated on the training partition exactly as in the runner; the record
lists the enabled rules per constraint family, the clean pass rate of every rule on the training partition, and,
on the 1,000 stored evaluation flows, the fraction of flows on which each rule holds for the original record
(a rule is only enforced where it holds on the original flow, so this is the applicable count).

Usage: python scripts/data_record.py OUT_DIR MERGED_ROOT DATASET [DATASET ...]
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cidsrobust import data as D  # noqa: E402
from cidsrobust import splits as SP  # noqa: E402
from cidsrobust.schemas.base import FAMILIES  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(out, root, dss):
    os.makedirs(out, exist_ok=True)
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")))
    part, cov, rec = [], [], {}
    for name in dss:
        schema = D.get_schema(name)
        ds = D.load(name, schema)
        f = os.path.join(D.DATA_DIR, f"{name}.parquet")
        rec[name] = dict(file=os.path.basename(f), sha256=sha256(f) if os.path.exists(f) else None, n_rows=int(len(ds.y)))
        for s in range(5):
            tr, va, te = D.split(ds, s, cfg["train_cap"], cfg["test_cap"])
            key = pd.util.hash_pandas_object(pd.DataFrame(ds.X), index=False).to_numpy()
            r = dict(dataset=name, seed=s, n_train=len(tr), n_val=len(va), n_test=len(te),
                     overlap_test_in_train=float(np.isin(key[te], key[tr]).mean()),
                     overlap_val_in_train=float(np.isin(key[va], key[tr]).mean()),
                     dup_within_test=float(pd.Series(key[te]).duplicated().mean()))
            for p, ii in (("train", tr), ("val", va), ("test", te)):
                r[f"classes_{p}"] = json.dumps(SP.class_counts(ds.cls, ii))
            part.append(r)
            rates = schema.calibrate(ds.X[tr])
            R0 = schema._rules(ds.X[tr][:1], ds.X[tr][:1])
            fam_of = {n: fam for n, (fam, _) in R0.items()}
            evf = os.path.join(root, name, f"seed{s}", "arrays", "revision_subsets.npz")
            ev = np.load(evf)["ev"] if os.path.exists(evf) else None
            Rev = schema._rules(ds.X[ev], ds.X[ev]) if ev is not None else {}
            for n, fam in fam_of.items():
                cov.append(dict(dataset=name, seed=s, rule=n, family=fam, enabled=n not in schema.disabled_rules,
                                pass_train=rates[n], applicable_eval=float(np.mean(Rev[n][1])) if n in Rev else np.nan,
                                n_eval=int(len(ev)) if ev is not None else 0))
            print(name, s, r["n_train"], r["n_val"], r["n_test"], round(r["overlap_test_in_train"], 4), flush=True)
    pd.DataFrame(part).to_csv(os.path.join(out, "partitions_per_seed.csv"), index=False)
    c = pd.DataFrame(cov)
    c.to_csv(os.path.join(out, "checker_rules_per_seed.csv"), index=False)
    fam = (c.groupby(["dataset", "family"]).agg(rules=("rule", "nunique"), enabled=("enabled", "mean"),
                                                min_pass_train=("pass_train", "min"),
                                                min_applicable_eval=("applicable_eval", "min"),
                                                mean_applicable_eval=("applicable_eval", "mean")).reset_index())
    fam = fam.set_index(["dataset", "family"]).reindex(
        pd.MultiIndex.from_product([dss, FAMILIES], names=["dataset", "family"])).reset_index()
    fam.to_csv(os.path.join(out, "checker_coverage_summary.csv"), index=False)
    with open(os.path.join(out, "dataset_files.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(fam.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
