"""per-flow traffic-edit feasibility and class labels of the stored evaluation flows (CPU only).

For every dataset and seed the evaluation indices `ev` (revision_subsets.npz) are mapped back to the cached dataset;
the class composition is checked against the run log. Feasibility uses the same rule as the revision stage (an edit
group changes at least one feature within the budget; TTL edits excluded). Output per seed:
  <out>/<ds>_seed<k>_evalinfo.npz  (cls, feas[eps, flow])
and a summary of feasibility over all flows and among the flows each detector detects before the attack.

Usage: python scripts/feasibility.py OUT_DIR MERGED_ROOT DATASET [DATASET ...]
"""
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cidsrobust import data as D  # noqa: E402
from cidsrobust.attacks.resa import project_budget, _anchor  # noqa: E402

MOD = ["xgb", "lgbm", "rf", "mlp", "ft"]


def main(out, root, dss):
    os.makedirs(out, exist_ok=True)
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")))
    rows = []
    for ds_name in dss:
        schema = D.get_schema(ds_name)
        ds = D.load(ds_name, schema)
        es = schema.edit_space
        anc = _anchor(schema)
        groups = [g for g in cfg["edit_groups"][ds_name] if not any(n.startswith("ttl") for n in g)]
        eps_l = list(cfg["eps_sweep"])
        for s in range(5):
            ev = np.load(os.path.join(root, ds_name, f"seed{s}", "arrays", "revision_subsets.npz"))["ev"]
            Xe, cls = ds.X[ev], ds.cls[ev]
            feas = np.zeros((len(eps_l), len(Xe)), bool)
            for a, e in enumerate(eps_l):
                for g in groups:
                    E = np.tile(anc, (len(Xe), 1))
                    for n in g:
                        E[:, es.names.index(n)] = es.high[es.names.index(n)]
                    Ep = project_budget(schema, Xe, E, e)
                    feas[a] |= np.any(np.abs(schema.apply_edits(Xe, Ep) - Xe) > 1e-9, axis=1)
            np.savez_compressed(os.path.join(out, f"{ds_name}_seed{s}_evalinfo.npz"), cls=np.asarray(cls).astype(str),
                                feas=feas, eps=np.array(eps_l), ev=ev)
            for m in MOD:
                f = os.path.join(root, ds_name, f"seed{s}", "arrays", f"{m}_revision_p0.npz")
                p0 = np.load(f)["p0"] if os.path.exists(f) else None
                for a, e in enumerate(eps_l):
                    r = dict(dataset=ds_name, seed=s, model=m, eps=e, feasible_all=float(feas[a].mean()), n_eval=len(Xe))
                    if p0 is not None:
                        det = p0 >= 0.5
                        r.update(n_detected=int(det.sum()), feasible_detected=float(feas[a][det].mean()))
                    rows.append(r)
            print(ds_name, s, dict(zip(*np.unique(cls, return_counts=True))))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "feasibility_per_seed.csv"), index=False)
    g = d.groupby(["dataset", "model", "eps"]).agg(feasible_all=("feasible_all", "mean"),
                                                   feasible_detected=("feasible_detected", "mean"),
                                                   n_detected=("n_detected", "mean")).reset_index()
    g.to_csv(os.path.join(out, "feasibility_summary.csv"), index=False)
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
