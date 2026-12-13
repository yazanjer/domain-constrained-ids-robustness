"""Aggregate the per-seed revision records (model '-') from results.jsonl files: subset composition,
edit feasibility per budget and UNSW-NB15 TTL lookup coverage.
Usage: python scripts/extended_records.py OUT_DIR ROOT [ROOT ...]  (ROOT = outputs/ directory)."""
import glob, json, os, sys
import pandas as pd

out, roots = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
recs = []
for r in roots:
    for f in glob.glob(os.path.join(r, "*", "results.jsonl")):
        seeds_present = {int(os.path.basename(d).replace("seed", "")) for d in glob.glob(os.path.join(os.path.dirname(f), "seed*"))}
        for line in open(f):
            x = json.loads(line)
            if x.get("model") == "-" and str(x.get("attack", "")).startswith(("rev", "revision")) and x["seed"] in seeds_present:
                x["source"] = r
                recs.append(x)
df = pd.DataFrame(recs).drop_duplicates(subset=["dataset", "seed", "attack", "eps"], keep="last")
sub = df[df.attack == "revision-subsets"]
sub[["dataset", "seed", "commit", "n_small", "n_milp"] + [c for c in sub.columns if c.startswith("classes")]].to_json(
    os.path.join(out, "subset_composition.json"), orient="records", indent=1)
fe = df[df.attack == "rev-feasibility"]
rows = []
for _, x in fe.iterrows():
    row = dict(dataset=x.dataset, seed=x.seed, eps=x.eps, traffic_edit_feasible=x.traffic_edit_feasible)
    row.update({f"group_{k}": v for k, v in (x.per_group or {}).items()})
    rows.append(row)
fe = pd.DataFrame(rows)
fe.to_csv(os.path.join(out, "feasibility_per_seed.csv"), index=False)
fe.groupby(["dataset", "eps"]).agg(["mean", "std"]).drop(columns="seed").round(4).to_csv(os.path.join(out, "feasibility_summary.csv"))
ttl = df[df.attack == "rev-ttl-lookup"].dropna(axis=1, how="all")
ttl.to_csv(os.path.join(out, "ttl_lookup_per_seed.csv"), index=False)
print("records", len(df), df.groupby(["dataset", "attack"]).seed.nunique().to_dict())
print(fe.groupby(["dataset", "eps"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
print(ttl.drop(columns=["source"], errors="ignore").round(4).to_string())
