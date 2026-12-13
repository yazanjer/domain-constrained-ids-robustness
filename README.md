# Domain-constrained adversarial robustness of tabular intrusion detectors

Code, configurations and aggregated results for the article *Domain-Constrained Adversarial Robustness of Tabular Intrusion Detectors: Tree Ensembles versus Deep Models*.

The code trains five flow-based intrusion detectors (XGBoost, LightGBM, random forest, MLP, FT-Transformer) on CIC-IDS2017, UNSW-NB15 and CIC-IoT2023, and attacks them under threat models of increasing realism:

- feature-space attacks: FGSM, PGD, HopSkipJump, MILP (tree ensembles), MoEvA2;
- an edit space of attacker-side traffic edits (payload padding, appended packets, packet spacing, inter-packet delay, time-to-live), where every dependent flow feature is recomputed and every adversarial flow is checked by an independent consistency checker;
- edit-space search procedures that work for any detector: RESA, random edits and an exhaustive grid search.

It compares the two model families at equal false-positive rates and evaluates edit-space adversarial training (EAT), PGD adversarial training and GROOT.

## Layout

| Path | Content |
|---|---|
| `src/cidsrobust/data.py` | dataset download, cleaning, sampling, splits and caps |
| `src/cidsrobust/splits.py` | grouped, chronological and de-duplicated partitions, overlap audit |
| `src/cidsrobust/schemas/` | per-dataset feature schemas: edit operators, feature recomputation, consistency checker |
| `src/cidsrobust/attacks/` | feature-space attacks, MILP, RESA / random edits / grid search |
| `src/cidsrobust/models.py`, `defences.py` | detectors and defences |
| `src/cidsrobust/runner.py` | experiment driver (one dataset, several seeds, selected stages) |
| `configs/default.yaml` | all experiment settings (budgets, subset sizes, attack settings, seeds via the command line) |
| `configs/tuned/*.json` | hyperparameters selected on the validation partition and used in every run |
| `scripts/` | aggregation, statistics, tables, figures and additional analyses |
| `experiments/aggregated/` | aggregated results; `data_record/` holds the data record and additional analyses |
| `experiments/validation/` | packet-level validation of the CICFlowMeter edit model |
| `tests/` | unit tests for edit operators, MILP and checker |

## Installation

Python 3.12. A CUDA GPU is used for the neural detectors when available.

```bash
pip install -r requirements.txt -c constraints.txt
python scripts/patch_groot.py
export PYTHONPATH=$PWD/src DATA_DIR=$PWD/data
```

`constraints.txt` pins the package versions of the reported runs.

## Data

Datasets are downloaded on first use into `DATA_DIR`; they are not redistributed here.

| Dataset | Source | Release identifier |
|---|---|---|
| CIC-IDS2017 (improved release, Engelen et al.) | `https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip` | SHA-256 `97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883` |
| UNSW-NB15 (official partitions) | Hugging Face `Mireu-Lab/UNSW-NB15` (file names swapped: `train.csv` is the official testing set) | revision `3eb02c4a0a29866b7abcb5ef77c45cf4fcc8f6b0` |
| CIC-IoT2023 (per-capture CSV files) | Hugging Face `bencorn/CIC-IoT-2023` | revision `dac6afc7c1f6242202abf6059932e4c4d166e662` |

`experiments/aggregated/data_record/dataset_files.json` lists these identifiers with the sizes of the cached datasets; `partitions_per_seed.csv` lists the partition sizes, class counts and cross-partition overlap of every seed.

## Reproducing the experiments

Every run takes a dataset, seeds and stages. The seeds of the article are 0–4.

```bash
# main experiments (clean training, attacks, transfer, defences, ablations)
python -m cidsrobust.runner --dataset cic2017 --seeds 0 1 2 3 4 --out outputs --stages attack transfer defend ablate
# extended evaluation stage (stratified feature-space subsets, stronger HSJ, larger budgets)
python -m cidsrobust.runner --dataset unsw --seeds 0 1 2 3 4 --out outputs --stages revision
# principal comparison on independent partitions (group | chrono | dedup)
python -m cidsrobust.runner --dataset cic2017 --split group --seeds 0 1 2 3 4 --out outputs --stages principal
# defence controls at matched FPR (plain, EAT, data-volume-matched duplicate and random-edit augmentation)
python -m cidsrobust.runner --dataset ciciot --seeds 0 1 2 3 4 --out outputs --stages defctl
# CPU smoke test of any stage
python -m cidsrobust.runner --dataset unsw --seeds 0 --out smoke --stages attack --smoke
```

Each run writes `outputs/<dataset>/results.jsonl` (one record per detector, attack and budget), per-flow score arrays under `outputs/<dataset>/seed<k>/arrays/`, and a log.

Aggregation and analyses, from the run outputs:

```bash
python scripts/reanalysis.py OUT RUNS        # metrics recomputed from the per-flow arrays
python scripts/equal_fpr.py OUT SCORES FIRSTRUN REVISION   # equal-FPR family comparison
python scripts/operating_points.py OUT RUNS        # achieved FPR per detector, Delta on a common subset, populations
python scripts/feasibility.py OUT RUNS cic2017 unsw ciciot
python scripts/class_strata.py OUT RUNS          # class-stratified effects, capture-level intervals
python scripts/data_record.py OUT RUNS cic2017 unsw ciciot   # partitions, overlap, checker coverage
python scripts/validate_problem_space.py            # packet-level validation of the edit model
python scripts/decision_agreement.py OUT xgb rf mlp        # decision agreement, analytic vs extracted features
python scripts/independent_partitions_and_controls.py OUT RUNS         # independent partitions and matched-FPR defence controls
```

Each script states its inputs in its docstring.

## Trained models and per-flow outputs

Trained detectors, run logs and per-flow evaluation outputs are deposited at Zenodo, DOI [10.5281/zenodo.24605771](https://doi.org/10.5281/zenodo.24605771).

## Licence

MIT (see `LICENSE`).
