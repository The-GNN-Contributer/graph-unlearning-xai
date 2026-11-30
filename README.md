**Explaining the Effects of Graph Unlearning: A Retrain-Grounded XAI Framework**
Codebase.

---

## Quick-start (CPU, smoke test)

```bash
git clone <this-repo>
cd xgu_code
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install torch_geometric
pip install -r requirements.txt

# Smoke test: Cora / GCN / node unlearning / retrain only
python scripts/run_experiment.py \
  --datasets cora \
  --backbones gcn \
  --granularities node \
  --methods retrain \
  --explainers saliency \
  --seeds 1001 \
  --output-dir outputs/smoke
```

Expected output:
```
dataset backbone granularity   method explainer  seed  ece  dc_pass  rs_pass  rc_pass
   cora      gcn        node  retrain  saliency  1001  0.0        1        1        1
```

---

## Experiment grid

### Step 1 — Main results table

```bash
python scripts/run_experiment.py \
  --datasets cora,citeseer,pubmed,cs,physics \
  --backbones gcn,gat,graphsage \
  --granularities node,edge \
  --methods retrain,gnndelete,grapheraser,idea,agu \
  --explainers saliency,ig \
  --seeds 1001,1002,1003 \
  --epochs 100 \
  --calibration-retrains 3 \
  --calibration-quantile 0.95 \
  --checkpoint-dir ./checkpoints \
  --output-dir outputs/main
```

**Runtime estimate:** ~8–12 h on a single GPU (V100/A100). Checkpoints are saved after
every baseline training, so you can resume safely after interruption.

**Expected outputs:**
- `outputs/main/results.csv`  — one row per (dataset, backbone, granularity, method, explainer, seed)
- `outputs/main/summary.csv` — aggregated mean±std per group
- `outputs/main/config.json` — full config for reproducibility

---

### Step 2 — All ablations

```bash
python scripts/run_ablations.py \
  --output-root outputs/ablations \
  --ablations all
```

Individual ablation tags: `A1` (scope mode), `A2` (forget ratio), `A3` (explainer
consistency), `A4` (backbone scope rule), `A5` (calibration quantile), `A6`
(calibration retrains), `A7` (node vs edge granularity).

To run a single ablation:
```bash
python scripts/run_ablations.py --ablations A3 --output-root outputs/ablations
```

---

### Step 3 — Generate figures

```bash
python scripts/plot_results.py \
  --results-csv  outputs/main/results.csv \
  --ablation-root outputs/ablations \
  --output-dir outputs/figures
```

---

## Backbone scope rules (Ding et al. IJCAI 2025)

| Backbone   | Aggregation | Affected hops (L=2 layers) |
|-----------|-------------|---------------------------|
| GCN        | degree-free | 2 hops                    |
| GraphSAGE  | degree-free | 2 hops                    |
| GAT        | degree-based| 3 hops                    |

This is controlled by `--scope-mode proposal` (default).

---

## Checkpointing

Baseline models are cached under `--checkpoint-dir` to avoid redundant training.
Cache keys include a hash of training hyperparameters so the cache auto-invalidates
when you change `--lr`, `--hidden-dim`, etc.

To force a full re-run:
```bash
python scripts/run_experiment.py ... --overwrite-checkpoints
```

To disable checkpointing entirely:
```bash
python scripts/run_experiment.py ... --no-checkpoints
```

---

## Official backends (IDEA and AGU)

For final paper numbers, use the official implementations:

```bash
# Clone official repos
./scripts/bootstrap_official_backends.sh ./external_repos

# Create conda envs
conda create -n xgu-idea python=3.10 -y
conda activate xgu-idea
cd external_repos/IDEA/IDEA && pip install -r requirements.txt

conda create -n xgu-agu python=3.10 -y
conda activate xgu-agu
cd external_repos/AGU/AGU && pip install -r requirements.txt

# Run with official backends
python scripts/run_experiment.py \
  --official \
  --official-use-for idea,agu \
  --env-idea xgu-idea \
  --env-agu xgu-agu \
  --methods retrain,gnndelete,grapheraser,idea,agu \
  --datasets cora,citeseer \
  --output-dir outputs/official
```

---

## Output columns reference

| Column | Description |
|--------|-------------|
| `ece` | Explanation Calibration Error — Property 3 (lower = better) |
| `dc_value` | Mean attribution on forget nodes — Property 1 |
| `rs_value` | Mean attribution drift outside N_L(F) — Property 2 |
| `dc_pass` / `rs_pass` / `rc_pass` | Boolean property satisfaction |
| `ra_delta` | Residual attribution drop |
| `hs` | Heatmap shift |
| `ged` | Graph edit distance of proxy graphs |
| `mi_auc_post` | Post-unlearning membership inference AUC |
| `scope_hops` | Neighbourhood radius used for ECE computation |
