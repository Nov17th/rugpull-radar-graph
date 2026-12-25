# Rugpull Radar Graph

**Early Rug-Pull Detection for New Memecoin Tokens via Wallet-Token Link Analysis**

Within the first seconds to five minutes after a new memecoin token is created on Pump.fun
(Solana), the radar scores whether the token will survive its first 24 hours or be rugged.

Rug pulls behave like web spam: coordinated wallets buy into new tokens the way link farms
boost spam pages. The main method propagates trust and distrust from tokens with known
outcomes to new tokens through their shared buyer wallets (seeded TrustRank / BadRank,
extensions of PageRank). It is compared with:

- a feature-only gradient-boosting baseline,
- plain PageRank and HITS on the same graph,
- graph neural networks (GraphSAGE, BWGNN).

## Data

[Slinky21/Pumpfun_v2_dataset](https://huggingface.co/datasets/Slinky21/Pumpfun_v2_dataset), CC-BY-4.0.
*Data provided by Slinky21, Pumpfun Solana Dataset (2026).*
Tables used: `create`, `trade`, `graduate`. Data is never committed to this repository.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

Low-memory machines: set `DUCKDB_MEMORY_LIMIT=4GB` and `DUCKDB_THREADS=4`.

## Running

Every step runs through `src/run_all.py` and resumes where it stopped.

```bash
python -m src.run_all                    # development split (10-27 Aug)
python -m src.run_all --preset final     # final test tables (21 Sep - 6 Oct), no model, no metric
python -m src.run_all --only features gbt_base
```

`python -m src.run_all` ends with the feature-only baselines (floor rule, GBT) and their evaluation
(`experiments/eval_<tag>.md`). Evaluation, prediction files and the procedure for the final test set are
described in `docs/EVALUATION.md`.

For TV5 metadata features, the validation comparison and the Kibana replay, see [docs/TV5.md](docs/TV5.md).

Mature-seed graph generation and validation-only comparisons are explicit commands while the
graph configuration is being selected; see `docs/GRAPH_PROPAGATION.md`. They reuse the shared GBT,
retain the activity-only controls, and do not evaluate the development or final test sets during tuning.

Outputs go to `data/processed/<preset>/` (or `data/processed/$PROC_OUT/`). The final test set is scored once, on 22 Dec; until then its
labels live in a separate `labels_final.parquet`: after every feature table of the final preset is built
(graph features included), run `python scripts/split_final_labels.py final`. See `docs/CONVENTIONS.md` and `docs/DATA_GAPS.md`.

## Layout

| Path | Content |
|---|---|
| `src/config.py` | Paths, checkpoints, label definition, splits |
| `src/data/` | Loading, cleaning, labels |
| `src/features/` | Features per checkpoint |
| `src/graph/` | Wallet-token graph and score propagation |
| `src/models/` | Baselines, main model, GNNs (`gbt.py`: shared GBT training loop; `rule.py`: floor rule; `gnn.py`: GraphSAGE and BWGNN, needs torch) |
| `src/eval.py`, `src/evaluate.py` | Metrics; evaluation of prediction files, block bootstrap |
| `src/preds.py`, `src/lock.py` | Prediction file format; lock on the final test set |
| `src/golden/` | Golden set: stratified sample, labels re-derived from the chain, blind review, scoring |
| `scripts/eda.py` | Figures that describe the data (volume, labels, exclusions, creators, early wallets, graph) |
| `demo/` | Offline page: pick a token, see its wallet graph and the scores of two models (`build.py`) |
| `tests/` | Unit tests |
| `docs/CONVENTIONS.md` | Shared definitions (labels, checkpoints, splits, metrics) |
| `docs/EVALUATION.md` | Prediction files, metrics, final test procedure |
| `docs/GOLDEN_SET.md` | Golden set: design, review guide, reporting |

## Contributing

Work on a branch, open a pull request, and merge after one other member has reviewed it.
Do not commit data, credentials or generated predictions.
