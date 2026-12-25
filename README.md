# Rugpull Radar Graph

**Early Rug-Pull Detection for New Memecoin Tokens via Wallet-Token Link Analysis**

Within the first seconds to five minutes after a new memecoin token is created on Pump.fun
(Solana), the radar scores how likely the token is to survive its first 24 hours.

Rug pulls behave like web spam: coordinated wallets buy into new tokens the way link farms
boost spam pages. The main method propagates trust and distrust from tokens with known
outcomes to new tokens through the wallets they share, both creators and early traders
(seeded TrustRank / BadRank, extensions of PageRank). It is compared with:

- a feature-only gradient-boosting baseline,
- plain PageRank and HITS on the same graph,
- XGB-Graph, gradient boosting on the features of a token and of its neighbors in a token-token graph,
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

For metadata features, their comparison on validation, scoring on an event stream and the Kibana dashboards, see
[docs/TV5.md](docs/TV5.md).

The main model (`gbt_walletprop`) is the shared GBT with the graph features of the configuration in
`src/graph/selected_dev.json`. This configuration was selected on validation only. The commands that generate the
features and compare configurations are in `docs/GRAPH_PROPAGATION.md`.

Outputs go to `data/processed/<preset>/` (or `data/processed/$PROC_OUT/`). The labels of the
final test set live in a separate `labels_final.parquet`: after every feature table of the final preset is built
(graph features included), run `python scripts/split_final_labels.py final`. `docs/CONVENTIONS.md` says when and how
often the final test set was scored; see also `docs/DATA_GAPS.md`.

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
| `src/error_analysis.py` | Errors of a model by outcome type, and its gain by number of early traders |
| `scripts/wallet_history.py`, `scripts/compare_m_prev.py` | Choice of `M_PREV`, the number of earlier tokens per wallet in the token graph |
| `scripts/check_final_graph.py` | Recomputes the neighbors of random final tokens with separate code |
| `scripts/explain_*.py` | Diagnosis of the results of XGB-Graph and of the main model; no reported score changes |
| `scripts/shared_wallets.py` | How often the wallets of a new token have a known past, and how this past relates to survival |
| `scripts/label_rules.py` | Gain of the main model when the survival rule is looser or stricter |
| `src/data/metadata_http.py`, `src/data/crawl_metadata.py`, `scripts/crawl_official_metadata.py` | Token metadata: addresses, download, content features |
| `scripts/run_tv5_official.py`, `scripts/analyze_tv5_report.py`, `scripts/compare_tv5_missing_metadata.py` | Content features added to the main model, compared on validation |
| `src/stream.py`, `scripts/build_stream_inputs.py`, `scripts/replay_stream.py` | Main model on an event stream (Kafka, Spark, Elasticsearch), compared with the batch scores |
| `scripts/replay_demo.py`, `scripts/live_dashboard.py` | Kibana dashboard of new tokens while a past day is replayed |
| `scripts/build_tv5_report_cases.py`, `scripts/tv5_kibana_panel.py` | Kibana dashboard of four example tokens |
| `scripts/eda.py` | Figures that describe the data (volume, labels, exclusions, creators, early wallets, graph) |
| `demo/` | Offline page: pick a token, see its wallet graph and the scores of two models (`build.py`); Docker files for Kafka, Elasticsearch and Kibana |
| `tests/` | Unit tests |
| `docs/CONVENTIONS.md` | Shared definitions (labels, checkpoints, splits, metrics) |
| `docs/EVALUATION.md` | Prediction files, metrics, final test procedure |
| `docs/GOLDEN_SET.md` | Golden set: design, review guide, results |
| `docs/GRAPH_PROPAGATION.md` | Wallet scores: definitions, generation, comparisons |
| `docs/DATA_GAPS.md` | Gaps and anomalies in the data, and how they are handled |
| `docs/TV5.md` | Metadata features, stream scoring, dashboards (in Vietnamese) |

## Contributing

Work on a branch, open a pull request, and merge after one other member has reviewed it.
Do not commit data, credentials or generated predictions.
