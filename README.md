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
python -m src.run_all                    # pilot preset
python -m src.run_all --preset full      # standard split
python -m src.run_all --only features gbt_base
```

### Pilot Graph Propagation

The TV3 Drive export has nested `data`, `data 2`, and `data 3` directories.
Use the labeled pilot's `tokens.parquet` under `data 3/processed/pilot_l2_s01/`,
not the final-test `ext/` tables. The export includes k=1 features and a
token-token graph, but neither replaces the wallet-token trades needed to
rebuild propagation or change its depth/hub threshold.

After placing the pilot under `data/processed/pilot_l2_s01/`, fetch only the
early trade columns needed for propagation, then score all three depths:

```bash
export DUCKDB_MEMORY_LIMIT=3GB DUCKDB_THREADS=4
python -m src.data.graph_trades \
  --tokens data/processed/pilot_l2_s01/tokens.parquet \
  --out-dir data/processed/pilot_propagation/graph_trades \
  --start 2026-08-08 --end 2026-08-28
python -m src.graph.propagate --k 1 2 3 \
  --start 2026-08-15 --end 2026-08-28 --window-days 7 --hub-max 2000 \
  --tokens data/processed/pilot_l2_s01/tokens.parquet \
  --trades-dir data/processed/pilot_propagation/graph_trades \
  --out-dir data/processed/pilot_propagation --t0 second --roles
```

Dates select token creation times in UTC, with an exclusive end. Downloads
are pinned to one Hugging Face revision and resume by file. These graph-only
trades cover offsets 0-300 seconds; do not use them to rebuild 24-hour labels.
The final day retains a 300-second trade tail so its last tokens have complete
checkpoints. The supplied pilot starts on August 10, so the earliest snapshots
have less than seven days of available history; a warning records this.

The propagation module is adapted from the supplied TV3 snapshot: excluded
tokens never seed either channel, and TV3 seeds use the time-certain `drain_ts`
rather than retrospective `rug_ts`. The default checkpoint-0 mode includes
trades in the creation second, matching the shared convention. All depths
share the same hourly historical graphs. Existing output files are preserved;
use another `--out-dir` or `--suffix` for another run. A JSON sidecar records
parameters, coverage, timing, and hub removals.

The completed pilot checks and limitations are in
[docs/PILOT_PROPAGATION.md](docs/PILOT_PROPAGATION.md). The December 15 teammate
handoff and ready-to-paste report contribution are in
[docs/handoffs/2026-12-15_tv4_web_mining.md](docs/handoffs/2026-12-15_tv4_web_mining.md).

## Layout

| Path | Content |
|---|---|
| `src/config.py` | Paths, checkpoints, label definition, splits |
| `src/data/` | Loading, cleaning, labels |
| `src/features/` | Features per checkpoint |
| `src/graph/` | Wallet-token graph and score propagation |
| `src/models/` | Baselines, main model, GNNs |
| `tests/` | Unit tests |
| `docs/CONVENTIONS.md` | Shared definitions (labels, checkpoints, splits, metrics) |

## Contributing

Work on a branch, open a pull request, and merge after one other member has reviewed it.
Do not commit data, credentials or generated predictions.
