# TV4 Pilot Propagation Validation

Run date: 15 December 2026. This is feature-generation and implementation
validation, not a model-performance experiment or configuration selection.

## Scope

The implementation ports the core wallet-token propagation method from the TV3
pilot snapshot into this repository. Tokens connect to their creator and to
wallets trading during their first 300 seconds. Historical edges are binary and
deduplicated, including overlaps between source files.

Each hourly snapshot uses edges in `[h - 7 days, h)` and eligible seed outcomes
strictly before `h`. Both good and bad seeds exclude tokens marked `exclude`.
TV3 bad seeds use the time-certain `drain_ts` when available, not the earlier,
retrospective `rug_ts`. Checkpoint 0 includes trades in the creation second.

The default hub limit removes wallets with historical degree greater than
2,000. The run uses restart weight 0.5 and depths k=1, 2, 3. At k=1 a wallet's
score is its average connected-token seed value; deeper runs add restarted
round trips through the bipartite graph.

## Inputs And Outputs

| Item | Value |
|---|---|
| Token history | 10-27 August 2026, UTC |
| Scored creation times | `[2026-08-15, 2026-08-28)` |
| Input tokens | 710,921 |
| Scored tokens per output | 514,079 |
| Encoded wallet-token edges | 13,555,848 |
| Encoded wallets | 781,561 |
| Checkpoints | 0, 30, 60, 300 seconds |
| Historical snapshots | 312, one per hour |
| Hub wallets removed per snapshot | 117-177 |
| Output files | 12 Parquet files: 3 depths x 4 checkpoints |
| Full propagation runtime | 6.67 minutes on this machine, excluding download |
| Graph-only source download | 41 files, 407.2 MB compressed |

The source revision is
`Slinky21/Pumpfun_v2_dataset@5e7101aa39db6d16b6f05335d1ec9e0be8d03bc4`.
Only `mint`, wallet, timestamp and creation offset are downloaded, restricted to
the first 300 seconds. These files cannot replace full 24-hour trades for labels.
See the [README](../README.md#pilot-graph-propagation) for reproducible commands.

The 514,079 count measures graph-feature coverage across the pilot, including
tokens later excluded from model evaluation. It is not a test-set size.

## Checks

- All 12 outputs contain 514,079 unique expected mints, with no missing or
  unexpected target mints.
- Core scores are non-null; probability bounds and finite-value checks pass at
  numerical tolerance `1e-12`.
- Eight tests pass, including seed timing, excluded seeds, historical hub
  degree, checkpoint visibility, duplicate edges and preservation of outputs.
- The validation and whitespace checks pass.
- k=2 and k=3 produce distinct scores; this does not establish better accuracy.

Comparison with the supplied k=1 feature tables:

| Checkpoint | Tokens with changed values | Changes outside end-of-range tail |
|---|---:|---:|
| 0 seconds | 0 | 0 |
| 30 seconds | 4 | 0 |
| 60 seconds | 8 | 0 |
| 300 seconds | 21 | 0 |

The supplied loader stopped reading trades at the exclusive token-creation end.
This version retains an additional 300-second trade tail, so the final tokens
receive complete checkpoints. These extra trades never enter earlier historical
snapshots.

## Limitations And Next Phase

- History starts on August 10; the first snapshots cannot have seven full days.
- Only hub=2,000 and window=7 days have been run. They are defaults, not tuned
  winners. G2 will compare hub limits 500/1,000/2,000/5,000, history windows and k.
- The creator-edge ablation, shuffled-seed control and tuning helper remain G2/G3
  work. Direct temporal tests do not replace the shuffled-seed experiment.
- GBT training, validation PR-AUC/MCC, model selection and ablation-performance
  comparisons have not been run here.
- Final-test labels were not opened or used, and no final-test model evaluation
  was performed.
- TV2 owns the common learner/evaluator; TV3 owns labels, splits and base features.
  Future model runs must use the agreed versions, not silently restore old plan
  dates or label rules.

Generated data, full JSON diagnostics and logs remain under
`data/processed/pilot_propagation/` and are not committed.

Data provided by Slinky21, Pumpfun Solana Dataset (2026), CC-BY-4.0.
