# Evaluation

Every model is evaluated by `src/evaluate.py`, from per-token prediction files. Shared definitions
(label, open tokens, splits, metrics) are in `docs/CONVENTIONS.md`.

## Prediction files

`experiments/preds/<model>_<tag>_<t>s.parquet`, one row per scored token, written with `src.preds.write`:

| Column | Content |
|---|---|
| `mint`, `created_ts` | token key and creation time (UTC seconds) |
| `label` | survival label; absent or null for the final test set |
| `is_new_creator` | from `features_<t>s.parquet` |
| `open_t` | from `features_<t>s.parquet` (models train and score open tokens only) |
| `split` | `val`, `test` (development test set) or `final` |
| `score_s0`, `score_s1`, ... | survival score of each seed (higher = more likely to survive) |

Validation rows are required: the MCC threshold is chosen on them. The evaluation averages the `score_s*`
columns and keeps only tokens that are open and not excluded according to `features_<t>s.parquet`, so every
model is scored on the same tokens even if its file holds more rows.

Models built on the shared loop (`src.models.gbt.fit_report`) write this file and save their fitted models in
`experiments/models/<model>_<tag>/` (not committed).

## Metrics

Per model, checkpoint and subset (all tokens, new creators, non-mayhem, mayhem), and per week:

- PR-AUC (primary) and ROC-AUC;
- MCC at the threshold chosen on validation;
- precision among the 100 highest survival scores of each day (mean over days), precision in the top 1% and
  5% of scores, recall at precision 0.5. Tied scores count fractionally, so rules with few distinct scores
  are not favoured by row order.

Per pair `model:reference`: differences of PR-AUC and ROC-AUC with 95% intervals from a paired bootstrap over
1-hour blocks (B = 1000), two-sided p-values (twice the smaller bootstrap tail, consistent with the 95% interval) with Holm correction over the four checkpoints (separately for all
tokens and for new creators), the same differences for old creators (`is_new_creator = 0`) and for
non-mayhem and mayhem tokens, robustness subsets (tokens with trades, no suspected self-graduation,
and on the final test set tokens created from 25 Sep, because the creator history of tokens from 21-24 Sep covers part of
the 18-20 Sep data gap), and the PR-AUC difference per week and per day.

## Training details shared by the GBT models

- `HistGradientBoostingClassifier`, grid `learning_rate` {0.05, 0.1} x `max_leaf_nodes` {15, 31} x
  `l2_regularization` {0, 1}, chosen on validation PR-AUC with seed 0; seeds 0, 1, 2.
- Early stopping (patience 30, at most 400 iterations) on the last day of the train range (20 Aug): the trees
  are fitted on 15-19 Aug and the number of iterations is chosen on later tokens, as in real use; the model is
  then refitted on 15-20 Aug with that number of iterations (`--es last_day_refit`, default). On the first build of
  the development data this matches the former random 10% split (PR-AUC differences within ±0.002, every 95%
  interval contains 0), while keeping the early-stopping day out of the fitted rows (`--es last_day`) loses
  0.003-0.007 PR-AUC at 0-60 s.
- What the seed changes. With a fixed early-stopping day, the only random step left in the learner is the sample
  of 200,000 rows used to place the bin edges (sklearn's binning subsample), taken only when a fit has more rows.
  On that build the early-stopping fits have 82-182 k rows, so the number of iterations is the same for
  every seed; the refit has 221 k rows at 0 s and 100-182 k rows at 30-300 s, so the three seeds give identical
  models at 30-300 s and models that differ only by their bin edges at 0 s. Larger tables can cross 200 k rows
  at other checkpoints. The scores of the seeds are still averaged, but the spread over seeds is not an
  uncertainty estimate and is not reported: uncertainty comes from the block bootstrap of the evaluation.
  Adding randomness on purpose (`max_features` 0.8 or 0.5, checked on validation only) changed validation
  PR-AUC by -0.001 to +0.004 depending on the checkpoint, below the noise of the validation set, so the grid
  is unchanged.
- `drained_now` is not used; `real_sol_frac = real_sol_now / real_sol_max` replaces it.

## Training details of the GNNs (`src/models/gnn.py`)

- GraphSAGE and BWGNN use the token-token graph and the features of XGB-Graph, standardized with the train
  statistics; `--label-feats` adds the same known neighbor labels as `xgb_graph_lbl`.
- Two layers (GraphSAGE) or order 2 (BWGNN), 64 hidden units, Adam, class-weighted cross-entropy, full graph per
  step. Grid `lr` {0.003, 0.01} x `dropout` {0.2, 0.5}, chosen on validation PR-AUC with the first seed.
- Epochs (at most 400, patience 60) are chosen by PR-AUC on the last day of the train range, then the model is
  refitted on 15-20 Aug with that number, as for the GBT models.
- The run is not part of `src/run_all.py`, because torch is optional.

```bash
PROC_OUT=dev python -m src.models.gnn --model sage --tag dev        # also --model bwgnn, --label-feats
PROC_OUT=dev python -m src.evaluate --tag dev --suffix _gnn --pairs gbt_baseline:sage gbt_baseline:bwgnn
```

## Development runs

```bash
PROC_OUT=dev python -m src.models.rule --tag dev
PROC_OUT=dev python -m src.models.gbt --tag dev
PROC_OUT=dev python -m src.evaluate --tag dev --models rule_floor gbt_baseline
PROC_OUT=dev python -m src.models.gbt --graph 1 --graph-suffix _mature_l2_exclude --name gbt_walletprop --tag dev
PROC_OUT=dev python -m src.evaluate --tag dev --pairs gbt_walletprop:gbt_baseline --suffix _graph
```

The graph features of the main model (`gbt_walletprop`) must be generated first, see
[GRAPH_PROPAGATION.md](GRAPH_PROPAGATION.md).

`python scripts/simulate_final.py --src dev --tag dev` rehearses the final-test procedure on the development
test set (labels separated, saved models, `--split final`) and checks it reproduces every number of the normal
evaluation.

## Final test set

The final test set is locked (`src/lock.py`): any script touching 21 Sep - 6 Oct stops unless
`--unlock-test` is given, and only from 22 Dec. Models are not retrained: they are the ones saved by the
development run with the frozen configuration. `docs/CONVENTIONS.md` (Test sets) names the models that were scored a
second time.

```bash
# each model owner, with the frozen configuration (examples)
PROC_OUT=final python -m src.models.gbt --load gbt_baseline_dev --tag final --unlock-test
PROC_OUT=final python -m src.models.xgb_graph --load xgb_graph_dev --tag final --unlock-test
PROC_OUT=final python -m src.models.rule --tag final --final --val-from rule_floor_dev --unlock-test

# then the evaluation, labels joined from data/processed/final/labels_final.parquet
PROC_OUT=final python -m src.evaluate --tag final --split final --unlock-test \
    --models rule_floor gbt_baseline xgb_graph gbt_walletprop \
    --pairs xgb_graph:gbt_baseline gbt_walletprop:gbt_baseline gbt_walletprop:xgb_graph
```

When the prediction files come from several machines, copy them all into `experiments/preds/` and run the
same command with `--check` first: it lists every model and checkpoint with its validation rows, final rows and
seeds, and exits with an error if a file is missing or incomplete.
