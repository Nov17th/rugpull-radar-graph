# Mature-seed wallet-token propagation

`src/graph/propagate.py` computes smoothed trust and distrust features from historical wallet-token links, and
`src/graph/tune.py` compares feature groups with the shared GBT on validation. Both use the splits and the training loop
of the project. The chosen configuration is stored in `src/graph/selected_dev.json`.

## Input contract

Use matching token, baseline-feature and processed-trade tables.
`tokens.parquet` must contain `mint`, `creator`, `created_ts`, `slot`, `tx_index`,
`label`, `exclude`, `grad_5s`, `graduated_ts`, `outcome_ts`, and `drain_ts`.
An eligible drain must have `drain_ts = created_ts + 3600`, the time at which
the first-hour outcome becomes certain. `rug_ts` cannot replace it, because that time is only recognized afterwards.
Trade tables need `mint`, `wallet`, `ts`, and `offset_s`.

Prefer processed trades from the same input release. If only token tables are available,
`python -m src.data.graph_trades --help` describes a compact public-source fetcher.
It pins its source revision in `download.json`; verify that revision against the
token and baseline inputs. It retains early-trade columns only,
so it cannot rebuild labels or behavioural baseline features.

## Time and population definitions

- An hourly snapshot at `h` uses historical edges in `[h - window, h)`.
  Each wallet-token pair is binary, including across overlapping source files.
  The loader retains a 300-second pre-window context before deduplicating first
  events, so scoring one day agrees with taking that day from a longer run.
- The graph contains creator edges and wallets trading within 300 seconds.
  Buys and sells both count. The `g_buy_*` names are older and refer to
  every early trader other than the creator, not only to buyers.
- Target wallets are visible only at offsets `<= checkpoint`. Checkpoint 0 includes
  trades in the creation second. A token created just before `--end` retains its
  complete 300-second trade tail.
- Both outcome channels require non-excluded, non-self-graduating tokens created
  **strictly more than 24 hours before h**, with a valid label and `outcome_ts < h`.
  The one-second strict boundary matches `cr_prev_resolved`.
- Good means an already observed graduation or an already known positive label;
  bad means an already observed first-hour drain. Future graduations never remove
  an otherwise known bad outcome early.
- `exclude` removes the currently overlapping good/bad sources from the reference
  population. `good-only` retains them as good, never bad. This is based on known
  outcomes at `h`, not on a graduation that comes later.
- `n_u` counts the wallet's eligible, resolved reference tokens after hub removal.
  Like `cr_prev_resolved`, it includes resolved neutral tokens: a label-0 token
  without a first-hour drain is zero in both channels. Thus `g_u + b_u <= n_u`,
  not necessarily equality. Ambiguous tokens excluded by policy do not count in `n_u`.

Base rates `p_b`, `p_g` are unweighted token fractions in that snapshot's eligible
historical source population, before hub removal; no future/whole-dataset prevalence
is used. For an empty reference population both rates are zero, and the features and the snapshot report show
a support of zero.

At depth 1:

```text
distrust_u = (b_u + lambda * p_b) / (n_u + lambda)
trust_u    = (g_u + lambda * p_g) / (n_u + lambda)
```

An unseen or removed-hub wallet receives the background rates and support zero.
At larger depths, token-to-wallet averages use the same resolved-only adjacency and
smoothed denominator at every hop; wallet-to-token averaging is followed by restart
`alpha * original_seed + (1 - alpha) * propagated_score`. Unresolved and excluded tokens
therefore never enter the denominator, at depth 2 or 3 either.

The separate `drain_24h` count uses observed events in `[h - 86400, h)`, including
sources younger than 24 hours. It counts events and assigns no seeds, so
overlapping outcomes remain in this count under both seed policies.
It follows the supplied `exclude` mask, including full-horizon coverage/gap
exclusions. Outcomes are used only from the time they are known, whereas the `exclude` mask is
applied as if it were known from the start.

## Feature families

Each run writes a JSON manifest with exact column lists, parameters, per-snapshot
seed/prior/hub counts, input token SHA-256, implementation SHA-256 and available
trade-source provenance. Outputs keep the existing good/bad and activity names.

| Family | Examples | Meaning |
|---|---|---|
| `activity` | `g_n_known`, `g_cr_deg`, `*_known_share`, `g_snp_n`, `g_late_n` | Historical participation and target role sizes, no graph outcome use |
| `trust` | `g_cr_bad`, `g_good_mean`, `g_buy_bad_mean`, role-specific scores | Smoothed trust/distrust |
| `seed_support` | `g_cr_n_seed`, `g_n_seed_mean/max/sum`, buyer/role mean/max | Wallet reference counts, not `g_n_known` |
| `recent_drain` | `g_cr_drain_24h`, `g_drain_24h_mean/max/sum`, buyer/role mean/max | Recent observed first-hour-drain counts |

The token-level sums add wallet counts; they do **not** deduplicate the same old
token across different wallets. `g_n_known` instead counts visible wallets having
any historical graph degree, including histories not eligible as seeds.

The three controls are `baseline + activity`, `baseline + trust`, and
`baseline + both`. Seed support and recent drains are left out of all three, so that the comparison isolates activity
and scores. The `all` model adds both of these families. The common baseline, including its own causal
creator history, is unchanged across these graph controls.

`--shuffle-seeds 0` permutes outcome pairs only among currently eligible resolved
sources. It also permutes recent-drain indicators among sources whose first-hour
observation time lies in the recent 24-hour interval, so no outcome feature keeps its real values. Availability,
class and event counts, priors, wallet seed support and every activity feature stay the same.

## Main model

The frozen configuration needs one run for the features and one for the model. The suffix `_mature_l2_exclude` is
added by the generator from the smoothing and the seed policy.

```bash
PROC_OUT=dev python -m src.graph.propagate \
  --start 2026-08-15 --end 2026-08-28 --k 1 --smoothing 2 --seed-policy exclude
PROC_OUT=dev python -m src.models.gbt --tag dev \
  --graph 1 --graph-suffix _mature_l2_exclude --name gbt_walletprop
```

For the final test set, generate the features before `scripts/split_final_labels.py` moves the outcome columns out of
`tokens.parquet`, then score the saved models:

```bash
PROC_OUT=final python -m src.graph.propagate --unlock-test \
  --start 2026-09-21 --end 2026-10-07 --k 1 --smoothing 2 --seed-policy exclude
PROC_OUT=final python -m src.models.gbt --load gbt_walletprop_dev --tag final --unlock-test \
  --graph 1 --graph-suffix _mature_l2_exclude --name gbt_walletprop
```

## Generate the validation grid

After preparing matching inputs:

```bash
INPUTS=data/processed/dev
GRAPH=data/processed/graph_validation
for L in 2 5 10; do
  python -m src.graph.propagate \
    --tokens "$INPUTS/tokens.parquet" --trades-dir data/processed/trades \
    --start 2026-08-15 --end 2026-08-24 --k 1 2 3 \
    --smoothing "$L" --seed-policy exclude --window-days 7 --hub-max 2000 \
    --data-tag shared_dev_20261223 --out-dir "$GRAPH/l$L"
done
python -m src.graph.tune \
  --features-dir "$INPUTS" --data-tag shared_dev_20261223 --confirmed-inputs \
  --reports "$GRAPH"/l*/propagation_*.json \
  --out-dir data/processed/graph_validation_results --tag graph_validation \
  --groups baseline all --seeds 0 1 2
```

The generator can retain purge-day feature rows; the tuning runner trains only on
August 15-20 and validates only on August 22-23. It passes only `train` and `val`
to `gbt.fit_report`, so neither development-test nor final-test predictions
are generated. It uses the shared parameter grid, early stopping on the last train day and refit.
`--k` and `--checkpoints` restrict a run to some depths or checkpoints.

The hub limit and the window were set in advance and not tuned. To try other values of `--hub-max` or `--window-days`,
use separate runs. Existing outputs are never overwritten, so each new comparison needs its own directory or tag.

Without `--confirmed-inputs`, reports are marked as provisional. Models are saved under
the experiment tag by default; `--no-save-models` keeps only reports and predictions.
Predicted validation rows use the shared
`experiments/preds/<model>_<tag>_<t>s.parquet` contract. The runner checks complete
one-to-one graph coverage and that graph and baseline use the same token release.

## Policy and control comparisons

Generate `good-only` with otherwise identical parameters, and a separate
`--shuffle-seeds 0` run. The tuning CLI uses the shared history-column selector:
`--amb drop` selects the default creator history, while `--amb good` selects the
`*_ambgood` values under the default column names. It never trains on both
versions. Compare policies in separate runs. For consistent treatment, pair
`--seed-policy good-only` with `--amb good`; reports record both choices. Good-history model
names include `_ambgood`, matching the shared GBT naming convention.

Pass a graph manifest to `src.graph.tune` with
`--groups activity trust both` for the three validation controls. `all` is a
separate comparison with the full model.
`--baseline-drop REGEX` can additionally remove selected baseline predictors.

Select parameters using validation only. Saved-model scoring and evaluation use
the shared interface described in [EVALUATION.md](EVALUATION.md), with the chosen
model and validation threshold. Graph generation also uses the shared final-test lock.

## Additional controls

The frozen configuration is recorded in
`src/graph/selected_dev.json`: smoothing 2, depth 1, common hub 2000 and seven-day
window, with the default ambiguous-outcome exclusion. One configuration is used
at all checkpoints, selected by mean validation PR-AUC over checkpoints and seeds
from the 3-by-3 grid of smoothing and depth above. The file also records each
checkpoint's GBT parameters and iterations. Neither development-test nor final scores
entered this selection.

Keep hub 2000 and the seven-day window fixed while selecting smoothing/depth.
The separate hub ablations use 500 and 5000 with the selected smoothing/depth;
they were not candidates for the main configuration.

`--no-creator` removes synthetic creator-token edges and the creator's trades of
its own token, and omits graph creator-role predictors. That wallet can still
participate as a non-creator trader of other tokens. Shared baseline predictors
remain unchanged. The run report records the flag.

`src.graph.tune --groups good bad` compares the positive and negative graph
channels. Both retain the same activity/support predictors and only matched
good/bad score statistics, so a maximum that exists only for bad scores is left out. Neither
retains the recent-drain family, which would give the positive-only model information
about bad outcomes. `--groups trust`, in contrast, keeps both outcome channels and drops the
other families.

## PageRank and HITS

```bash
PROC_OUT=dev python -m src.graph.centrality \
  --start 2026-08-15 --end 2026-08-28 \
  --trades-dir data/processed/trades --window-days 7 --hub-max 2000
PROC_OUT=dev python -m src.models.gbt --extra pagerank --tag dev
PROC_OUT=dev python -m src.models.gbt --extra hits --tag dev
```

These are outcome-free features on the same strictly prior hourly wallet-token
graph, so no score uses tokens created later. PageRank uses undirected bipartite transitions with damping 0.85. HITS
uses wallet hubs and token authorities. Only active historical vertices enter
normalization: scores have active-wallet mean 1, and unseen wallets receive 0.
Visible creator/early-trader rank summaries respect each target's checkpoint.

The fixed iteration budget is 200 with tolerance `1e-7`; the report records the
iteration counts, residuals and convergence flags, including any budget-limited
snapshots. Ranking consumes no outcome seeds. The shared loader still validates
the token-history schema; for separated final inputs, join the outcome columns
into a temporary token table only after configuration selection. Never alter the
published unlabeled final tables. Score saved models with `--extra pagerank` or
`--extra hits`, respectively, without retraining or final-label evaluation.
