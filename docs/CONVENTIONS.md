# Conventions

These definitions are shared by every module. `src/config.py` holds the matching constants.
Change them only by pull request, updating this file and `src/config.py` together.

| Item | Convention |
|---|---|
| Label | A token survives (`label = 1`) if it graduates within 24 h, or if it is not drained in hour 1, hours 1-24 contain >= 5 trades from >= 3 wallets other than the creator, and the curve reached at least 0.1 SOL within 24 h (`SURV_MIN_SOL`). Below that floor the trades move almost no real money; such "dust" tokens get label 0 and are not excluded. Tokens that graduate in mayhem mode count as survivors like any other graduation; results are also reported without mayhem tokens and split by mayhem / non-mayhem. |
| Drained | Among trades with `0 <= offset_s <= 3600`, in trade order, the last trade leaves the curve at <= 1% of the hour-1 peak (peak > 0, creator trades included). A token with no trade in hour 1 is not drained. |
| Trade order | `(slot, tx_index` with NULL last`, source file, row in file)`; see `trade_ord()`. Duplicate trades from overlapping source files keep the first copy by (file, row); see `trades_src()`. The last two keys make every run reproducible; they may not match the original instruction order. |
| Excluded tokens | `exclude = 1` when the token graduates within 5 s, its 24 h window passes the end of the trade data, it has any trade gap in hour 1, or >= 60 minutes of trade gaps in hours 1-24 (`GAPLATE_MAX_MIN`). Gaps come from `data/processed/data_gaps.csv`; see `docs/DATA_GAPS.md`. |
| Timestamps | `graduated_ts`: graduation; `drain_ts = created_ts + 3600` for drained tokens (when the drain is certain); `outcome_ts`: graduation within 24 h -> `graduated_ts`; drained and not graduated -> `created_ts + 3600`; otherwise `created_ts + 86400`. `rug_ts` (last hour-1 trade of a drained token) is for reference only. |
| Checkpoints | 0 ("<= 1 s", every trade in the creation second), 30 s, 60 s, 300 s. Checkpoint t uses trades with `offset_s <= t` only. |
| Open tokens | `open_t = 1` when (`graduated_ts` is null or `graduated_ts > created_ts + t`) and (`real_sol_max = 0` or `real_sol_now > 1% real_sol_max`). Computed once in `baseline_features.py` and stored in every `features_<t>s.parquet`. Never filter on `outcome_ts`, since it uses information after the checkpoint. |
| Evaluation set | Training, MCC threshold selection and evaluation use open, non-excluded tokens only. |
| Split (UTC, by creation time) | Development: history 10-14 Aug (never scored); train 15-20 Aug; 21 Aug dropped (purging: its labels settle during validation); validation 22-23 Aug; development test 24-27 Aug. Final test: 21 Sep - 6 Oct, with 14-20 Sep as history only. Both avoid the large data gaps of 2-8 Sep and 18-20 Sep. |
| Test sets | The development test set has been used many times while fixing labels and features, so main conclusions come from the final test set. The final test set is scored exactly once, on 22 Dec, by models trained on the development train set with settings frozen on validation, without retraining. Its labels are kept in a separate `labels_final.parquet` until then. |
| Metrics | PR-AUC (primary); ROC-AUC; MCC with the threshold chosen on validation; precision among the 100 highest survival scores per day among open tokens. 95% confidence intervals for differences by paired block bootstrap over 1-hour blocks (B = 1000), Holm correction over the four checkpoints. Reported for all tokens and for new creators. |
| New creator | The creating wallet made no token in the previous 5 days. |
| Leakage | No feature may use a trade after the checkpoint. History features and graph seeds only use outcomes known before the scored token's checkpoint (`graduated_ts`, `drain_ts` or `outcome_ts` before `created_ts + t`), from non-excluded tokens only, for both good and bad outcomes. |
