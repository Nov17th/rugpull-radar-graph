# Conventions

These definitions are shared by every module. `src/config.py` holds the matching constants.
Change them only by pull request, updating this file and `src/config.py` together.

| Item | Convention |
|---|---|
| Label | A token survives if it graduates within 24 h, or if it is not drained in hour 1 and hours 1-24 contain >= 5 trades from >= 3 wallets other than the creator. Drained = at the last trade of hour 1, the bonding curve holds <= 1% of that hour's peak. Tokens that graduate within 5 s are excluded. |
| Timestamps | `rug_ts`: when the token was drained; `graduated_ts`: when it graduated; `outcome_ts`: when the outcome became certain (graduation, drain, or end of the 24 h window). |
| Checkpoints | 0 ("<= 1 s", every trade in the creation second), 30 s, 60 s, 300 s. Checkpoint t uses trades with `offset_s <= t` only. |
| Open tokens | `open_t = 1` when (`graduated_ts` is null or `graduated_ts > created_ts + t`) and (`real_sol_max = 0` or `real_sol_now > 1% real_sol_max`). Computed once in `baseline_features.py` and stored in every `features_<t>s.parquet`. Never filter on `outcome_ts`, since it uses information after the checkpoint. |
| Evaluation set | Training, MCC threshold selection and evaluation use open tokens only. |
| Split (UTC, by creation time) | History 8-14 Aug (never scored); train 15-31 Aug; validation 1-10 Sep excluding 4-5 Sep; test 14 Sep - 7 Oct. |
| Test set | Each model runs on test exactly once, after its configuration is frozen on validation. Model scripts compute test scores only when the test flag is given. |
| Metrics | PR-AUC (primary); MCC with the threshold chosen on validation; precision among the 100 highest survival scores per day among open tokens. 95% confidence intervals for differences by paired block bootstrap over 1-hour blocks. Reported for all tokens and for new creators. |
| New creator | The creating wallet made no token in the previous 5 days. |
| Leakage | No feature may use a trade after the checkpoint. Graph seeds only use outcomes known before the scored token's checkpoint. |
