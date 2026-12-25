# Gaps in the HF data and how they are handled

Dataset: `Slinky21/Pumpfun_v2_dataset` (tables `create`, `trade`, `graduate`), checked on 14 Dec 2026 over
8 Aug - 8 Oct 2026 with `scripts/check_data_gaps.py`, which writes `data/processed/data_gaps.csv`.
All times are UTC.

## 1. Coverage

| Table | From | To | Rows (after de-duplication) |
|---|---|---|---|
| create | 8 Aug 21:15 | 8 Oct 03:30 | 2,209,323 tokens |
| graduate | 8 Aug 21:16 | 8 Oct 03:29 | 66,855 |
| trade | 8 Aug 21:15 | 8 Oct 03:30 | 197,065,082 trades (first 24 h of tokens in `create`) |

History is usable from 9 Aug. Tokens created after 03:30 on 7 Oct do not have 24 h of trades.

## 2. Gaps

A gap is a period with no event longer than: create 10 min (normally ~17 tokens/min), trade 5 min
(normally thousands of trades/min), graduate 1 h (normally ~15/h).

| Missing period | Table | Effect |
|---|---|---|
| 12 Aug 03:48 - 04:35 | create, trade | small |
| 25 Aug (5 min), 26 Aug 02:21 - 02:59 | trade | first 24 h of some tokens of 24-26 Aug |
| 28 Aug 22:02 - 23:37 | create, trade, graduate | tokens of 27 Aug 22h - 28 Aug 23h |
| 2 Sep 21:48 - 3 Sep 14:56 (17 h) | create only | tokens created then are missing (trades remain); 683 graduations on 3 Sep have no create |
| 5 Sep 03:24 - 16:10 (13 h), plus many 5-29 min gaps | trade | tokens of 4 Sep 03h - 5 Sep 16h lack trades |
| 6-7 Sep: about 30 gaps of 5-150 min | create, trade | |
| 6 Sep 11:45 - 7 Sep 16:28 (29 h) | graduate | graduations then have no `graduated_ts` and would be labelled as not surviving |
| 8 Sep 04:10 - 10:58 (7 h) | graduate | same |
| 18 Sep 01h - 17h | create, scattered (~25%, ~6,600 tokens) | no continuous gap, so the 10 min threshold misses it; 195 graduations have no create |
| 19 Sep 18:44 - 23:55 (4 parts, ~2 h) | create, trade, graduate | |
| 20 Sep 02:40 - 07:51 (2 parts) | create, trade, graduate | cannot be filled since trades are missing too |
| 3 Oct 02:53 - 03:27 and three 6-9 min gaps | create, trade | small |

Scattered create loss shows up as many graduations without a create on the same day: normally 20-70 a day,
only 3 Sep (683) and 18 Sep (195) stand out. Low hourly create counts on other days (e.g. 22-23 Aug) are a
quiet market, not missing data.

## 3. Things that look wrong but are not

- `is_buy` is null for 48% of trades: all of them have `ix_name = 'sell'`, so a null is a sell.
- `tx_index` is null for 152,954 trades (0.08%): the trade order puts them last.
- Several trades can share `(slot, tx_index)` and the table has no instruction index, so ties are broken by a convention (row in the HF file). The first build of the 10-27 Aug tables, made before this convention, used the row in the built file, which is not reproducible. Compared with that build, 15 of 710,921 tokens change `last_1h` or `real_sol_now`; one changes `drained_1h` (label unchanged, 9 creator-history values follow). Labels, `exclude` and `grad_24h` are identical. Two rebuilds with different thread counts now give identical tables.
- 11 files store `tx_index` as int64 instead of int32; DuckDB merges them.
- No token trades on the bonding curve more than 60 s after graduation.

## 4. Measurements behind the rules

**How many labels does a trade gap flip?** On the 149,462 train tokens that are not excluded and have no gap,
trades in a random window of L minutes inside hours 1-24 were removed and the label recomputed. Labels 0 never
flip, because missing trades only reduce the late-trade count. Share of the 5,853 labels 1 that flip, averaged over
five random draws: 0.06% (5 min), 0.21% (10), 0.58% (30), 1.15% (60), 2.11% (120).

**Inferring graduation from trades.** On days without graduate gaps, the first trade reaching 84.9 SOL matches
`graduated_ts` to the second, and only 0.011% of non-graduated tokens (10-27 Aug) reach it. This does not work for mayhem
tokens, which graduate with a low curve (median ~1 SOL). The rule is not needed for the chosen split (below).

**Survival floor.** The development test set has 4,267 tokens that did not graduate but pass the trade and wallet
conditions of the rule. The 24 h peak of their curve has a clear gap: the lowest 3% stay at or below 0.01 SOL, while the
5th percentile is 0.32 SOL and the 10th is 2.0 SOL. The floor of 0.1 SOL falls inside this gap. It turns 158
labels from 1 to 0, which is 2.3% of the positive labels (7,022 without the floor, 6,864 with it).

## 5. Rules (implemented in `src/data/labels.py`)

Gap columns per token:
- `gap1h_min`: minutes of trade gaps overlapping [creation, creation + 1 h];
- `gaplate_min`: minutes of trade gaps overlapping [creation + 1 h, creation + 24 h];
- `histgap_h`: hours of create gaps in the 5 days before creation (reporting only).

A token is excluded when `gap1h_min > 0` (hour 1 decides the drain label and every feature) or
`gaplate_min >= 60`. A 30 min threshold would exclude 27.4% of the development test tokens (gaps of 25-26 Aug);
with 60 min, trade gaps exclude 5.2% of them, and 2.1% of the final test tokens. 30 and 120 min are kept as sensitivity runs (`GAPLATE_MAX_MIN`).

Not implemented, and not needed for the chosen split, since neither period touches the graduate gaps of
6-8 Sep and the 28 Aug graduate gap coincides with a 95 min trade gap: excluding mayhem tokens whose 24 h
overlap a graduate gap, and filling `graduated_ts` from trades in graduate gaps. Both are needed only if
2-10 Sep is used.

## 6. Split

| Set | Creation days, [start, end) | Note |
|---|---|---|
| History | 10 Aug - 15 Aug | |
| Train | 15 Aug - 21 Aug | 21 Aug dropped: its labels settle during validation (purging) |
| Validation | 22 Aug - 24 Aug | |
| Development test | 24 Aug - 28 Aug | used many times; not for main conclusions |
| Final-test history | 14 Sep - 21 Sep | creator history and graph seeds only |
| Final test | 21 Sep - 7 Oct | opened on 22 Dec; after every large gap |

Purging follows López de Prado (*Advances in Financial Machine Learning*, ch. 7) and drops tokens by
creation time, not by `outcome_ts`: drained tokens settle earlier than survivors, so dropping by `outcome_ts`
would bias the labels. The history of 21-25 Sep includes the 18-20 Sep gaps; results without 21-24 Sep are
reported as a check.

## 7. Distribution shift (not an error)

Daily shares over all tokens of the scored days, excluded tokens included:

| Share | 15-27 Aug | 21 Sep - 6 Oct |
|---|---|---|
| New creators | 0.18-0.25 | 0.31-0.44 |
| Mayhem tokens | 0.12-0.24 | 0.19-0.31 |

Results are therefore also reported per week, and the MCC threshold chosen on validation may no longer be the best one
in the final period.

## 8. Labelling in related work

The HF data has no rug-pull labels; related work builds labels from rules:
Mazorra et al., *Do not rug on me* (2022); Cernera et al., USENIX Security 2023;
*Early Rug Pull Detection on Solana* (arXiv:2611.13342); MELT/MemeTrans (arXiv:2602.13480);
Marino et al. (arXiv:2602.14860, graduation label); TM-RugPull (arXiv:2602.21529).

## 9. Tokens quoted in another currency than SOL

Some tokens are quoted in another currency (most often a value matching USDC with 6 decimals). The dataset has
no quote column, but the virtual SOL reserve at creation separates them exactly: every SOL-quoted token starts at
30,000,000,000 lamports, every other token starts at another value, and every trade of the other tokens has zero
`sol_amount`, `virtual_sol_reserves` and `real_sol_reserves`. No token mixes zero and non-zero trades.

Development data (created 10-27 Aug, 710,921 tokens): 16,853 such tokens (2.4%), 16,526 with trades and 327
without; 64% are in mayhem mode. Their share of traded tokens grows from about 1.4% (10 Aug) to 3.4% (27 Aug)
and is higher in September. Over the whole period they include all 3,325 graduated tokens with a zero peak
(46% mayhem).

The SOL rules mislabel them: they can never be drained (peak 0) nor survive by activity (0.1 SOL floor), so a
token that does not graduate always gets label 0; 368 of them have enough late trades and wallets to survive
otherwise. SOL features are all zero, `open_t` is always 1 and `drained_now` is set by any sell. They are
therefore excluded (`SOL_VIRTUAL_RESERVE_0`); the rule uses creation-time data only. Converting their curve to a
SOL-equivalent from the token reserves is left for later work.
