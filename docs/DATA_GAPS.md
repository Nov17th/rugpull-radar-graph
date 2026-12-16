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
- Several trades can share `(slot, tx_index)` and the table has no instruction index, so ties are broken by a convention (row in the HF file). Tables built before this convention (e.g. the 10-27 Aug pilot) used the row in the built file, which is not reproducible. Against that pilot, 15 of 710,921 tokens change `last_1h` or `real_sol_now`; one changes `drained_1h` (label unchanged, 9 creator-history values follow). Labels, `exclude` and `grad_24h` are identical. Two rebuilds with different thread counts now give identical tables.
- 11 files store `tx_index` as int64 instead of int32; DuckDB merges them.
- No token trades on the bonding curve more than 60 s after graduation.
- The supplied Lưu trữ review (5e7101a) reports 1,519 mayhem among 3,325 graduated tokens with zero trade peak (about 46%). Acer did not remeasure that full-period result.

## 4. Measurements behind the rules

**How many labels does a trade gap flip?** On 125,849 train tokens without gaps, trades in a random window of
L minutes inside hours 1-24 were removed and the label recomputed. Labels 0 never flip (missing trades only
reduce the late-trade count). Share of labels 1 that flip: 0.14% (5 min), 0.34% (10), 0.70% (30), 1.49% (60),
2.86% (120).

**Inferring graduation from trades.** On days without graduate gaps, the first trade reaching 84.9 SOL matches
`graduated_ts` to the second, and only 0.013% of non-graduated tokens reach it. This does not work for mayhem
tokens, which graduate with a low curve (median ~1 SOL). The rule is not needed for the chosen split (below).

**Survival floor.** Among surviving tokens that did not graduate, the 24 h peak curve has a clear gap: the
lowest 5% are below 0.02 SOL, while the 10th percentile is already 1.2 SOL. The floor of 0.1 SOL removes
3.3% of the positive labels in the development test set.

## 5. Rules (implemented in `src/data/labels.py`)

Gap columns per token:
- `gap1h_min`: minutes of trade gaps overlapping [creation, creation + 1 h];
- `gaplate_min`: minutes of trade gaps overlapping [creation + 1 h, creation + 24 h];
- `histgap_h`: hours of create gaps in the 5 days before creation (reporting only).

A token is excluded when `gap1h_min > 0` (hour 1 decides the drain label and every feature) or
`gaplate_min >= 60`. A 30 min threshold would exclude 28% of the development test tokens (gaps of 25-26 Aug);
60 min excludes 6.2% (final test 3.3%). 30 and 120 min are kept as sensitivity runs (`GAPLATE_MAX_MIN`).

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
| Final test | 21 Sep - 7 Oct | scored once on 22 Dec; after every large gap |

Purging follows López de Prado (*Advances in Financial Machine Learning*, ch. 7) and drops tokens by
creation time, not by `outcome_ts`: drained tokens settle earlier than survivors, so dropping by `outcome_ts`
would bias the labels. The history of 21-25 Sep includes the 18-20 Sep gaps; results without 21-24 Sep are
reported as a check.

## 7. Distribution shift (not an error)

- New-creator share: about 0.19-0.24 until 11 Sep, then 0.29 (12 Sep), 0.40-0.42 (13-14 Sep), 0.30-0.39 after.
- Mayhem share: about 0.15-0.18 in August, 0.25-0.39 in September.
- Results are therefore also reported per week, and the MCC threshold chosen on validation may shift.

## 8. Labelling in related work

The HF data has no rug-pull labels; related work builds labels from rules:
Mazorra et al., *Do not rug on me* (2022); Cernera et al., USENIX Security 2023;
*Early Rug Pull Detection on Solana* (arXiv:2611.13342); MELT/MemeTrans (arXiv:2602.13480);
Marino et al. (arXiv:2602.14860, graduation label); TM-RugPull (arXiv:2602.21529).


## 9. Acer TV3 development quote audit

The audit covers 710,921 distinct mints created in [2026-08-10, 2026-08-28) UTC. The creation reserve join had one row per mint and complete reserve evidence for this window. Of 16,853 mint reserves that differ from 30,000,000,000, 16,526 have trades and all their observed trades have zero amount, zero virtual reserve and zero real reserve in the SOL fields. The other 327 have no trades. The reserve rule leaves the quote currency of these 327 unidentified. The audit found no mixed zero/nonzero group on this dev source.

The TV3 v1.0 exclusion adds 16,342 mints after the previous exclusions, including all 327 with no trades. It adds 10,349 mayhem and 5,993 non-mayhem mints. Before old exclusions, the affected reserve group contains 10,613 mayhem and 6,240 non-mayhem mints. Added exclusions by history/train/purge/validation/dev test are 2,833/5,758/935/1,856/4,960.

In that reserve group, 368 mint labels are 0 despite at least five deduplicated trades and three distinct non-creator wallets in (3,600, 86,400] seconds. Of those, 363 pass the previous exclusions. For train, validation and dev test only, the corresponding counts are 268 and 264. The 368 have no graduation within 24 hours, no hour-one drain and a 24-hour peak below 0.1 SOL. Removing only the floor would flip all 368, including 363 that pass the previous exclusions. This is a rule sensitivity measurement. True outcomes were not independently adjudicated.

The 43 local trades_t4 partitions reproduced late trade and wallet counts for all 16,526 affected mints that traded. The two source gap CSVs agreed within the dev windows after normalizing and applying the thresholds. A3 keeps the current history rule. A graduation after 24 hours can enter the creator and name history once observed, strictly before the target creation second and within the five-day event lookback, only for a non-excluded source. The label remains bounded to 24 hours. The synthetic suite checks hour 25, the same-second boundary, exclusion, the exact lookback edge and insufficient coverage.


## 10. TV3 v1.0 — frozen on 16 December 2026

The decision freezes the dev labeling rule for Web Mining on the verified 2/4-thread builds. This is a rule-derived research label. It does not establish fraud, an independently confirmed 24-hour outcome, or an error rate below 5%. See CONVENTIONS.md for A1, A2, A3 and C3 and the exact units and windows. The independent-SQL audit of processed inputs covered 710,921 mints with zero disagreements in 21 fields. The main audit cohort has 446,005 mints and 18,159 positives, using the eligible train/validation/dev-test split without an open-checkpoint filter. A validated reference is still missing for the fixed blinded set of 1,000.

See [TV3 rule v1.0](TV3_RULE_v1.0.md) and the [label audit](../tools/tv3/audit/REPORT_LABEL_QUALITY_TV3.md).
