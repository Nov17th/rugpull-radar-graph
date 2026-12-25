# Golden set

A small, independently checked sample of the test set, so that the survival labels (and the models scored
against them) can be trusted beyond "the rule was applied as written".

## Why

Every label comes from one rule (`docs/CONVENTIONS.md`) applied to one source (the Hugging Face tables). Two
things can go wrong, and the pipeline tests cannot see either:

1. **Data errors**: trades missing or duplicated in the source, ordering, gaps, quote currency. The label is then
   computed correctly from wrong inputs.
2. **Construct errors**: the rule labels a token "survived" (for example 5 trades by 3 bots in hour 2) or "dead"
   when a person looking at the market would disagree.

An earlier label audit (commit `3799c6c`, removed in `7615326`) planned a blind review of 1,000 tokens. Nobody
reviewed them, because the audit found no independent source to review them against. Public rug-pull datasets
(SolRPDS, to 11/2024; the 117-token benchmark of arXiv 2603.24625, H1 2025; MemeTrans) do not cover Aug-Oct 2026 and
use other definitions.

## Options considered

| Option | Independent of the HF tables? | Checks | Cost | Verdict |
|---|---|---|---|---|
| A. Re-label a sample by hand from the HF tables | No | Nothing the rule does not already do | Medium | Rejected: circular |
| B. Match an external labelled dataset | Yes | Construct | Low | Rejected: no overlap in time, other label |
| C. Look tokens up by hand on Solscan / DexScreener / pump.fun | Yes | Construct | High; not reproducible; sites show today's state, not hour 24 | Kept only as a fallback for reviewers |
| D. Re-derive the label from raw chain transactions (RPC) | Yes, for ingestion | Data errors, automatically, exactly | Machine time only | **Chosen, layer 1** |
| E. Blind review of chain evidence cards in two passes, disagreements adjudicated | Yes | Construct | About 2 x 200 short reviews | **Chosen, layer 2** |

D alone cannot see construct errors (it applies the same rule); E alone is too slow to also catch data errors and
needs evidence that does not come from the HF tables. Together they separate "the data is wrong" from "the rule is
wrong". The chain is the primary source the HF tables were built from, so it is the most direct check available.

### Sample design

| Design | Positives sampled | Note | Verdict |
|---|---:|---|---|
| 200 at random | about 8 (4% survive) | No estimate for label 1 | Rejected |
| 100 per class at random | 100 | Unbiased per class; few near-threshold tokens (about 10-16) | Reasonable |
| 100 per class, each split 70 clear / 30 near a threshold | 100 | Unbiased with weights N_h / n_h; 2-3x more tokens where errors are likely | **Chosen** |
| 500 per class (plan of the earlier audit) | 500 | 2,000 reviews: not feasible in the time available | Rejected |

"Near a threshold" follows the plan of the earlier audit, written before this sample was drawn: 24 h maximum 0.08-0.12 SOL, 4-6 late
trades, 2-4 late wallets, last/peak of hour 1 0.008-0.012, or 50-70 min of late trade gaps. Fixing it before any
golden-set data was seen avoids choosing strata after the fact. With 0 errors, the one-sided Clopper-Pearson bound
at 0.05 / 4 (Bonferroni over the strata) is 6.1% for a stratum of 70 and 13.6% for one of 30.

### Which test set

The **development test set (24-27 Aug)**. The sample was drawn while the final test set was still locked
(`src/lock.py`, open from 22 Dec). The same commands run on the final test set with `--split final --unlock-test` and
the final tokens table. After `scripts/split_final_labels.py` that table keeps 12 columns; `sample.py` joins
`labels_final.parquet` back (the file next to it, or `--labels`). The golden set measures label quality, which is a
property of the rule and the data, so a check on the development test set carries over to the final period as long as
the rule and the source do not change (data gaps excepted, see `docs/DATA_GAPS.md`).

## Frame and sample (`src/golden/sample.py`)

Frame: tokens created in the split, `exclude = 0`, quoted in SOL: the evaluation denominator before the
checkpoint filter. Strata label x near; simple random sampling without replacement within each stratum, mints
sorted, `numpy.random.default_rng(20261220)`, label 0 before 1, near before clear. Blind IDs `G001`... are given
after a separate shuffle. Development test set: frame 167,440 tokens (6,864 label 1), the same counts as in the earlier audit.

| Stratum | N_h | n_h | Weight |
|---|---:|---:|---:|
| L0_near | 16,060 | 30 | 535.3 |
| L0_clear | 144,516 | 70 | 2,064.5 |
| L1_near | 1,106 | 30 | 36.9 |
| L1_clear | 5,758 | 70 | 82.3 |

Files go to `data/golden/<name>/` and are never committed. `key.csv` (mint to label, stratum) stays with the
person running the scripts until both reviewers are done; reviewers get `blind.csv`, `cards/` and their sheet.

## Layer 1: chain label (`src/golden/evidence.py`)

For each token, all signatures of its bonding-curve account (the Pump PDA of the mint) from creation to +24 h are
listed (`getSignaturesForAddress`, seeking backwards from a block found within 30 s after +24 h, so no
transaction before +24 h is missed). The curve account goes quiet at graduation, while the mint carries every AMM
swap afterwards (hundreds of thousands for some tokens), so this keeps the listing small; the mint itself is listed
for 23-25 h only, for the card. Transactions are decoded (Pump `CreateEvent`, `TradeEvent`, `CompleteEvent`;
PumpSwap `BuyEvent` / `SellEvent`) only as far as needed to decide each part of the rule exactly, because the
public RPC serves about one `getTransaction` per second. Identical trades of one wallet in one transaction are
merged, first copy kept, as in the pipeline (`docs/CONVENTIONS.md`, De-duplication).

- graduation: the last classified transaction before +24 h shows whether the curve was still trading; if not, a
  binary search finds the completing transaction;
- drain: the last curve trade of hour 1 gives `last_1h`; a curve never holds more than 90 SOL, so
  `last_1h > 0.9` proves "not drained"; otherwise hour 1 is decoded in a spread order until a trade at
  >= 100 x `last_1h` proves the drain, or all of hour 1 is decoded;
- late trades: hours 1-24 in time order until >= 5 trades from >= 3 wallets other than the creator (and the 0.1 SOL
  floor) are seen, or to the end.

The chain has no data gaps, so no exclusion applies. Tokens that hit the decoding cap are marked `partial` and
count as unclear. A run of the 200 tokens takes a few hours on the public endpoint and resumes from its cache;
`SOLANA_RPC_URL` (your own endpoint, never committed) and `GOLDEN_RPS` make it faster.

## Layer 2: blind review

Each reviewer works alone on `reviewer_<k>.csv`, using the card `cards/<gid>.md` and, if needed, Solscan. Cards
show creation, graduation, per-hour activity, decoded trades and the market around hour 24, with no label and no
dataset field. Do not open `key.csv`, `chain.csv`, predictions or the other sheet.

Question: **did this token survive its first 24 hours as a real market?**

| Verdict | Use when |
|---|---|
| `survived` | It graduated as a genuine market, or after hour 1 it still drew real trading from several independent wallets with non-trivial SOL, and it was not emptied in hour 1. |
| `dead` | It was emptied in hour 1 (curve SOL taken out by the creator or insiders), or after hour 1 there is no trading, only dust amounts, or only the creator / one wallet / an obvious bot loop. |
| `unclear` | The evidence conflicts or is missing (say what in `reason`). |

`confidence` 1-3; `reason` one short phrase (for example "drained min 12 by creator", "graduated, pool active at
24 h", "3 bot wallets ping-pong"). Judge the market, not the rule's thresholds; do not infer fraud. After both
sheets are complete, `python -m src.golden.score --name dev --adjudication` writes `adjudication.csv` with the
disagreements for the adjudicator, who sees both verdicts and reasons.

## Running the review

Four roles, kept separate:

| Role | Sees | Does |
|---|---|---|
| Coordinator (owner of the golden set) | everything | builds the packages, collects sheets, runs `score`; does not review |
| Reviewer 1, reviewer 2 | `reviewer_<k>.zip` only | fill their own sheet alone, without talking about cases |
| Adjudicator | `adjudicator.zip` only | settles each disagreement from the card and both reasons |

1. `python -m src.golden.handout --name dev` writes `handout/reviewer_1.zip` and `reviewer_2.zip`: the 200
   cards, the reviewer's own sheet and this guide. `key.csv`, `chain.csv`, `evidence/` and `strata.csv` are
   never packed.
2. Reviewers send back the filled `reviewer_<k>.csv`; the coordinator puts it in `data/golden/dev/`.
3. `python -m src.golden.score --name dev --adjudication` writes `adjudication.csv` with each disagreement and
   both verdicts, confidences and reasons; `handout` then also writes `adjudicator.zip`.
4. The adjudicator fills `verdict` and `reason`; `python -m src.golden.score --name dev` (with `--preds` for the
   models) writes the final report.

## Reporting (`src/golden/score.py`)

`python -m src.golden.score --name dev [--preds gbt_baseline_dev rule_floor_dev ...]` writes
`experiments/golden_dev.md`:

1. Fidelity: weighted share of tokens whose dataset label differs from the chain label, with a conservative upper
   bound (Clopper-Pearson per stratum at 0.05 / 4, unclear counted as errors, weighted by N_h / N), and per-field
   differences. Each difference is a pipeline issue to fix or explain.
2. Reviewers: agreement and Cohen's kappa before adjudication.
3. Label error against the reviewers' reference, overall and per class, same estimator.
4. Models on the golden set, weighted: indicative only. 200 tokens cannot rank models whose PR-AUC differs by a few
   points; the main comparison remains the block bootstrap on the full test set.

Report the rate and its bound together, and "construct" and "data" errors separately.

## Results (development test set)

Layer 1 is done: all 200 tokens were measured exactly on chain, and **no dataset label differs from the chain
label** (0/200; weighted upper bound 6.8%). No field measured on chain differs either: graduation (200 tokens),
drain (164), `last_1h` (149), hour-1 trade count (72), late trades and wallets (31), SOL quote (183). The
pipeline reproduces the chain for these tokens.

Layer 2 is done as well (25 Dec). The two review passes agree on 166 of the 200 tokens (83%, Cohen's kappa 0.63), and the
other 34 were adjudicated. The result is 153 `dead`, 45 `survived` and 2 `unclear`. Against the dataset label:

| Dataset label | Tokens | Confirmed | Rejected | Unclear |
|---|---:|---:|---:|---:|
| 0 (did not survive) | 100 | 100 | 0 | 0 |
| 1 (survived) | 100 | 45 | 53 | 2 |

Weighted by stratum, the review rejects 49% of the tokens labelled as survivors (95% CI 39-59%), which is 2.0% of all
tokens. The label rule is therefore generous: it accepts tokens whose trading after hour 1 is very small (the rejected
survivors have a median of 8 late trades). The label is kept as it is, because changing it now would fit the rule to
these 200 tokens. The report instead repeats the main comparison under other rules (`scripts/label_rules.py`): a looser
one (3 late trades from 2 wallets), two stricter ones (10 from 5 and 20 from 10), and the strictest of these with a peak
of at least 5 SOL as an extra condition. The gain of the main model is positive at every checkpoint under all of them;
with the 5 SOL condition, its 95% interval includes zero at 30 and 60 s.

## Limits

- The chain check reuses the label rule: it proves the data, not the rule. Layer 2 covers the rule.
- Venues after graduation other than PumpSwap (Raydium, Meteora, aggregators) are counted from signatures but not
  decoded; reviewers check them on Solscan.
- Reviewers may know the rule; the card hides the label, the stratum and every dataset field.
- With 100 tokens per class, the share of rejected survivors is known only to within about 10 points.
