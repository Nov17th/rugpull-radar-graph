# TV4 Web Mining Handoff - 15 December 2026

## Send To TV1 Today

The group progress report is due today and is limited to three pages. Send the
following half-page contribution to TV1; TV1 assembles and submits the group
report. Do not submit this as a separate group report.

> I have brought the time-respecting TrustRank/BadRank propagation core into the
> new repository and run the labeled pilot. At hourly snapshots, only earlier
> wallet-token edges and known eligible outcomes are used; wallets above the
> 2,000-token historical-degree limit are removed. Runs for k=1, 2 and 3 completed
> at 0/30/60/300 seconds, producing 12 feature tables with 514,079 tokens each.
> All output-coverage and score-range checks pass, and eight tests cover temporal
> boundaries, exclusions, hubs and checkpoint visibility. Recomputed k=1 matches
> the supplied tables except for a corrected final-checkpoint cutoff affecting
> 4/8/21 tokens at 30/60/300 seconds. These are implementation checks, not new
> predictive-accuracy results. From December 16-18 I will compare hub limits and
> windows, add the planned creator/shuffle controls, and connect to TV2's common
> GBT/evaluator. Current defaults have not been selected on validation. The first
> snapshots have less than seven days of history because the pilot starts on
> August 10.

## Files To Send Or Paste

- Detailed evidence: [pilot validation](../PILOT_PROPAGATION.md).
- Ready-to-paste LaTeX:
  [progress contribution](../../report/tv4/progress_2026-12-15.tex).
- A standalone PDF can be built from
  [preview wrapper](../../report/tv4/web_mining_progress_2026-12-15.tex).
- The offline handoff bundle is generated under `data/handoffs/2026-12-15/`.
  It is intentionally not committed.

For Murfy or another shared LaTeX editor, paste the contribution file into TV1's
progress-report section. Do not paste the standalone wrapper's `documentclass`
or `document` environment into an existing report.

## Coordination Messages

**TV2:** Please share the common GBT/evaluator and prediction-column contract for
the December 16-18 pilot comparisons. The current tables are coverage results;
no PR-AUC/MCC claim or winning k is being reported.

**TV3:** The run uses the supplied `pilot_l2_s01` tokens and its current labels.
Please confirm the agreed data tag/splits for the next model runs. The partial
early history and end-boundary correction are recorded in the validation note.

**TV1:** Please review the foundation PR and include the contribution in today's
progress report. The G2 tuning, shuffled-seed experiment, ablations and case
studies are explicitly pending.

## Not Due Today

The final method section (about three pages), ablation/shuffle/case-study section
(about two pages), and final 3-4 slides follow the later plan milestones.
Do not present those results as completed now. The final report contribution is
due to TV1 on December 24; the final experiment configuration is frozen before
the planned December 22 test evaluation.
