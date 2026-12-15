# TV4 Report Contributions

## Needed On December 15

Send `progress_2026-12-15.tex` to TV1 or paste its contents into the group's
progress report in Murfy. It is a contribution to the three-page group report,
not a separate submission.

Build a readable standalone preview from the repository root:

```bash
mkdir -p data/handoffs/2026-12-15
tectonic --outdir data/handoffs/2026-12-15 \
  report/tv4/web_mining_progress_2026-12-15.tex
```

Only the fragment belongs inside an existing LaTeX document; the preview wrapper
provides its own preamble and document environment.

The corresponding plain-text message and recipients are in
`docs/handoffs/2026-12-15_tv4_web_mining.md`. Evidence and caveats are in
`docs/PILOT_PROPAGATION.md`.

## Later, Not Claimed Complete

- December 17: a few progress-slide points for TV1.
- December 20: graph features and main-model validation predictions to TV1/TV5.
- December 21: validation-selected graph configuration, ablations and 3-5 cases.
- December 22: frozen test predictions to TV2.
- December 24: approximately three pages on the method and two on
  ablations/shuffle/cases for TV1's final-report assembly.
- December 25: final slide contribution, 3-4 slides.
