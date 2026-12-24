"""Choose --m-prev for XGB-Graph on validation.

Reads the validation rows of experiments/preds/xgb_graph[_m<M>]_<tag>_<t>s.parquet for each value (seed 0) and
prints the validation PR-AUC per checkpoint, for all tokens and for new creators. The development test set is not
read.

Values: the 1-2-5 series from 1, the smallest possible value, to 50. They were fixed from the output of
scripts/wallet_history.py with the former rules of the graph. There, each doubling of M added about 6 to 10 points to
the share of links whose whole history is linked and almost doubled the number of edges, hence the log scale, and 50
was about the median number of earlier tokens per non-hub link (51 to 97, depending on the checkpoint).

Rule, fixed before training: the one-standard-error rule (Hastie, Tibshirani and Friedman, The Elements of
Statistical Learning, 2009). Score = all-token validation PR-AUC averaged over the checkpoints. Chosen = the
smallest value whose score is at most one standard error below the best score, using the standard error of the
paired difference from the best (all values are scored on the same tokens), from a bootstrap over creation hours
as in src/evaluate.py. If the best value is the largest one, train the next value of the series and compare again.

Example:
    python scripts/compare_m_prev.py --tag dev
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import preds  # noqa: E402
from src.config import CHECKPOINTS, EXPERIMENTS  # noqa: E402
from src.evaluate import B_DEFAULT, Ranked  # noqa: E402
from src.graph.token_graph import m_suffix  # noqa: E402


def val_rows(name: str, t: int):
    """Validation rows of one prediction file, sorted by mint, with the seed-0 score."""
    df = preds.read(name, t)
    if df is None:
        sys.exit(f"missing {preds.path(name, t)}: train it first (python -m src.models.xgb_graph --m-prev ...)")
    v = df[df.split == "val"].sort_values("mint").reset_index(drop=True)
    return v.assign(score=v.score_s0)[["mint", "created_ts", "label", "is_new_creator", "score"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--values", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50])
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    a = ap.parse_args()
    values, ts = sorted(set(a.values)), a.checkpoints
    names = {m: f"xgb_graph{m_suffix(m)}_{a.tag}" for m in values}

    rows = {t: {m: val_rows(names[m], t) for m in values} for t in ts}
    for t in ts:
        ref = rows[t][values[0]]
        for m in values[1:]:
            if not rows[t][m].mint.equals(ref.mint):
                sys.exit(f"[{t}s] m_prev = {m} and m_prev = {values[0]} were scored on different validation tokens "
                         f"(was one of them trained with --restrict, or on other splits?)")

    # point estimates; check them against the result files written by the training runs
    ap_all = {t: {m: Ranked(r.label, r.score).ap() for m, r in rows[t].items()} for t in ts}
    for m in values:
        for r in json.loads((EXPERIMENTS / f"{names[m]}.json").read_text())["results"]:
            t, run = r["checkpoint_s"], next(x for x in r["runs"] if x["seed"] == 0)
            if t in ap_all and abs(run["val"]["all"]["pr_auc"] - ap_all[t][m]) > 1e-9:
                print(f"warning: [{t}s] m_prev = {m}: PR-AUC from the predictions {ap_all[t][m]:.6f} differs from "
                      f"{names[m]}.json {run['val']['all']['pr_auc']:.6f}")

    # block bootstrap over creation hours, the same draw for every value and checkpoint
    hours = np.unique(np.concatenate([rows[t][values[0]].created_ts.to_numpy() // 3600 for t in ts]))
    inv = {t: np.searchsorted(hours, rows[t][values[0]].created_ts.to_numpy() // 3600) for t in ts}
    ys = {t: rows[t][values[0]].label.to_numpy() for t in ts}
    ranked = {t: {m: Ranked(rows[t][m].label, rows[t][m].score) for m in values} for t in ts}
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(B_DEFAULT):
        cnt = np.bincount(rng.choice(len(hours), size=len(hours), replace=True), minlength=len(hours))
        w = {t: cnt[inv[t]] for t in ts}
        if any((w[t] * ys[t]).sum() == 0 for t in ts):
            continue  # a sample without a positive at some checkpoint has no PR-AUC
        boot.append([np.mean([ranked[t][m].ap(w[t]) for t in ts]) for m in values])
    boot = np.array(boot)
    score = {m: float(np.mean([ap_all[t][m] for t in ts])) for m in values}
    best = max(values, key=lambda m: score[m])
    ib = values.index(best)
    se_diff = {m: float((boot[:, i] - boot[:, ib]).std(ddof=1)) for i, m in enumerate(values)}

    def table(title, cell):
        print(f"\n{title}")
        print(f"{'t':>5} | " + " | ".join(f"{f'm_prev = {m}':>12}" for m in values))
        for t in ts:
            print(f"{t:>4}s | " + " | ".join(f"{cell(t, m):>12}" for m in values))

    table("Validation PR-AUC, all tokens (seed 0)", lambda t, m: f"{ap_all[t][m]:.4f}")
    print(f"{'mean':>5} | " + " | ".join(f"{score[m]:>12.4f}" for m in values))

    def new_creator_ap(t, m):
        r = rows[t][m][rows[t][m].is_new_creator.astype(bool)]
        return f"{Ranked(r.label, r.score).ap():.4f}"
    table("Validation PR-AUC, new creators (seed 0; shown only, not used for the choice)", new_creator_ap)

    within = {m: score[m] - score[best] >= -se_diff[m] for m in values}
    chosen = min(m for m in values if within[m])
    print(f"\nOne-standard-error rule, SE of the difference from the best ({len(boot)} bootstrap samples over "
          f"{len(hours)} creation hours):")
    for m in values:
        d = score[m] - score[best]
        print(f"  m_prev = {m}: mean {score[m]:.4f}, difference {d:+.4f}, SE {se_diff[m]:.4f}"
              + ("" if m == best else f" -> {'within 1 SE' if within[m] else 'below'}"))
    print(f"Chosen: m_prev = {chosen}")
    if len(values) > 1 and best == values[-1]:
        print("  The best value is the largest one compared: train the next value of the 1-2-5 series and compare "
              "again before deciding.")


if __name__ == "__main__":
    main()
