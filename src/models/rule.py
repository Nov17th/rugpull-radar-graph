"""Floor rule baseline, no learning: a token is scored as surviving (1) when, at checkpoint t, its creator has
not sold (cr_sold = 0) and made fewer than 10 tokens in the previous 24 h (cr_prev_24h < 10); otherwise 0.

It shows how much a learned model adds over a rule anyone can apply. It writes the same prediction files as
the models (one score column, score_s0), on the same open, non-excluded tokens.

Examples:
    PROC_OUT=dev python -m src.models.rule --tag dev
    PROC_OUT=final python -m src.models.rule --tag final --final --val-from rule_floor_dev --unlock-test
"""
import argparse

import pandas as pd

from src import preds
from src.config import CHECKPOINTS, FINAL, SPLITS
from src.lock import require_unlock
from src.models.gbt import day_range, load_table, split

NAME = "rule_floor"
MAX_CREATED_24H = 10


def rule_score(df: pd.DataFrame) -> pd.Series:
    return ((df.cr_sold == 0) & (df.cr_prev_24h < MAX_CREATED_24H)).astype(float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--final", action="store_true", help="score the final test set instead of val and test")
    ap.add_argument("--score", nargs=2, metavar=("START", "END"), default=list(FINAL["test"]),
                    help="with --final: creation range to score (default: final test set)")
    ap.add_argument("--val-from", help="with --final: prediction file whose validation rows are kept")
    ap.add_argument("--unlock-test", action="store_true")
    a = ap.parse_args()
    for t in a.checkpoints:
        df = load_table(t).assign(score_s0=lambda d: rule_score(d))
        if a.final:
            lo, hi = day_range(tuple(a.score))
            require_unlock(lo, hi, a.unlock_test, f"scoring {a.score[0]} - {a.score[1]}")
            val = preds.read(a.val_from, t) if a.val_from else None
            if val is None:
                raise SystemExit("--final needs --val-from with an existing development prediction file")
            df = df[(df.created_ts >= lo) & (df.created_ts < hi)].assign(split="final")
            out = pd.concat([val[val.split == "val"], df], ignore_index=True)
        else:
            parts = split(df, {k: SPLITS[k] for k in ("val", "test")})
            out = pd.concat([p.assign(split=k) for k, p in parts.items()], ignore_index=True)
        preds.write(out, f"{NAME}_{a.tag}", t)
        print(f"[{t}s] {NAME}: {len(out):,} rows -> {preds.path(f'{NAME}_{a.tag}', t)}", flush=True)


if __name__ == "__main__":
    main()
