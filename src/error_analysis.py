"""Error analysis of a model against a reference, from their prediction files (experiments/preds/).

The evaluated tokens, the scores and the MCC threshold chosen on validation are those of src/evaluate.py.
Survival is the positive class, so an error is a survivor scored below the threshold or a failed token scored at
or above it.

Output: experiments/errors_<model>_vs_<ref>_<tag>_<table>.csv, where <table> is
  outcomes : error rate of both models by outcome type
  buyers   : PR-AUC of both models by number of early buyers (wallets other than the creator that traded up to the
             checkpoint), for all creators, new creators and known creators. The 95% interval of the difference is
             the paired bootstrap of src/evaluate.py; it is not adjusted for the number of groups.
  tokens   : the failed tokens with the highest scores and the survivors with the lowest scores

Examples:
    PROC_OUT=dev python -m src.error_analysis --tag dev --model xgb_graph --ref gbt_baseline
    PROC_OUT=final python -m src.error_analysis --tag final --model xgb_graph --ref gbt_baseline --split final \
        --unlock-test
"""
import argparse

import numpy as np
import pandas as pd

from src.config import CHECKPOINTS, EXPERIMENTS, SURV_MIN_SOL
from src.evaluate import B_DEFAULT, Context, load, paired_bootstrap

OUTCOMES = ["graduated", "survived without graduating", "drained in hour 1", f"curve below {SURV_MIN_SOL} SOL",
            "too few later trades"]
BUYER_EDGES = [-1, 0, 2, 9, 29, np.inf]
BUYER_BINS = ["0", "1-2", "3-9", "10-29", "30+"]
FEATURES = ["n_wallets_other", "n_trades", "buy_sol", "sell_sol", "cr_sold", "real_sol_now", "real_sol_max",
            "cr_prev_5d", "cr_prev_drain_rate"]
N_TOKENS = 50  # tokens listed per checkpoint and kind of error


def outcome_type(d: pd.DataFrame) -> np.ndarray:
    """Outcome behind the label (src/data/labels.py); a token takes the first type that applies."""
    survived = d.label == 1
    return np.select([survived & d.grad_24h, survived, d.drained_1h, d.max_real_sol_24h < SURV_MIN_SOL],
                     OUTCOMES[:4], OUTCOMES[4])


def load_rows(model: str, ref: str, tag: str, t: int, ctx: Context) -> pd.DataFrame:
    """Evaluated tokens with both scores, both errors, the outcome type and the features to inspect."""
    new, base = load(model, tag, t, ctx), load(ref, tag, t, ctx)
    if new is None or base is None:
        raise SystemExit(f"missing predictions for {model}_{tag} or {ref}_{tag} at {t}s")
    (d, threshold), (b, threshold_ref) = new, base
    outcomes = ctx.labels() if ctx.split == "final" else pd.read_parquet(ctx.out / "tokens.parquet")
    features = pd.read_parquet(ctx.out / f"features_{t}s.parquet", columns=["mint", *FEATURES])
    d = (d.merge(b[["mint", "score"]], on="mint", suffixes=("", "_ref"))
         .merge(outcomes[["mint", "drained_1h", "max_real_sol_24h"]], on="mint")
         .merge(features, on="mint"))
    d["outcome"] = outcome_type(d)
    d["error"] = (d.score >= threshold) != (d.label == 1)
    d["error_ref"] = (d.score_ref >= threshold_ref) != (d.label == 1)
    return d


def outcome_table(d: pd.DataFrame) -> pd.DataFrame:
    table = d.groupby("outcome").agg(n=("mint", "size"), error_rate=("error", "mean"),
                                     error_rate_ref=("error_ref", "mean"))
    return table.reindex([o for o in OUTCOMES if o in table.index]).reset_index()


def buyer_table(d: pd.DataFrame, B: int, rng: np.random.Generator) -> pd.DataFrame:
    d = d.assign(buyers=pd.cut(d.n_wallets_other, BUYER_EDGES, labels=BUYER_BINS), hour=d.created_ts // 3600)
    rows = []
    for creators, part in (("all", d), ("new", d[d.is_new_creator == 1]), ("known", d[d.is_new_creator == 0])):
        for buyers, g in part.groupby("buyers", observed=True):
            y = g.label.to_numpy()
            if y.min() == y.max():  # PR-AUC needs both classes
                continue
            bs = paired_bootstrap(y, g.score_ref.to_numpy(), g.score.to_numpy(), g.hour.to_numpy(), B, rng)
            rows.append({"creators": creators, "buyers": buyers, "n": len(g), "positive_rate": y.mean(),
                         "pr_auc": bs["ap_new"], "pr_auc_ref": bs["ap_base"], "diff": bs["delta"],
                         "ci_low": bs["ci_low"], "ci_high": bs["ci_high"]})
    return pd.DataFrame(rows)


def token_table(d: pd.DataFrame) -> pd.DataFrame:
    wrong = d[d.error]
    table = pd.concat([wrong[wrong.label == 0].nlargest(N_TOKENS, "score"),
                       wrong[wrong.label == 1].nsmallest(N_TOKENS, "score")])
    table["created_utc"] = pd.to_datetime(table.created_ts, unit="s")
    return table[["mint", "created_utc", "outcome", "score", "score_ref", "is_new_creator", "mayhem", *FEATURES]]


def analyse(model: str, ref: str, tag: str, split: str, checkpoints: list[int], B: int,
            unlock: bool = False) -> dict[str, pd.DataFrame]:
    ctx = Context(split, None, unlock)
    rng = np.random.default_rng(0)
    parts = {"outcomes": [], "buyers": [], "tokens": []}
    for t in checkpoints:
        d = load_rows(model, ref, tag, t, ctx)
        for name, table in (("outcomes", outcome_table(d)), ("buyers", buyer_table(d, B, rng)),
                            ("tokens", token_table(d))):
            table.insert(0, "t", t)
            parts[name].append(table)
    tables = {name: pd.concat(p, ignore_index=True) for name, p in parts.items()}
    for name, table in tables.items():
        table.to_csv(EXPERIMENTS / f"errors_{model}_vs_{ref}_{tag}_{name}.csv", index=False)
    return tables


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--model", required=True, help="model name as in experiments/preds/, e.g. xgb_graph")
    ap.add_argument("--ref", default="gbt_baseline", help="reference model")
    ap.add_argument("--split", choices=["test", "final"], default="test", help="development or final test set")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--unlock-test", action="store_true", help="allow the final test set (from 22 Dec only)")
    a = ap.parse_args()
    tables = analyse(a.model, a.ref, a.tag, a.split, a.checkpoints, a.B, a.unlock_test)
    for name in ("outcomes", "buyers"):
        print(f"\n{name}\n{tables[name].round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
