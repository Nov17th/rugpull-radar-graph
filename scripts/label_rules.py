"""Does the gain of the main model depend on the survival rule?

The models and their scores stay as they are. Only the label of the development test tokens changes: a token that does
not graduate needs a given number of late trades and of late wallets, and every token may need a minimum peak of the
curve. For each rule, the script prints
1. the weighted share of the survivors of this rule that the blind review rejects. This part needs key.csv,
   reviewer_1.csv, reviewer_2.csv and adjudication.csv in data/golden/dev/ (docs/GOLDEN_SET.md) and is skipped without
   them;
2. the gain in PR-AUC over the baseline at every checkpoint, with its 95% interval from the paired block bootstrap.

Example:
    python scripts/label_rules.py
"""
import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CHECKPOINTS, LATE_MIN_TRADES, LATE_MIN_WALLETS, PROC, SURV_MIN_SOL  # noqa: E402
from src.evaluate import B_DEFAULT, Context, load, paired_bootstrap  # noqa: E402
from src.golden.sample import GOLDEN  # noqa: E402
from src.golden.score import reviewers  # noqa: E402

BASE, MODEL = "gbt_baseline", "gbt_walletprop"
RULE_COLS = ["mint", "grad_24h", "drained_1h", "n_late_trades", "n_late_wallets", "max_real_sol_24h"]


class Rule(NamedTuple):
    trades: int
    wallets: int
    min_sol: float = SURV_MIN_SOL
    graduates_too: bool = False  # whether min_sol also applies to tokens that graduate

    def label(self, d: pd.DataFrame) -> pd.Series:
        money = d.max_real_sol_24h.fillna(0) >= self.min_sol
        active = (d.n_late_trades.fillna(0) >= self.trades) & (d.n_late_wallets.fillna(0) >= self.wallets)
        graduated = d.grad_24h.astype(bool) & (money | (not self.graduates_too))
        return (graduated | (~d.drained_1h.astype(bool) & active & money)).astype(int)


LABEL = Rule(LATE_MIN_TRADES, LATE_MIN_WALLETS)
RULES = {
    "3 trades, 2 wallets": Rule(3, 2),
    f"{LATE_MIN_TRADES} trades, {LATE_MIN_WALLETS} wallets (label)": LABEL,
    "10 trades, 5 wallets": Rule(10, 5),
    "20 trades, 10 wallets": Rule(20, 10),
    "20 trades, 10 wallets, 5 SOL": Rule(20, 10, 5, graduates_too=True),
}


def gains(checkpoints: list[int], B: int) -> pd.DataFrame:
    tokens = pd.read_parquet(PROC / "dev" / "tokens.parquet", columns=[*RULE_COLS, "label"])
    ctx = Context("test", None, False, PROC / "dev")
    out = {}
    for t in checkpoints:
        d, base = (load(m, "dev", t, ctx)[0] for m in (MODEL, BASE))
        d = d[["mint", "created_ts", "score"]].merge(base[["mint", "score"]], on="mint", suffixes=("", "_base"))
        d = d.merge(tokens, on="mint")
        for name, rule in RULES.items():
            y = rule.label(d)
            if rule == LABEL and (y != d.label).any():
                raise ValueError("the rule in this script does not reproduce the label of tokens.parquet")
            b = paired_bootstrap(y, d.score_base, d.score, d.created_ts // 3600, B, np.random.default_rng(0))
            out[name, f"{t}s"] = f"{b['delta']:+.4f} [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]"
        print(f"[{t}s] done", flush=True)
    return pd.Series(out).unstack(sort=False)


def rejected_shares(folder: Path) -> pd.Series:
    """Weighted share of the survivors of each rule that the review judges dead; unclear tokens are left out."""
    key = pd.read_csv(folder / "key.csv")
    verdict = reviewers(folder, key, write_adjudication=False)[1].reset_index(drop=True)
    key = key.assign(dead=verdict == "dead")[verdict.isin(["survived", "dead"])]
    weight = key.N_h / key.groupby("stratum").mint.transform("size")  # the clear tokens stand for their whole stratum
    out = {}
    for name, rule in RULES.items():
        kept = rule.label(key) == 1
        out[name] = weight[kept & key.dead].sum() / weight[kept].sum()
    return pd.Series(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    folder = GOLDEN / "dev"
    if all((folder / f).exists() for f in ("key.csv", "reviewer_1.csv", "reviewer_2.csv", "adjudication.csv")):
        print("Share of the survivors that the review rejects")
        print(rejected_shares(folder).map("{:.0%}".format).to_string() + "\n", flush=True)
    else:
        print(f"no review files in {folder}: the shares of rejected survivors are skipped\n")
    table = gains(a.checkpoints, a.B)
    print("\nGain in PR-AUC of the main model over the baseline on the development test set")
    print(table.to_string())


if __name__ == "__main__":
    main()
