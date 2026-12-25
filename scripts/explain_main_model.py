"""What the baseline relies on, and how the outcomes of older tokens change the prediction of the main model.

Diagnosis after the final scoring: the reported models and their predictions are only read, never changed.
1. PR-AUC of the baseline (seed 0) on the final test set at 30 s when the values of one feature are shuffled across the
   tokens. The larger the fall, the more the baseline relies on this feature.
2. Tokens of the final test set with at least MIN_SOL in the curve at 30 s and at least MIN_KNOWN neighbors with a known
   outcome, grouped by the share of these neighbors that survived. For every model, the share of tokens predicted to
   survive at the threshold chosen on validation.
3. The same scores for the two development tokens of the report.
4. Mean share of surviving neighbors at 60 s on the final test set, for tokens that survive and tokens that do not, in
   mayhem mode and outside it.
Neighbors come from the token graph (src/graph/token_graph.py). Their outcomes follow the rule of the main model
(known_split in src/models/label_feats.py), and every neighbor counts once.

Example:
    python scripts/explain_main_model.py --unlock-test
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROC  # noqa: E402
from src.evaluate import Context, load  # noqa: E402
from src.models import gbt, label_feats  # noqa: E402

MODELS = {"gbt_baseline": "GBT", "gbt_walletprop_shuffle": "outcomes shuffled", "gbt_walletprop": "main model"}
MIN_SOL, MIN_KNOWN = 15, 5
SHARES = {"at most 10%": (-0.01, 0.10), "10-25%": (0.10, 0.25), "25-50%": (0.25, 0.50), "above 50%": (0.50, 1.0)}
EXAMPLES = ("5ZKipKZy", "HRqJo5pm")


def shuffled_features(rows: pd.DataFrame) -> pd.Series:
    """PR-AUC of the seed-0 baseline on the final test set at 30 s, with one feature shuffled at a time."""
    saved = joblib.load(gbt.MODELS_DIR / "gbt_baseline_dev" / "30s_s0.joblib")
    x = gbt.load_table(30, out=PROC / "final").set_index("mint").loc[rows.mint, saved["cols"]].astype(float)
    rng = np.random.default_rng(0)

    def pr_auc() -> float:
        return average_precision_score(rows.label, saved["model"].predict_proba(x)[:, 1])
    out = {"none": pr_auc()}
    for c in saved["cols"]:
        values = x[c].copy()
        x[c] = rng.permutation(values.to_numpy())
        out[c] = pr_auc()
        x[c] = values
    return pd.Series(out).sort_values()


def neighbor_outcomes(tag: str, t: int) -> pd.DataFrame:
    """Neighbors of every token with a known outcome, and how many of them survived."""
    label_feats.OUT = PROC / tag
    g = np.load(PROC / tag / f"token_graph_{t}s.npz", allow_pickle=True)
    n = len(g["mint"])
    edges = sp.csr_matrix((np.ones(len(g["src"])), (g["dst"], g["src"])), shape=(n, n))
    kinds = label_feats.known_split(edges, g["mint"])
    good, bad, dead = (label_feats.rowsum(kinds[k]) for k in ("good", "bad", "dead"))
    return pd.DataFrame({"mint": g["mint"], "known": good + bad + dead, "good": good})


def predictions(tag: str, split: str, unlock: bool) -> pd.DataFrame:
    """Evaluated tokens at 30 s with the SOL in the curve, their neighbors and the decision of every model."""
    ctx = Context(split, None, unlock, PROC / tag)
    out = None
    for name, column in MODELS.items():
        d, threshold = load(name, tag, 30, ctx)
        d = d[["mint", "label"]].assign(**{column: d.score >= threshold})
        out = d if out is None else out.merge(d[["mint", column]], on="mint")
    curve = pd.read_parquet(PROC / tag / "features_30s.parquet", columns=["mint", "real_sol_now"])
    return out.merge(curve, on="mint").merge(neighbor_outcomes(tag, 30), on="mint")


def by_share(d: pd.DataFrame) -> pd.DataFrame:
    d = d[(d.real_sol_now >= MIN_SOL) & (d.known >= MIN_KNOWN)]
    share, rows = d.good / d.known, []
    for name, (low, high) in SHARES.items():
        g = d[(share > low) & (share <= high)]
        rows.append({"neighbors that survived": name, "tokens": len(g), "median SOL": g.real_sol_now.median(),
                     "survived": g.label.mean(), **{c: g[c].mean() for c in MODELS.values()}})
    return pd.DataFrame(rows)


def mayhem_neighbors(unlock: bool, t: int = 60) -> pd.DataFrame:
    ctx = Context("final", None, unlock, PROC / "final")
    d = load("gbt_baseline", "final", t, ctx)[0].merge(neighbor_outcomes("final", t), on="mint")  # scored tokens only
    d = d[d.known > 0]
    return d.assign(share=d.good / d.known).pivot_table(index="mayhem", columns="label", values="share")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--unlock-test", action="store_true", help="allow the final test set (from 22 Dec only)")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    final = predictions("final", "final", a.unlock_test)
    print("1. PR-AUC of the baseline at 30 s with one feature shuffled: the lowest five, and without shuffling")
    scores = shuffled_features(final)
    print(pd.concat([scores.head(5), scores[["none"]]]).round(3).to_string(), flush=True)
    print(f"\n2. Final test tokens with at least {MIN_SOL} SOL at 30 s and {MIN_KNOWN} neighbors with a known outcome")
    print(by_share(final).round(3).to_string(index=False), flush=True)
    dev = predictions("dev", "test", a.unlock_test)
    print("\n3. The two example tokens at 30 s")
    print(dev[dev.mint.str[:8].isin(EXAMPLES)].to_string(index=False), flush=True)
    print("\n4. Mean share of surviving neighbors at 60 s, by mayhem mode (rows) and label (columns)")
    print(mayhem_neighbors(a.unlock_test).round(3).to_string())


if __name__ == "__main__":
    main()
