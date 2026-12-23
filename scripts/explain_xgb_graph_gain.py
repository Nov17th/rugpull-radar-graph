"""Where the gain of XGB-Graph over the GBT baseline comes from (development test set, seed 0).

Trains four more models per checkpoint, with the training code and the grid of the reported ones:
  check_base_nohist   GBT baseline without the creator-history features
  check_graph_nohist  XGB-Graph without the creator-history features
  check_graph_shuf    XGB-Graph with the neighbor features of another token created on the same day
  check_graph_count   GBT baseline with the two degree features of XGB-Graph and no other neighbor feature
and prints PR-AUC differences with 95% intervals from a bootstrap over creation hours. The intervals are not
adjusted for the number of groups.
1. Gain of XGB-Graph on tokens with 30 or more early buyers, for new and old creators, with and without the
   creator-history features. If new creators gain more because they have no history, the gap closes without them.
2. Shuffled neighbor features, by number of early buyers. If the gain comes from the neighbors, it is lost.
3. Neighbor counts, by number of early buyers. If the gain only reflects how active the wallets are, the counts
   are enough to get it.

Needs xgb_graph_dev and gbt_baseline_dev. A model whose predictions are in experiments/preds/ is not trained again.

Example:
    PROC_OUT=dev python scripts/explain_xgb_graph_gain.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import preds  # noqa: E402
from src.config import OUT, SPLITS  # noqa: E402
from src.error_analysis import BUYER_BINS, BUYER_EDGES  # noqa: E402
from src.evaluate import B_DEFAULT, DAY_S, Ranked  # noqa: E402
from src.models import gbt  # noqa: E402
from src.models.xgb_graph import graph_table  # noqa: E402

HISTORY = ("cr_prev_", "cr_gap_s")
COUNTS = ["nb_indeg", "nb_wdeg"]
CHECKS = ["base_nohist", "graph_nohist", "graph_shuf", "graph_count"]
FILES = {"base": "gbt_baseline_dev", "graph": "xgb_graph_dev", **{m: f"check_{m}" for m in CHECKS}}


def shuffle_within_day(full: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Give every token the columns `cols` of a random token created on the same day."""
    rng = np.random.default_rng(0)
    order = np.arange(len(full))
    for rows in full.groupby(full.created_ts // DAY_S).indices.values():
        order[rows] = rng.permutation(rows)
    return pd.concat([full.drop(columns=cols), full[cols].iloc[order].reset_index(drop=True)], axis=1)


def train_missing(t: int) -> None:
    missing = [m for m in CHECKS if not preds.path(FILES[m], t).exists()]
    if not missing:
        return
    full, _ = graph_table(t, SPLITS, use_labels=False)
    neighbor = [c for c in full if c.startswith("nb")]
    history = [c for c in full if c.startswith(HISTORY)]
    drop = {"base_nohist": neighbor + history, "graph_nohist": history, "graph_shuf": [],
            "graph_count": [c for c in neighbor if c not in COUNTS]}
    for m in missing:
        table = shuffle_within_day(full, neighbor) if m == "graph_shuf" else full
        gbt.fit_report(table, t, SPLITS, (0,), FILES[m], drop[m])
        print(f"[{t}s] trained {FILES[m]}", flush=True)


def dev_test_rows(t: int) -> pd.DataFrame:
    """Development test tokens with the seed-0 score of every model and the number of early buyers."""
    d = preds.read(FILES["base"], t)
    d = d.loc[d.split == "test", ["mint", "created_ts", "label", "is_new_creator"]]
    for m, name in FILES.items():
        d = d.merge(preds.read(name, t)[["mint", "score_s0"]].rename(columns={"score_s0": m}), on="mint")
    return d.merge(pd.read_parquet(OUT / f"features_{t}s.parquet", columns=["mint", "n_wallets_other"]), on="mint")


def pr_auc(d: pd.DataFrame, groups: dict[str, np.ndarray]) -> dict:
    """PR-AUC of every model in every group: on the data, then on B_DEFAULT samples of creation hours."""
    hours, hour = np.unique(d.created_ts // 3600, return_inverse=True)
    rng = np.random.default_rng(0)
    counts = [np.bincount(rng.integers(0, len(hours), len(hours)), minlength=len(hours))[hour]
              for _ in range(B_DEFAULT)]
    out = {}
    for g, mask in groups.items():
        for m in FILES:
            r = Ranked(d.label[mask].to_numpy(), d[m][mask].to_numpy())
            out[g, m] = np.array([r.ap()] + [r.ap(c[mask]) for c in counts])
    return out


def show(values: np.ndarray) -> str:
    low, high = np.percentile(values[1:], [2.5, 97.5])
    return f"{values[0]:+.3f} [{low:+.3f}, {high:+.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[30, 60, 300])
    a = ap.parse_args()
    creators, shuffled, counts = [], [], []
    for t in a.checkpoints:
        train_missing(t)
        d = dev_test_rows(t)
        buyers = pd.cut(d.n_wallets_other, BUYER_EDGES, labels=BUYER_BINS).to_numpy()
        many, new = buyers == BUYER_BINS[-1], (d.is_new_creator == 1).to_numpy()
        r = pr_auc(d, {"new": many & new, "old": many & ~new, **{b: buyers == b for b in BUYER_BINS}})

        gap = {}
        for history, suffix in (("with", ""), ("without", "_nohist")):
            gain = {g: r[g, "graph" + suffix] - r[g, "base" + suffix] for g in ("new", "old")}
            gap[history] = gain["new"] - gain["old"]
            creators.append((t, history, show(gain["new"]), show(gain["old"]), show(gap[history])))
        creators.append((t, "difference", "", "", show(gap["with"] - gap["without"])))
        for rows, m in ((shuffled, "graph_shuf"), (counts, "graph_count")):
            rows += [(t, b, (buyers == b).sum(), show(r[b, "graph"] - r[b, "base"]), show(r[b, m] - r[b, "base"]),
                      show(r[b, "graph"] - r[b, m])) for b in BUYER_BINS]

    for title, rows, cols in (
            ("1. Gain on tokens with 30+ early buyers, by creator history features", creators,
             ["t", "history", "new creators", "old creators", "new - old"]),
            ("2. Shuffled neighbor features", shuffled,
             ["t", "buyers", "n", "graph - base", "shuffled - base", "graph - shuffled"]),
            ("3. Neighbor counts only", counts,
             ["t", "buyers", "n", "graph - base", "counts - base", "graph - counts"])):
        print(f"\n{title}\n{pd.DataFrame(rows, columns=cols).to_string(index=False)}")


if __name__ == "__main__":
    main()
