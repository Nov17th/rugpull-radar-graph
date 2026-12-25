"""Which neighbor features make XGB-Graph fall below the GBT baseline on the final test set.

Diagnosis after the final scoring: the reported models and their predictions are only read, never changed.
1. XGB-Graph trained again on the August train set with only one group of its neighbor features, and with every group
   but one (seed 0, parameters and number of iterations of the reported model). A group that causes the loss gives
   a negative gain on its own, and the gain improves when it is left out. The reported model is also scored with every
   neighbor feature mapped, rank by rank, to its distribution in the development test set: if this removes the loss,
   the values of the features have shifted and not their meaning.
2. For every neighbor feature, the probability that a surviving token has a higher value than a token that does not
   survive, among tokens with a similar baseline score (0.5 = the feature adds nothing to the baseline). A feature that
   moves from one side of 0.5 to the other has changed its meaning between August and the final period.
3. XGB-Graph trained without the features that change sides. They are chosen on the first week of the final set, so
   only the gain on the later days tells whether they are the cause.
Gain = PR-AUC(model) - PR-AUC(GBT baseline), with half the width of its 95% interval from the paired bootstrap over
creation hours.

Example:
    python scripts/explain_xgb_graph_shift.py
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FINAL, PROC, SPLITS  # noqa: E402
from src.evaluate import paired_bootstrap  # noqa: E402
from src.models import gbt, graph_common  # noqa: E402
from src.models.xgb_graph import graph_table  # noqa: E402

GROUPS = {
    "creator history": ["cr_prev_5d", "cr_prev_24h", "cr_prev_1h", "cr_gap_s", "cr_prev_grad", "cr_prev_drain",
                        "cr_prev_surv", "cr_prev_resolved", "cr_prev_drain_rate"],
    "name history": ["name_dup_24h", "sym_dup_24h", "nm_prev_grad", "nm_prev_drain", "nm_prev_surv"],
    "token settings": ["name_len", "sym_len", "uri_ipfs", "mayhem", "creator_ne_signer", "hour_utc"],
    "early trades": ["n_trades", "n_buys", "n_sells", "n_wallets", "n_wallets_other", "buy_sol", "sell_sol",
                     "real_sol_now", "real_sol_max", "real_sol_frac", "first_other_offset", "max_buy_sol",
                     "n_slot_other", "slot_other_sol"],
    "creator trades": ["cr_buy_sol", "cr_sell_sol", "cr_sold", "dev_buy_slot"],
}
AGGREGATES = ["nb1_mean", "nb2_mean", "nb1_max"]
COUNTS = ["nb_indeg", "nb_wdeg"]
WEEK_1, LATER = ("2026-09-21", "2026-09-28"), ("2026-09-28", "2026-10-07")
SCORE_BINS, SIDE = 50, 0.01  # a feature is on one side of 0.5 when it is at least SIDE away from it
B = 300


def load_tables(t: int) -> dict[str, pd.DataFrame]:
    """Tokens with own and neighbor features: August train set, development test set and the two parts of the final."""
    stats = joblib.load(gbt.MODELS_DIR / "xgb_graph_dev" / f"{t}s_graph.joblib")
    graph_common.OUT = PROC / "dev"
    dev, _ = graph_table(t, SPLITS, use_labels=False, stats=stats)
    graph_common.OUT = PROC / "final"
    final, _ = graph_table(t, {"score": FINAL["test"]}, use_labels=False, stats=stats)
    labels = pd.read_parquet(PROC / "final" / "labels_final.parquet", columns=["mint", "label"])
    final = final.drop(columns="label", errors="ignore").merge(labels, on="mint")
    return {**gbt.split(dev, {"train": SPLITS["train"], "dev test": SPLITS["test"]}),
            **gbt.split(final, {"21-27 Sep": WEEK_1, "28 Sep-6 Oct": LATER})}


def variants(neighbor: list[str]) -> dict[str, list[str]]:
    """Name -> neighbor features used by that model."""
    groups = {g: [f"{a}_{c}" for a in AGGREGATES for c in cols] for g, cols in GROUPS.items()} | {"counts": COUNTS}
    if sorted(sum(groups.values(), [])) != sorted(neighbor):
        sys.exit("GROUPS does not match the neighbor features of the saved model")
    return ({f"only {g}": cols for g, cols in groups.items()}
            | {f"without {g}": [c for c in neighbor if c not in cols] for g, cols in groups.items()}
            | {f"only {a}": [c for c in neighbor if c.startswith(a)] for a in AGGREGATES})


def gains(name: str, model, cols: list[str], tables: dict[str, pd.DataFrame]) -> dict:
    row = {"neighbor features": name, "n": sum(c.startswith("nb") for c in cols)}
    for period, d in tables.items():
        d = d.assign(model=model.predict_proba(d[cols])[:, 1])
        for tokens, g in (("all", d), ("30+", d[d.n_wallets_other >= 30])):
            b = paired_bootstrap(g.label, g.base, g.model, g.created_ts // 3600, B, np.random.default_rng(0))
            row[f"{period}, {tokens}"] = f"{b['delta']:+.3f} ±{(b['ci_high'] - b['ci_low']) / 2:.3f}"
    return row


def like_dev(tables: dict[str, pd.DataFrame], cols: list[str]) -> dict[str, pd.DataFrame]:
    """The same tokens, with each feature in cols replaced by the value of equal rank in the development test set."""
    dev = tables["dev test"]

    def mapped(d: pd.DataFrame) -> pd.DataFrame:
        values = {c: np.quantile(dev[c], d[c].rank(pct=True), method="nearest") for c in cols}
        return pd.concat([d.drop(columns=cols), pd.DataFrame(values, index=d.index)], axis=1)

    return {k: mapped(d) for k, d in tables.items()}


def side(d: pd.DataFrame, cols: list[str]) -> pd.Series:
    """P(value of a survivor > value of a non-survivor), ties count half, within bins of the baseline score."""
    d = d.assign(bin=(d.base.rank(method="first") * SCORE_BINS / (len(d) + 1)).astype(int))
    pos = d.label == 1
    n = d.groupby("bin").label.agg(["sum", "size"])
    ranks = d.groupby("bin")[cols].rank()
    wins = ranks[pos].sum() - (n["sum"] * (n["sum"] + 1) / 2).sum()
    return wins / (n["sum"] * (n["size"] - n["sum"])).sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[60, 30])
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    for t in a.checkpoints:
        base, full = (joblib.load(gbt.MODELS_DIR / f"{m}_dev" / f"{t}s_s0.joblib")
                      for m in ("gbt_baseline", "xgb_graph"))
        tables = load_tables(t)
        train = tables.pop("train")
        tables = {k: d.assign(base=base["model"].predict_proba(d[base["cols"]])[:, 1])
                  for k, d in tables.items()}
        neighbor = [c for c in full["cols"] if c.startswith("nb")]
        own = [c for c in full["cols"] if c not in neighbor]

        def refit(cols: list[str]):
            return gbt._refit(full["model"], train, train.iloc[:0], cols, seed=0)

        rows = [gains("all (reported)", full["model"], full["cols"], tables),
                gains("all, distributed as in dev", full["model"], full["cols"], like_dev(tables, neighbor))]
        for name, cols in variants(neighbor).items():
            print(f"[{t}s] training: {name}", flush=True)
            rows.append(gains(name, refit(own + cols), own + cols, tables))

        s = pd.DataFrame({k: side(d, neighbor) for k, d in tables.items()})
        moved = s[((s["dev test"] - 0.5) * (s["21-27 Sep"] - 0.5) < 0)
                  & ((s[["dev test", "21-27 Sep"]] - 0.5).abs() >= SIDE).all(axis=1)].index
        kept = own + [c for c in neighbor if c not in moved]
        rows.append(gains("without those that change sides", refit(kept), kept, tables))

        print(f"\n[{t}s] 1 and 3. Gain over the GBT baseline, all models trained on 15-20 Aug")
        print(pd.DataFrame(rows).to_string(index=False))
        s["mean, dev test"] = tables["dev test"][neighbor].mean()
        s["mean, final"] = pd.concat([tables["21-27 Sep"], tables["28 Sep-6 Oct"]])[neighbor].mean()
        s.index = [f"* {c}" if c in moved else c for c in s.index]
        side_change = (s["28 Sep-6 Oct"] - s["dev test"]).abs().sort_values(ascending=False)
        mean_change = (s["mean, final"] - s["mean, dev test"]).abs().sort_values(ascending=False)
        print(f"\n[{t}s] 2. Meaning of the features ({len(moved)} change sides, marked *); means are standardized")
        print("The 20 whose meaning moves most")
        print(s.loc[side_change.index[:20]].round(3).to_string())
        print("The 10 whose mean moves most")
        print(s.loc[mean_change.index[:10]].round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
