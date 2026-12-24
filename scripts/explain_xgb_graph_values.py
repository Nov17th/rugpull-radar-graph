"""Which neighbor features have shifted between the development and the final test set, and how.

Follows scripts/explain_xgb_graph_shift.py, which maps all neighbor features of the reported XGB-Graph back to their
distribution in the development test set. No model is trained and the reported predictions are only read.
1. The reported model scored with only one group of neighbor features mapped back. The more the gain improves, the
   more of the loss comes from the shift of that group.
2. The same for one feature at a time (its three aggregates together).
3. The values of every feature among the direct neighbors of the train and the scored tokens, in the original units.
   The share of zeros of cr_prev_5d is the share of edges from a token whose creator had launched nothing in the
   previous 5 days.
Gain = PR-AUC(model) - PR-AUC(GBT baseline), as in explain_xgb_graph_shift.py.

Example:
    python scripts/explain_xgb_graph_values.py
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from explain_xgb_graph_shift import AGGREGATES, B, COUNTS, GROUPS, load_tables  # noqa: E402
from src.config import PROC  # noqa: E402
from src.evaluate import paired_bootstrap  # noqa: E402
from src.models import gbt  # noqa: E402

EDGES = 2_000_000  # random edges used to describe the neighbors


def gains(model, cols: list[str], tables: dict[str, pd.DataFrame], intervals: bool) -> dict:
    """Gain in every period, for all tokens and those with 30+ early buyers; as text with half of its 95% interval."""
    out = {}
    for period, d in tables.items():
        d = d[["label", "base", "created_ts", "n_wallets_other"]].assign(model=model.predict_proba(d[cols])[:, 1])
        for tokens, g in (("all", d), ("30+", d[d.n_wallets_other >= 30])):
            b = paired_bootstrap(g.label, g.base, g.model, g.created_ts // 3600, B if intervals else 0,
                                 np.random.default_rng(0))
            half = (b["ci_high"] - b["ci_low"]) / 2
            out[f"{period}, {tokens}"] = f"{b['delta']:+.3f} ±{half:.3f}" if intervals else b["delta"]
    return out


def with_dev_values(d: pd.DataFrame, dev: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Each feature replaced by the value of equal rank in the development test set (like_dev, but faster)."""
    out = {}
    for c in cols:
        reference = np.sort(dev[c].to_numpy())
        out[c] = reference[np.rint(d[c].rank(pct=True).to_numpy() * (len(reference) - 1)).astype(int)]
    return pd.DataFrame(out, index=d.index)


def neighbor_values(t: int, sets: dict[str, tuple[str, pd.Series]]) -> pd.DataFrame:
    """Share of missing and zero values, mean, median and 90% quantile of each feature over the edges into every set
    of tokens, given as name -> (dev or final, mints)."""
    out = {}
    for period, (tag, mints) in sets.items():
        g = np.load(PROC / tag / f"token_graph_{t}s.npz", allow_pickle=True)
        order = pd.Index(g["mint"])
        edges = np.flatnonzero(np.isin(g["dst"], order.get_indexer(mints)))
        edges = np.random.default_rng(0).choice(edges, min(EDGES, len(edges)), replace=False)
        x = pd.read_parquet(PROC / tag / f"features_{t}s.parquet").set_index("mint").reindex(order)
        x["real_sol_frac"] = x.real_sol_now / x.real_sol_max.where(x.real_sol_max > 0)
        x = x[sum(GROUPS.values(), [])].astype(float).iloc[g["src"][edges]]
        for name, v in (("missing", x.isna().mean()), ("zero", (x == 0).mean()), ("mean", x.mean()),
                        ("median", x.median()), ("90%", x.quantile(0.9))):
            out[name, period] = v
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[60, 30])
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    for t in a.checkpoints:
        base, full = (joblib.load(gbt.MODELS_DIR / f"{m}_dev" / f"{t}s_s0.joblib")
                      for m in ("gbt_baseline", "xgb_graph"))
        tables = load_tables(t)
        train = tables.pop("train").mint
        tables = {k: d.assign(base=base["model"].predict_proba(d[base["cols"]])[:, 1])
                  for k, d in tables.items()}
        model, cols = full["model"], full["cols"]
        neighbor = [c for c in cols if c.startswith("nb")]

        final = {k: d for k, d in tables.items() if k != "dev test"}
        back = {k: with_dev_values(d, tables["dev test"], neighbor) for k, d in final.items()}

        def mapped(names: list[str]) -> dict[str, pd.DataFrame]:
            return {k: d.drop(columns=names).join(back[k][names]) for k, d in final.items()}

        parts = ({g: [f"{a}_{c}" for a in AGGREGATES for c in names] for g, names in GROUPS.items()}
                 | {"counts": COUNTS} | {a: [c for c in neighbor if c.startswith(a)] for a in AGGREGATES}
                 | {"all neighbor features": neighbor})
        rows = {"none (reported)": gains(model, cols, final, intervals=True)}
        for name, names in parts.items():
            rows[name] = gains(model, cols, mapped(names), intervals=True)
        print(f"\n[{t}s] 1. Gain when these neighbor features are mapped back to the development test set")
        print(pd.DataFrame(rows).T.to_string(), flush=True)

        reported = pd.Series(gains(model, cols, final, intervals=False))
        single = {c: pd.Series(gains(model, cols, mapped([f"{a}_{c}" for a in AGGREGATES]), intervals=False)) - reported
                  for c in sum(GROUPS.values(), [])}
        single = pd.DataFrame(single).T
        print(f"\n[{t}s] 2. Change of the gain when one feature is mapped back, the 12 largest on average")
        print(single.loc[single.mean(axis=1).sort_values(ascending=False).index[:12]].round(4).to_string(), flush=True)

        values = neighbor_values(t, {"train": ("dev", train), "dev test": ("dev", tables["dev test"].mint),
                                     **{k: ("final", d.mint) for k, d in final.items()}})
        print(f"\n[{t}s] 3. Values among the direct neighbors of the train and the scored tokens")
        print(values.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
