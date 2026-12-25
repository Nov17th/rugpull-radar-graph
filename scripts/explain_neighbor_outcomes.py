"""What the outcomes of earlier tokens say about a new token, for two results of the final test set.

Diagnosis after the final scoring: the reported models and their predictions are only read, never changed.
1. The main model does not help tokens in mayhem mode. Here every token is ranked only by the share of good tokens
   among its neighbors with a known outcome (nbl_good_rate). The AUC is the chance that a survivor has a higher share
   than a non-survivor, ties count half. At 0.5, this share says nothing about the token. The comparison is repeated
   for tokens with 10-29 early traders, so that both kinds of token have a similar number of wallets.
2. The XGB-Graph with neighbor outcomes became worse at 30 s after its graph and its outcome rule were matched to the
   main model. Under the new rule, an outcome counts only when the neighbor is more than 24 h old. The model is
   refitted with and without this waiting time (seed 0, parameters and number of iterations of the reported model), on
   all training days and with one of them left out at a time, to see how much the result depends on the training days.
Gain = PR-AUC(model) - PR-AUC(GBT baseline), as in explain_xgb_graph_shift.py.

Example:
    python scripts/explain_neighbor_outcomes.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from explain_xgb_graph_shift import gains  # noqa: E402
from src.config import FINAL, PROC, SPLITS  # noqa: E402
from src.models import gbt, graph_common, label_feats  # noqa: E402
from src.models.xgb_graph import graph_table  # noqa: E402

MODEL = "xgb_graph_lbl_dev"
T_MAYHEM, T_WAIT = 60, 30
with_wait = label_feats.outcome_times


def without_wait(mints: np.ndarray) -> pd.DataFrame:
    """A graduation or a drain counts as soon as it is known, whatever the age of the neighbor."""
    times = with_wait(mints)
    return times.assign(known=times[["known", "good", "bad"]].min(axis=1))


def load_tables(t: int, outcome_times) -> dict[str, pd.DataFrame]:
    """Tokens of the train, development test and final test set with their own and neighbor features."""
    stats = joblib.load(gbt.MODELS_DIR / MODEL / f"{t}s_graph.joblib")
    label_feats.outcome_times = outcome_times  # the rule that graph_table applies below
    tables = {}
    for tag, splits in (("dev", SPLITS), ("final", {"score": FINAL["test"]})):
        graph_common.OUT = label_feats.OUT = PROC / tag
        tables[tag], _ = graph_table(t, splits, use_labels=True, stats=stats)
    labels = pd.read_parquet(PROC / "final" / "labels_final.parquet", columns=["mint", "label"])
    return {**gbt.split(tables["dev"], {"train": SPLITS["train"], "dev test": SPLITS["test"]}),
            **gbt.split(tables["final"].merge(labels, on="mint"), {"final": FINAL["test"]})}


def mayhem() -> None:
    rows = []
    for period, d in load_tables(T_MAYHEM, with_wait).items():
        d = d[d.nbl_good_rate.notna()]
        for tokens, g in (("all", d), ("10-29 early traders", d[d.n_wallets_other.between(10, 29)])):
            for mode, m in (("mayhem", g[g.mayhem == 1]), ("other", g[g.mayhem != 1])):
                rows.append((period, tokens, mode, len(m), m.label.mean(), roc_auc_score(m.label, m.nbl_good_rate)))
    print(f"\n[{T_MAYHEM}s] 1. Tokens ranked by the share of good tokens among the neighbors with a known outcome")
    print(pd.DataFrame(rows, columns=["set", "tokens", "mode", "n", "survival rate", "AUC"]).round(3)
          .to_string(index=False), flush=True)


def young_share(t: int, mints: pd.Series) -> float:
    """Share of the wallet links into these final tokens that come from a token created in the 24 h before h_i."""
    g = np.load(PROC / "final" / f"token_graph_{t}s.npz", allow_pickle=True)
    order = pd.Index(g["mint"])
    created = pd.read_parquet(PROC / "final" / "tokens.parquet", columns=["mint", "created_ts"])
    created = created.set_index("mint").created_ts.reindex(order).to_numpy()
    scored = np.zeros(len(order), dtype=bool)
    scored[order.get_indexer(mints)] = True
    src, dst, w = g["src"], g["dst"], g["w"]
    into = scored[dst]
    source, target, w = created[src[into]], created[dst[into]], w[into]
    return w[source >= target - target % 3600 - 86_400].sum() / w.sum()


def waiting_time() -> None:
    base, saved = (joblib.load(gbt.MODELS_DIR / m / f"{T_WAIT}s_s0.joblib") for m in ("gbt_baseline_dev", MODEL))
    rows, known = [], {}
    for rule, outcome_times in (("with", with_wait), ("without", without_wait)):
        tables = load_tables(T_WAIT, outcome_times)
        train = tables.pop("train")
        tables = {k: d.assign(base=base["model"].predict_proba(d[base["cols"]])[:, 1]) for k, d in tables.items()}
        final = tables["final"]
        known[rule] = (final.nbl_known_frac.fillna(0) * final.nb_wdeg).sum() / final.nb_wdeg.sum()
        day = pd.to_datetime(train.created_ts, unit="s").dt.strftime("%d %b")
        for left_out in ("none", *day.unique()):
            model = gbt._refit(saved["model"], train[day != left_out], train.iloc[:0], saved["cols"], seed=0)
            rows.append({"waiting time": rule, "day left out": left_out} | gains(rule, model, saved["cols"], tables))
    young = young_share(T_WAIT, final.mint)
    print(f"\n[{T_WAIT}s] 2. Links into the final tokens: {young:.1%} from a token of the previous 24 h; "
          f"known outcome {known['with']:.1%} with and {known['without']:.1%} without the waiting time")
    print(pd.DataFrame(rows).drop(columns=["neighbor features", "n"]).to_string(index=False))


def main() -> None:
    pd.set_option("display.width", 250)
    mayhem()
    waiting_time()


if __name__ == "__main__":
    main()
