"""Why the gain of XGB-Graph over the GBT baseline changes from the development to the final test set.

Diagnosis after the final scoring: the reported models and their predictions are only read, never changed.
1. Gain on every creation day, for XGB-Graph and for the main model, with the mean number of neighbors in the
   token graph. A day with unusually few neighbors points to missing trades.
2. Gain on tokens in mayhem mode and on the others, whose shares differ between the two periods.
3. Both models refitted on 21-26 Sep (seed 0, parameters and number of iterations of the reported ones) and
   compared with the reported ones, trained on 15-20 Aug, on the tokens created 28 Sep - 6 Oct. If the refitted
   XGB-Graph has a gain, the neighbor features do carry information in September and what fails to transfer is the
   model trained in August.
Gain = PR-AUC(model) - PR-AUC(GBT baseline), with 95% intervals from the paired bootstrap over creation hours.

Needs the dev and final predictions of the three models, and the saved models of the baseline and XGB-Graph.

Example:
    PROC_OUT=final python scripts/explain_xgb_graph_final.py
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import preds  # noqa: E402
from src.config import FINAL, OUT, PROC  # noqa: E402
from src.evaluate import B_DEFAULT, Context, Ranked, load, paired_bootstrap  # noqa: E402
from src.models import gbt  # noqa: E402
from src.models.xgb_graph import graph_table  # noqa: E402

BASE, MODELS = "gbt_baseline", ["xgb_graph", "gbt_walletprop"]
FIT = ("2026-09-21", "2026-09-27")  # 27 Sep is left out: its labels settle during the test days
TEST = ("2026-09-28", "2026-10-07")


def gain(d: pd.DataFrame, base: str, model: str) -> str:
    b = paired_bootstrap(d.label, d[base], d[model], d.created_ts // 3600, B_DEFAULT, np.random.default_rng(0))
    return f"{b['delta']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]"


def reported_scores(tag: str, t: int) -> pd.DataFrame:
    """Evaluated tokens of the development or final test set with the mean score of every model."""
    ctx = Context("final" if tag == "final" else "test", None, True, PROC / tag)
    d = load(BASE, tag, t, ctx)[0].rename(columns={"score": BASE})
    for m in MODELS:
        d = d.merge(load(m, tag, t, ctx)[0][["mint", "score"]].rename(columns={"score": m}), on="mint")
    g = np.load(PROC / tag / f"token_graph_{t}s.npz", allow_pickle=True)
    neighbors = pd.DataFrame({"mint": g["mint"], "neighbors": np.bincount(g["dst"], minlength=len(g["mint"]))})
    d = d.merge(neighbors, on="mint")
    return d.assign(day=pd.to_datetime(d.created_ts, unit="s").dt.strftime("%m-%d"))


def within(d: pd.DataFrame, days: tuple[str, str]) -> pd.DataFrame:
    lo, hi = gbt.day_range(days)
    return d[(d.created_ts >= lo) & (d.created_ts < hi)]


def refit_scores(t: int, labels: pd.DataFrame) -> pd.DataFrame:
    """Tokens of TEST with the seed-0 score of the reported and of the refitted baseline and XGB-Graph."""
    stats = joblib.load(gbt.MODELS_DIR / "xgb_graph_dev" / f"{t}s_graph.joblib")
    full, _ = graph_table(t, {"score": FINAL["test"]}, use_labels=False, stats=stats)
    full = full.drop(columns="label", errors="ignore").merge(labels[["mint", "label"]], on="mint")
    fit, test = within(full, FIT), within(full, TEST)
    d = test[["mint", "created_ts", "label", "n_wallets_other"]]
    for m in (BASE, "xgb_graph"):
        saved = joblib.load(gbt.MODELS_DIR / f"{m}_dev" / f"{t}s_s0.joblib")
        new = gbt._refit(saved["model"], fit, fit.iloc[:0], saved["cols"], seed=0)
        d = d.assign(**{f"{m}_sep": new.predict_proba(test[saved["cols"]])[:, 1]})
        reported = preds.read(f"{m}_final", t)[["mint", "score_s0"]].rename(columns={"score_s0": f"{m}_aug"})
        d = d.merge(reported, on="mint")
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[30, 60, 300])
    a = ap.parse_args()
    days, mayhem, refit = {}, [], []
    for t in a.checkpoints:
        for tag in ("dev", "final"):
            d = reported_scores(tag, t)
            for day, g in d.groupby("day"):
                pr_auc = {m: Ranked(g.label.to_numpy(), g[m].to_numpy()).ap() for m in (BASE, *MODELS)}
                days[day, "neighbors", t] = g.neighbors.mean()
                for m in MODELS:
                    days[day, m, t] = pr_auc[m] - pr_auc[BASE]
            for mode, g in d.groupby("mayhem"):
                mayhem.append((t, tag, "mayhem" if mode else "other", len(g), f"{len(g) / len(d):.0%}",
                               *(gain(g, BASE, m) for m in MODELS)))
    print("\n1. Gain and mean number of neighbors by creation day")
    print(pd.Series(days).unstack([1, 2])[[*MODELS, "neighbors"]].round(3).to_string())
    print("\n2. Gain by mayhem mode")
    print(pd.DataFrame(mayhem, columns=["t", "set", "tokens", "n", "share", *MODELS]).to_string(index=False),
          flush=True)

    labels = pd.read_parquet(OUT / "labels_final.parquet")
    for t in a.checkpoints:
        d = refit_scores(t, labels)
        for tokens, g in (("all", d), ("30+ early buyers", d[d.n_wallets_other >= 30])):
            for trained in ("aug", "sep"):
                base, model = f"{BASE}_{trained}", f"xgb_graph_{trained}"
                refit.append((t, tokens, len(g), trained, *(Ranked(g.label.to_numpy(), g[m].to_numpy()).ap()
                                                            for m in (base, model)), gain(g, base, model)))
    print("\n3. Trained in August or refitted in September, tokens created 28 Sep - 6 Oct")
    print(pd.DataFrame(refit, columns=["t", "tokens", "n", "trained", BASE, "xgb_graph", "gain"])
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
