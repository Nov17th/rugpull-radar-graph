"""Build the offline demo page: pick a token, see its wallet graph and the scores of two models.

Reads the prediction files of both models (experiments/preds/), the feature tables of data/processed/<PROC_OUT>/
and a tokens file, and writes one HTML file that needs no network and no server. Only the development test set
is shown; thresholds come from validation, as in src/evaluate.py. The page holds data and scores, so it is not
committed.

The tokens file is JSON: {"tokens": [...]}, one item per token with
  mint, name, symbol, created_ts, label, outcome (graduated | survived | drained | dead);
  wallets: id, role (creator | sniper | late), first_offset_s, buy_sol, sold, deg (tokens touched in the previous
    7 days), n_good, n_bad, good, bad (shares of deg with a known outcome), hub;
  past: earlier tokens of these wallets: id, status (good | bad | unknown, as known when the token was created),
    created_ts, wallets;
  base_feats (optional): {"<t>": {feature: value}}, refreshed from the feature tables.

Example:
    PROC_OUT=dev python -m demo.build --tokens demo/tokens.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import preds
from src.config import CHECKPOINTS, OUT
from src.eval import DAY_S, best_threshold
from src.lock import require_unlock

HERE = Path(__file__).parent


def model_scores(name: str, t: int) -> tuple[pd.DataFrame, float]:
    """(development test rows with mean score, daily percentile and correctness; validation threshold)."""
    d = preds.read(name, t)
    if d is None:
        raise SystemExit(f"no prediction file {preds.path(name, t)}")
    d["s"] = d[preds.score_cols(d)].mean(axis=1)
    val, test = d[d.split == "val"], d[d.split == "test"].copy()
    thr = float(best_threshold(val.label.to_numpy().astype(int), val.s.to_numpy()))
    require_unlock(test.created_ts.min(), test.created_ts.max() + 1, False, "the demo")
    test["pct"] = 100 * test.groupby(test.created_ts // DAY_S).s.rank(pct=True)
    test["ok"] = (test.s >= thr) == (test.label == 1)
    return test.set_index("mint"), thr


def build(tokens: list[dict], main: str, second: str) -> dict:
    """Put the scores of both models into the token items; return the page data."""
    meta = {"thresholds": {"main": {}, "second": {}}, "pos_rate_test": {}, "agree": {}}
    hits = {x["mint"]: [] for x in tokens}
    for t in CHECKPOINTS:
        k = str(t)
        a, meta["thresholds"]["main"][k] = model_scores(main, t)
        b, meta["thresholds"]["second"][k] = model_scores(second, t)
        if set(a.index) != set(b.index):
            raise SystemExit(f"[{t}s] the two models were not scored on the same tokens")
        b = b.loc[a.index]
        meta["pos_rate_test"][k] = float(a.label.mean())
        meta["agree"][k] = {n: {"main": int((a.ok & ~b.ok & (a.label == y)).sum()),
                                "second": int((~a.ok & b.ok & (a.label == y)).sum())}
                            for n, y in (("alive", 1), ("dead", 0))}
        f = pd.read_parquet(OUT / f"features_{t}s.parquet").set_index("mint")
        for x in tokens:
            m = x["mint"]
            feats = x.setdefault("base_feats", {}).get(k, {})
            x["base_feats"][k] = {c: None if pd.isna(f.at[m, c]) else f.at[m, c].item() for c in feats if c in f}
            x.setdefault("pred", {})[k] = {"open": m in a.index}
            if m not in a.index:
                continue
            if int(a.at[m, "label"]) != x["label"]:
                raise SystemExit(f"{m}: the label in the tokens file differs from the prediction files")
            x["pred"][k] |= {"main": float(a.at[m, "s"]), "main_pct": float(a.at[m, "pct"]),
                             "second": float(b.at[m, "s"]), "second_pct": float(b.at[m, "pct"])}
            hits[m].append((bool(a.at[m, "ok"]), bool(b.at[m, "ok"])))
    for x in tokens:
        m, s = np.array(hits[x["mint"]] or [(0, 0)]).sum(axis=0)
        x["group"] = "main" if m > s else "second" if s > m else "tie"
    tokens.sort(key=lambda x: ("main", "second", "tie").index(x["group"]))
    return {"tokens": tokens, "meta": meta}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--main", default="gbt_walletprop_dev", help="result name of the first model")
    ap.add_argument("--second", default="xgb_graph_dev", help="result name of the second model")
    ap.add_argument("--names", nargs=2, default=["Trust/Distrust", "XGB-Graph"], help="model names on the page")
    ap.add_argument("--out", type=Path, default=HERE / "radar_demo.html")
    a = ap.parse_args()
    tokens = json.loads(a.tokens.read_text(encoding="utf-8"))["tokens"]
    keep = ("mint", "name", "symbol", "created_ts", "label", "outcome", "wallets", "past", "base_feats")
    data = build([{k: x[k] for k in keep if k in x} for x in tokens], a.main, a.second)
    html = (HERE / "template.html").read_text(encoding="utf-8")
    html = html.replace("Trust/Distrust", a.names[0]).replace("XGB-Graph", a.names[1])
    html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    a.out.write_text(html, encoding="utf-8")
    print(f"{a.out}: {len(data['tokens'])} tokens, {len(html) // 1024} KB")


if __name__ == "__main__":
    main()
