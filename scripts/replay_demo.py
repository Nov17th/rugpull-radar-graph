"""Replay the first five minutes of a demo token through the stream scorer and show every result in Kibana as it comes.

The scores are those of scripts/replay_stream.py: Kafka, Spark, src/stream.py, main model. Every token created in
these minutes is listed on the dashboard of scripts/live_dashboard.py with its risk, and with the prediction from the
threshold chosen on validation as in src/eval.py. For each token the dashboard also has the wallets that have traded
so far with their trust and distrust scores. The change in risk when a wallet is left out of the graph features takes
one more score per wallet, so only the demo token and the tokens predicted to survive have it. Token names are free
text, some of it offensive, so all tokens but the demo tokens appear under the start of their address.

Prepare the day of the token with scripts/build_stream_inputs.py.

Example (Kafka, Elasticsearch and Kibana from the two files in demo/):
    PROC_OUT=dev python -m scripts.replay_demo --install
    PROC_OUT=dev python -m scripts.replay_demo --token POOPINS --model gbt_walletprop_check_dev --speed 5
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.build_tv5_report_cases import without_each_wallet
from scripts.live_dashboard import INDEX, MAPPING, install
from scripts.replay_stream import elastic, now_ms, store, stream_scores
from src import preds
from src.config import CHECKPOINTS, EXPERIMENTS, OUT
from src.eval import best_threshold
from src.graph import propagate
from src.models.gbt import MODELS_DIR
from src.stream import HOUR_S, History, StreamScorer

CASES = EXPERIMENTS / "tv5_kibana_report_cases.json"
LEAD_S = 5                  # start this long before the token is created
STATE = ["g_cr_bad", "g_cr_good", "g_cr_deg", "g_cr_n_seed", "g_cr_drain_24h"]


class PanelScorer(StreamScorer):
    """Stream scorer that starts at second `first` and stores one dashboard row per token and checkpoint.

    thresholds: checkpoint -> lowest score at which a token is predicted to survive.
    names: mint -> symbol and title, for the tokens that are not shown by their address.
    followed: the token on which the wallet panel opens."""

    def __init__(self, folder: Path, models: dict, thresholds: dict[int, float], first: int, names: dict[str, dict],
                 followed: str, write):
        super().__init__(folder, models)
        self.history = History(pd.read_parquet(folder / "history.parquet"), first)
        self.thresholds, self.names, self.followed, self.write = thresholds, names, followed, write
        self.risks, self.shown = defaultdict(list), []

    def _checkpoints(self, clock: dict) -> list[dict]:
        due = self.due.get(clock["ts"], ())
        ready = super()._checkpoints(clock)
        rows = {(r["mint"], r["checkpoint"]): r for r in ready}
        self.shown += [(token, t, dict(token.wallets), token.graduated, rows.get((token.mint, t))) for token, t in due]
        return ready

    def _score(self, ready: list[dict]) -> list[dict]:
        docs = super()._score(ready)
        if self.shown:
            scores = {(d["mint"], d["checkpoint"]): d["score"] for d in docs}
            lists = [[token.creator, *(w for w in traders if w != token.creator)]
                     for token, _, traders, _, _ in self.shown]
            states = self.wallet_states(lists, [shown[0].created_ts for shown in self.shown])
            self.write([self.panel_row(*shown, scores.get((shown[0].mint, shown[1])), wallets, state)
                        for shown, wallets, state in zip(self.shown, lists, states)])
            self.shown = []
        return docs

    def wallet_states(self, lists: list[list[str]], created: list[int]) -> list[np.ndarray]:
        """STATE of the wallets of each token, one table per hour as in StreamScorer.table.

        As the creator of a token without trades, a wallet shows its own statistics."""
        hours = (np.array(created) - self.wallets.start) // HOUR_S
        states = [None] * len(lists)
        for hour in np.unique(hours):
            at = np.flatnonzero(hours == hour)
            wallets = [w for i in at for w in lists[i]]
            table = self.wallets.features(wallets, [{}] * len(wallets), int(hour))[STATE].to_numpy()
            for i, part in zip(at, np.split(table, np.cumsum([len(lists[i]) for i in at])[:-1])):
                states[i] = part
        return states

    def change_in_risk(self, t: int, row: dict, offsets: np.ndarray, state: np.ndarray, score: float) -> list[float]:
        """Change in risk (percentage points) due to each wallet, creator first."""
        inputs = self.table([row])
        columns = [c for c in inputs if c.startswith("g_")]
        state = (state[:, :2], *state[:, 2:].astype(int).T)
        without = without_each_wallet(propagate, 0, np.arange(1, len(offsets) + 1), offsets, state, columns)
        table = pd.concat([inputs] * len(without), ignore_index=True)
        table[columns] = without.to_numpy(float)
        scores = np.mean([m["model"].predict_proba(table[m["cols"]])[:, 1] for m in self.models[t]], axis=0)
        return (100 * (scores - score)).tolist()

    def panel_row(self, token, t: int, traders: dict, graduated: bool, row: dict | None, score: float | None,
                  wallets: list[str], state: np.ndarray) -> dict:
        offsets = np.array([traders[w] for w in wallets[1:]], dtype=np.int64)
        followed, result = token.mint == self.followed, {}
        if row:
            result = {"checkpoint": t, "risk": 1 - score, "survives": bool(score >= self.thresholds[t])}
            self.risks[token.mint].append(result)
        change = [None] * len(wallets)
        if row and (followed or result["survives"]):
            change = self.change_in_risk(t, row, offsets, state, score)
        rows = [{"wallet": w, "role": "Creator" if i == 0 else "Trade ≤2s" if o <= 2 else "Trade >2s",
                 "offset": int(o), "bad": float(state[i, 0]), "trust": float(state[i, 1]),
                 "delta_risk_pp": change[i]} for i, (w, o) in enumerate(zip(wallets, [0, *offsets]))]
        rows[1:] = sorted(rows[1:], key=lambda r: (-abs(r["delta_risk_pp"] or 0), r["offset"], r["wallet"]))
        name = self.names.get(token.mint, dict.fromkeys(("symbol", "title"), f"{token.mint[:10]}…"))
        return {**name, "mint": token.mint, "order": 0, "followed": followed, "checkpoint": t,
                "created": str(pd.Timestamp(token.created_ts, unit="s")), "risk_graph": result.get("risk"),
                "survives": result.get("survives"), "risk_threshold": 1 - self.thresholds[t],
                "risks": list(self.risks[token.mint]), "closed_reason": "Graduated" if graduated else "Drained",
                "stored_ms": now_ms(), "wallets": [{**r, "position": i} for i, r in enumerate(rows)]}


def survival_thresholds(model: str) -> dict[int, float]:
    thresholds = {}
    for t in CHECKPOINTS:
        table = preds.read(model, t)
        val = table[table.split == "val"]
        thresholds[t] = best_threshold(val.label.to_numpy(int), val[preds.score_cols(val)].mean(axis=1).to_numpy())
    return thresholds


def main() -> None:
    cases = {row["symbol"]: row for row in json.loads(CASES.read_text(encoding="utf-8"))["cases"]}
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--install", action="store_true", help="create the live index and dashboard, then stop")
    ap.add_argument("--token", choices=cases, default="POOPINS")
    ap.add_argument("--model", default="gbt_walletprop_check_dev", help="folder in experiments/models/")
    ap.add_argument("--speed", type=float, default=5, help="how many times faster than real time")
    ap.add_argument("--trigger", type=float, default=1, help="seconds between two micro-batches")
    ap.add_argument("--kafka", default="127.0.0.1:19094")
    ap.add_argument("--elastic", default="http://127.0.0.1:19200")
    ap.add_argument("--kibana", default="http://127.0.0.1:15601")
    args = ap.parse_args()
    if args.install:
        elastic(args.elastic, "DELETE", f"/{INDEX}?ignore_unavailable=true")
        elastic(args.elastic, "PUT", f"/{INDEX}", json.dumps({"mappings": MAPPING}))
        install(args.kibana)
        return
    case = cases[args.token]
    args.day = case["created"][:10]
    created, day = int(pd.Timestamp(case["created"]).timestamp()), OUT / f"stream_{args.day}"
    first, last = created - LEAD_S, created + CHECKPOINTS[-1]
    models = {t: [joblib.load(p) for p in sorted((MODELS_DIR / args.model).glob(f"{t}s_s*.joblib"))]
              for t in CHECKPOINTS}
    if not all(models.values()):
        ap.exit(1, f"No saved models in {MODELS_DIR / args.model}: train them with src.models.gbt.\n")
    # The lists start empty with every replay
    elastic(args.elastic, "POST", f"/{INDEX}/_delete_by_query?refresh=true&conflicts=proceed",
            json.dumps({"query": {"match_all": {}}}))
    followed = []

    def write(rows: list[dict]) -> None:
        store(args.elastic, INDEX, rows)
        followed.extend(r for r in rows if r["followed"])

    with TemporaryDirectory() as folder:
        args.folder = Path(folder)
        pq.write_table(pq.read_table(day / "events.parquet", filters=[("ts", ">=", first), ("ts", "<=", last)]),
                       args.folder / "events.parquet")
        names = {row["mint"]: {k: row[k] for k in ("symbol", "title")} for row in cases.values()}
        scorer = PanelScorer(day, models, survival_thresholds(args.model), first, names, case["mint"], write)
        scores, _, _ = stream_scores(scorer, args, first, last)
    print(f"{len(scores):,} scores for {scores.mint.nunique():,} tokens; {args.token} on the dashboard:")
    for row in followed:
        risk = "not scored" if row["risk_graph"] is None else (
            f"risk {row['risk_graph']:.1%}, predicted {'' if row['survives'] else 'not '}to survive")
        print(f"  {row['checkpoint']:>3} s  {risk}, {len(row['wallets'])} wallets")


if __name__ == "__main__":
    main()
