"""The demo must show the scores of the stream scorer for every token, and must not change them."""
from collections import Counter
import json
import re

import numpy as np
import pandas as pd
import pytest

from scripts import live_dashboard, replay_demo as demo
from src import stream
from tests.test_stream import day, with_clock  # noqa: F401  (day is a fixture)

COLS = ["g_cr_deg", "g_snp_n", "g_late_n"]
SECOND = "SecondTokenAddress"
THRESHOLDS = {0: 0.4, 30: 0.5, 60: 0.5, 300: 0.5}


class Model:
    """The creator adds 0.4 to the score, each wallet of the first 2 s 0.01 and each later one 0.02."""

    def predict_proba(self, x):
        s = 0.4 * x.g_cr_deg.notna().to_numpy() + 0.01 * x.g_snp_n.to_numpy() + 0.02 * x.g_late_n.to_numpy()
        return np.column_stack((1 - s, s))


@pytest.fixture
def replay(day):  # noqa: F811
    """Scores and dashboard rows. The day's first token is traded by its creator and three wallets, then graduates.

    A second token is created 10 s later."""
    folder, start = day[2:]
    events = with_clock(folder, start)
    first = next(e for e in events if e["type"] == "create")
    mint, created, creator = first["mint"], first["ts"], first["creator"]
    events = [e for e in events if e["ts"] <= created + 300 and (e["type"] == "create" or e.get("mint") != mint)]
    new = [{"type": "trade", "mint": mint, "slot": 0, "wallet": w, "ts": created + offset, "is_buy": True, "sol": 1.0,
            "real_sol": 1.0} for w, offset in ((creator, 0), ("w0", 0), ("w1", 2), ("w2", 20))]
    second = first | {"mint": SECOND, "ts": created + 10}
    for e in (*new, second, new[1] | {"mint": SECOND, "ts": created + 12},
              {"type": "graduate", "mint": mint, "ts": created + 45}):
        events.insert(next(i for i, x in enumerate(events) if x["type"] == "clock" and x["ts"] == e["ts"]), e)
    models = {t: [{"model": Model(), "cols": COLS, "seed": 0}] for t in stream.CHECKPOINTS}
    rows = []
    batches = [events[i:i + 40] for i in range(0, len(events), 40)]
    plain = stream.StreamScorer(folder, models)
    names = {mint: {"symbol": "ONE", "title": "Token one"}}
    panel = demo.PanelScorer(folder, models, THRESHOLDS, start, names, mint, rows.extend)
    docs = [d for b in batches for d in plain.process(b)]
    assert [d for b in batches for d in panel.process(b)] == docs
    due = Counter({e["mint"]: sum(e["ts"] + t <= created + 300 for t in stream.CHECKPOINTS)
                   for e in events if e["type"] == "create"})
    return docs, rows, first, due


def test_every_token_is_listed_with_its_stream_score(replay):
    docs, rows, first, due = replay
    assert Counter(r["mint"] for r in rows) == +due
    scores = {(d["mint"], d["checkpoint"]): d["score"] for d in docs}
    scored = {(r["mint"], r["checkpoint"]): r for r in rows if r["risk_graph"] is not None}
    assert scored.keys() == scores.keys()
    for key, row in scored.items():
        assert row["risk_graph"] == 1 - scores[key]
        assert row["survives"] == (scores[key] >= THRESHOLDS[key[1]])
        assert row["risks"][-1] == {"checkpoint": key[1], "risk": row["risk_graph"], "survives": row["survives"]}
    assert all(r["followed"] == (r["mint"] == first["mint"]) for r in rows)
    json.dumps(rows, allow_nan=False)


def test_rows_of_the_followed_token(replay):
    _, rows, first, _ = replay
    rows = [r for r in rows if r["followed"]]
    assert [r["checkpoint"] for r in rows] == list(stream.CHECKPOINTS)
    assert [r["risk_graph"] for r in rows] == [pytest.approx(0.59), pytest.approx(0.56), None, None]
    assert [r["survives"] for r in rows] == [True, False, None, None]
    assert [r["closed_reason"] for r in rows][2:] == ["Graduated", "Graduated"]
    assert [[p["checkpoint"] for p in r["risks"]] for r in rows] == [[0], [0, 30], [0, 30], [0, 30]]
    assert rows[0]["created"] == str(pd.Timestamp(first["ts"], unit="s"))
    assert (rows[0]["symbol"], rows[0]["title"]) == ("ONE", "Token one")


def test_other_tokens_appear_by_address(replay):
    _, rows, _, _ = replay
    assert {(r["symbol"], r["title"]) for r in rows if r["mint"] == SECOND} == {("SecondToke…", "SecondToke…")}


def test_change_in_risk_leaves_out_one_wallet(replay):
    _, rows, first, _ = replay
    creator = first["creator"]
    other = {r["checkpoint"]: [w["delta_risk_pp"] for w in r["wallets"]] for r in rows if r["mint"] == SECOND}
    assert other == {0: [pytest.approx(-40)], 30: [None, None], 60: [None, None]}     # survives only at 0 s
    rows = [r for r in rows if r["followed"]]
    change = [{w["wallet"]: w["delta_risk_pp"] for w in r["wallets"]} for r in rows]
    assert change[0] == pytest.approx({creator: -40, "w0": -1})
    assert change[1] == pytest.approx({creator: -40, "w0": -1, "w1": -1, "w2": -2})
    assert change[2] == change[3] == dict.fromkeys((creator, "w0", "w1", "w2"))
    assert [w["wallet"] for w in rows[1]["wallets"]] == [creator, "w2", "w0", "w1"]     # largest change first
    assert [w["offset"] for w in rows[1]["wallets"]] == [0, 20, 0, 2]


def test_dashboard_reads_only_fields_of_the_rows(replay):
    _, rows, _, _ = replay
    pattern, feed, wallets, dashboard = live_dashboard.live_objects()
    assert [r["id"] for r in dashboard["references"]] == [feed["id"], wallets["id"]]
    assert pattern["attributes"]["title"] == live_dashboard.INDEX
    for panel in (feed, wallets):
        spec = json.loads(panel["attributes"]["visState"])["params"]["spec"]
        assert set(re.findall(r"_source\.(\w+)", spec)) <= rows[0].keys()
