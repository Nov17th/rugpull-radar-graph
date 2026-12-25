"""The stream scorer must reproduce the batch features, and must not use events that arrive later."""
import json

import duckdb
import numpy as np
import pandas as pd
import pytest

import scripts.build_stream_inputs as inputs
import src.data.labels as labels
import src.features.baseline_features as bf
import src.graph.propagate as graph
from src import stream
from tests.conftest import END, START, T0

# Most tokens of the synthetic dataset are created on the first day. J comes on the second, after the outcome of
# an excluded token of its creator.
DAYS = {"2026-08-15": T0, "2026-08-16": T0 + stream.DAY_S}


@pytest.fixture(params=DAYS)
def day(data, monkeypatch, request):
    proc, out = data
    labels.build_tokens(START, END)
    monkeypatch.setattr(inputs, "OUT", out)
    monkeypatch.setattr(inputs, "TRADES_DIR", proc / "trades")
    monkeypatch.setattr(graph, "DATA", proc)
    folder = out / "day"
    folder.mkdir()
    con, tokens, start = duckdb.connect(), (out / "tokens.parquet").as_posix(), DAYS[request.param]
    inputs.write_events(con, tokens, start, folder / "events.parquet")
    inputs.write_history(con, tokens, start, folder / "history.parquet")
    inputs.write_wallets(con, tokens, start, folder)
    return proc, out, folder, start


def with_clock(folder, start: int) -> list[dict]:
    """Events followed by a clock event after each second, up to the last checkpoint of the day."""
    events = pd.read_parquet(folder / "events.parquet")
    assert events.ts.is_monotonic_increasing
    rows = {ts: part.to_dict("records") for ts, part in events.astype(object).where(events.notna(), None).groupby("ts")}
    end = start + stream.DAY_S + 300
    return [e for ts in range(start, end + 1) for e in [*rows.get(ts, []), {"type": "clock", "ts": ts, "sent_ms": 0.0}]]


def stream_tables(folder, events: list[dict], batch: int) -> dict[int, pd.DataFrame]:
    scorer, tables = stream.StreamScorer(folder, {}), {t: [] for t in stream.CHECKPOINTS}
    scorer._score = lambda ready: ready
    for i in range(0, len(events), batch):
        ready = scorer.process(events[i:i + batch])
        for t in tables:
            if rows := [r for r in ready if r["checkpoint"] == t]:
                tables[t].append(scorer.table(rows).assign(mint=[r["mint"] for r in rows]))
    assert not scorer.tokens and not scorer.due     # no state is left behind
    return {t: pd.concat(parts).set_index("mint").sort_index() for t, parts in tables.items()}


def test_stream_features_equal_batch_features(day):
    proc, out, folder, start = day
    bf.build_features(stream.CHECKPOINTS, bundle=True)
    graph.run("2026-08-15", END, [1], 0.5, 7, 1, inputs.HUB_MAX, stream.CHECKPOINTS, out / "tokens.parquet",
              proc / "trades", out, smoothing=inputs.SMOOTHING)
    tables = stream_tables(folder, with_clock(folder, start), 5_000)
    for t, table in tables.items():
        batch = pd.read_parquet(out / f"features_{t}s.parquet").merge(
            pd.read_parquet(out / f"graph_feats_{t}s_k1_mature_l2_exclude.parquet"), on="mint").set_index("mint")
        batch = batch[(batch.open_t == 1) & batch.created_ts.between(start, start + stream.DAY_S - 1)].sort_index()
        assert list(table.index) == list(batch.index)
        columns = [c for c in table if c not in ("exclude", "open_t", "real_sol_frac")]
        assert len(columns) == 78
        pd.testing.assert_frame_equal(table[columns].astype(float), batch[columns].astype(float), check_names=False)


def test_micro_batch_size_does_not_change_features(day):
    """A checkpoint in the middle of a micro-batch must not see the events that follow it in the batch."""
    folder, start = day[2:]
    small, large = (stream_tables(folder, with_clock(folder, start), n) for n in (7, 40_000))
    for t in stream.CHECKPOINTS:
        pd.testing.assert_frame_equal(small[t], large[t])


def test_scores_use_every_saved_model(day):
    class Model:
        def __init__(self, value):
            self.value = value

        def predict_proba(self, x):
            return np.column_stack((np.full(len(x), 1 - self.value), np.full(len(x), self.value)))

    models = {t: [{"model": Model(v), "cols": ["n_trades"], "seed": s} for s, v in enumerate((0.2, 0.4))]
              for t in stream.CHECKPOINTS}
    docs = stream.StreamScorer(day[2], models).process(with_clock(*day[2:]))
    assert len({(d["mint"], d["checkpoint"]) for d in docs}) == len(docs) > 0
    assert all(d["score"] == pytest.approx(0.3) and d["score_s1"] == 0.4 for d in docs)
    json.dumps(docs)                                                     # the documents go to Elasticsearch as JSON


def test_ambiguous_outcome_stops_counting_once_known():
    log = stream.OutcomeLog(pd.Series(["c", "c"]), pd.Series([10, 20]), np.array([15, np.inf]))
    assert [log.count("c", 0, last) for last in (9, 14, 15, 20)] == [0, 1, 0, 1]
    assert log.count("c", 11, 14) == log.count("other", 0, 20) == 0


def test_wallet_keeps_the_time_of_its_first_trade():
    token = stream.Token({"mint": "m", "creator": "c", "ts": 100, "slot": 1, "token_name": "a", "symbol": "a",
                          "uri": None, "mayhem": False, "signer": "c"})
    for ts in (101, 110):
        token.trade({"wallet": "w", "ts": ts, "slot": 2, "is_buy": True, "sol": 1.0, "real_sol": 1.0})
    assert token.wallets == {"w": 1}


def test_text_follows_duckdb():
    names = [" Dog ", "\u00a0CAT\u2005", "S\u0130K", "\u039f\u03a3", "a\tb ", "", None]
    batch = duckdb.connect().execute(
        "SELECT lower(trim(x)) FROM (SELECT unnest(?::VARCHAR[]) AS x)", [names]).fetchall()
    assert [stream.same_text(n) for n in names] == [r[0] for r in batch]


def test_final_period_is_refused(monkeypatch):
    monkeypatch.setattr("sys.argv", ["build_stream_inputs", "--day", "2026-09-21"])
    with pytest.raises(SystemExit):
        inputs.main()
