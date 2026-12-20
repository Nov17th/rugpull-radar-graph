"""History counts for ambiguous tokens (drained in hour 1 AND graduated within 24 h).

Default columns drop such a token from good and bad outcomes, *_ambgood columns count it as good. Neither may
use the future: before the token is known to be ambiguous (greatest(drain_ts, outcome_ts)) it counts like any
other token, and a correction only removes an event that is still in the 5-day window.
"""
import random

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import src.features.baseline_features as bf
from src.config import LABEL_HORIZON_S, LOOKBACK_S as L

C0 = 1_787_000_000
COLS = ["cr_prev_grad", "cr_prev_drain", "cr_prev_surv", "cr_prev_grad_ambgood", "cr_prev_surv_ambgood"]


def _tok(mint, created, drained=False, grad_after=None, survived=False, excluded=False, creator="c"):
    grad_ts = created + grad_after if grad_after is not None else None
    grad_24h = grad_after is not None and grad_after <= LABEL_HORIZON_S
    drain_ts = created + 3600 if drained else None
    label = int(grad_24h or (survived and not drained))
    outcome = grad_ts if grad_24h else drain_ts if drained else created + LABEL_HORIZON_S
    return dict(mint=mint, creator=creator, token_name=f"n{mint}", symbol=mint, created_ts=created, slot=1,
                tx_index=0, graduated_ts=grad_ts, grad_5s=False, exclude=excluded, drain_ts=drain_ts,
                outcome_ts=outcome, label=label)


def _history(tmp_path, monkeypatch, past, queries):
    rows = past + [_tok(f"q{i}", t, creator="c") for i, t in enumerate(queries)]
    out = tmp_path / "out"
    out.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), out / "tokens.parquet")
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "creates.parquet")
    monkeypatch.setattr(bf, "PROC", tmp_path)
    monkeypatch.setattr(bf, "OUT", out)
    con = duckdb.connect()
    bf._history_tables(con)
    got = {r[0]: tuple(int(v) for v in r[1:])
           for r in con.execute(f"SELECT mint, {', '.join(COLS)} FROM h_cr").fetchall()}
    return [got[f"q{i}"] for i in range(len(queries))]


def test_graduation_before_drain_is_certain(tmp_path, monkeypatch):
    # X graduates at +400 s, its drain is certain only at +3600: until then it is an ordinary graduation.
    x = _tok("X", C0, drained=True, grad_after=400)
    queries = [C0 + 400, C0 + 401, C0 + 3600, C0 + 3601,
               C0 + 400 + L, C0 + 401 + L, C0 + 3600 + L, C0 + 3601 + L]
    #            grad drain surv | grad_ambgood surv_ambgood
    assert _history(tmp_path, monkeypatch, [x], queries) == [
        (0, 0, 0, 0, 0),   # graduation in the same second: not yet known
        (1, 0, 1, 1, 1),   # graduation known, drain not yet
        (1, 0, 1, 1, 1),
        (0, 0, 0, 1, 1),   # drain certain -> ambiguous: dropped / counted as good
        (0, 0, 0, 1, 1),   # graduation still in the 5-day window
        (0, 0, 0, 0, 0),   # graduation left the window, drain still in: no negative counts
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0),
    ]


def test_drained_tokens_that_are_not_ambiguous_keep_their_outcome(tmp_path, monkeypatch):
    late = _tok("late", C0, drained=True, grad_after=25 * 3600)   # graduates after 24 h: label 0, not ambiguous
    plain = _tok("plain", C0 + 10, drained=True)
    q = C0 + 26 * 3600
    assert _history(tmp_path, monkeypatch, [late, plain], [q]) == [(1, 2, 0, 1, 0)]


def _reference(past, t):
    """Definition from docs/CONVENTIONS.md, one token at a time."""
    g = d = s = g2 = s2 = 0
    for k in past:
        if k["exclude"]:
            continue
        seen = lambda ts: ts is not None and t - L <= ts < t   # noqa: E731
        amb = k["drain_ts"] is not None and k["label"] == 1
        known = amb and max(k["drain_ts"], k["outcome_ts"]) < t
        gi = seen(k["graduated_ts"])
        si = k["label"] == 1 and seen(k["outcome_ts"])
        di = seen(k["drain_ts"])
        g += gi and not known
        s += si and not known
        d += di and not known
        g2 += gi
        s2 += si
    return g, d, s, g2, s2


def test_matches_reference_on_random_tokens(tmp_path, monkeypatch):
    rnd = random.Random(7)
    past = []
    for i in range(300):
        created = C0 + rnd.randrange(0, 12 * 86_400)
        drained = rnd.random() < 0.5
        grad = rnd.choice([None, None, rnd.randrange(6, 3600), rnd.randrange(3600, 86_400),
                           rnd.randrange(86_401, 2 * 86_400)])
        past.append(_tok(f"p{i}", created, drained, grad, survived=rnd.random() < 0.3,
                         excluded=rnd.random() < 0.1))
    # query times right at and around event and window-exit seconds
    edges = []
    for k in rnd.sample(past, 60):
        for ts in (k["graduated_ts"], k["drain_ts"], k["outcome_ts"]):
            if ts is not None:
                edges += [ts + o for o in (0, 1)] + [ts + L + o for o in (0, 1)]
    queries = sorted(set(edges + [C0 + rnd.randrange(0, 20 * 86_400) for _ in range(200)]))
    got = _history(tmp_path, monkeypatch, past, queries)
    want = [_reference(past, t) for t in queries]
    bad = [(t, g, w) for t, g, w in zip(queries, got, want) if g != w]
    assert not bad, bad[:5]
    assert any(w[0] != w[3] for w in want)   # the test does hit ambiguous tokens
