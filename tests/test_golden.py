"""Golden set: event decoding, chain label rule, lazy graduation search, stratified sampling and scoring."""
import struct

import numpy as np
import pandas as pd
import pytest

from src.golden import chain, evidence, sample, score

MINT, USER, CREATOR = "M" * 32, "U" * 32, "C" * 32


def pk(s: str) -> bytes:
    return chain.b58decode(s).rjust(32, b"\0")[-32:]


def trade_event(sol: float, is_buy: bool, real_sol: float, user: str = USER) -> bytes:
    body = (pk(MINT) + struct.pack("<QQ", int(sol * 1e9), 10) + bytes([is_buy]) + pk(user)
            + struct.pack("<qQQQQ", 1_700_000_000, int((30 + real_sol) * 1e9), 1, int(real_sol * 1e9), 2))
    return chain._disc("TradeEvent") + body


def test_base58_roundtrip():
    for raw in (b"\0\0abc", bytes(range(32)), b"\xff" * 32):
        assert chain.b58decode(chain.b58encode(raw)) == raw


def test_decode_trade_event_and_tx():
    data = chain.EVENT_IX_TAG + trade_event(0.5, True, 2.5)
    tx = {"slot": 7, "blockTime": 100,
          "transaction": {"message": {"accountKeys": ["payer", chain.PUMP]}},
          "meta": {"err": None, "logMessages": [],
                   "innerInstructions": [{"index": 0, "instructions": [
                       {"programIdIndex": 1, "data": chain.b58encode(data)},
                       {"programIdIndex": 0, "data": chain.b58encode(data)}]}]}}  # not the Pump program: ignored
    row = chain.summarize_tx(tx)
    assert row["payer"] == "payer" and not row["err"] and len(row["events"]) == 1
    ev = row["events"][0]
    assert ev["ev"] == "trade" and ev["is_buy"] and ev["sol"] == pytest.approx(0.5)
    assert ev["real_sol"] == pytest.approx(2.5) and ev["vsol"] == pytest.approx(32.5)
    assert chain.decode_event(b"\0" * 8 + b"x" * 200) is None


def test_spread_visits_every_index_once():
    for n in (0, 1, 2, 7, 64, 100):
        order = evidence.spread(n)
        assert sorted(order) == list(range(n))
    assert evidence.spread(9)[:3] == [0, 8, 4]


def t(bt, real, user=USER, sol=0.1, buy=True):
    return {"bt": bt, "user": user, "real_sol": real, "sol": sol, "is_buy": buy}


def test_chain_label_rule():
    c = 1000
    drained = [t(c, 5.0, CREATOR), t(c + 100, 10.0), t(c + 3000, 0.05)]
    r = evidence.chain_label(drained, c, CREATOR, None)
    assert r["drained_1h"] and r["label"] == 0
    assert evidence.chain_label(drained, c, CREATOR, c + 86_400)["label"] == 1  # graduation wins
    late = [t(c + 4000 + i, 1.0, f"w{i % 3}") for i in range(5)]
    ok = [t(c, 1.0, CREATOR)] + late
    assert evidence.chain_label(ok, c, CREATOR, None)["label"] == 1
    assert evidence.chain_label(ok[:-1], c, CREATOR, None)["label"] == 0  # 4 late trades
    dust = [t(c, 0.05, CREATOR)] + [dict(x, real_sol=0.05) for x in late]
    assert evidence.chain_label(dust, c, CREATOR, None)["label"] == 0  # below the 0.1 SOL floor
    creator_only = [t(c, 1.0, CREATOR)] + [dict(x, user=CREATOR) for x in late]
    assert evidence.chain_label(creator_only, c, CREATOR, None)["label"] == 0


class FakeToken:
    def __init__(self, kinds):
        self.kinds, self.calls = kinds, 0
        self.ok = [{"bt": i} for i in range(len(kinds))]

    def kind(self, i):
        self.calls += 1
        return self.kinds[i]


def test_find_graduation_binary_search():
    kinds = ["curve"] * 300 + [None] * 3 + ["post"] * 200
    tok = FakeToken(kinds)
    g, note = evidence.find_graduation(tok)
    assert g == 303 and note == "" and tok.calls < 40
    assert evidence.find_graduation(FakeToken(["curve"] * 50 + [None] * 5))[0] is None
    assert evidence.find_graduation(FakeToken([]))[0] is None
    assert evidence.find_graduation(FakeToken([None]))[1] == ""  # creation only: no trade, no graduation
    assert evidence.find_graduation(FakeToken([None] * 60))[1] != ""


def frame(n0=1000, n1=80, near_share=0.1, seed=1):
    rng = np.random.default_rng(seed)
    n = n0 + n1
    return pd.DataFrame({"mint": [f"m{i:05d}" for i in range(n)], "label": [0] * n0 + [1] * n1,
                         "near": rng.random(n) < near_share})


def test_draw_strata_weights_and_determinism():
    df = frame()
    smp, strata = sample.draw(df, n_per_class=40, near_share=0.3, seed=7)
    again, _ = sample.draw(df, n_per_class=40, near_share=0.3, seed=7)
    pd.testing.assert_frame_equal(smp, again)
    assert smp.mint.is_unique and len(smp) == strata.n_h.sum()
    assert (strata.N_h.sum()) == len(df)
    for s in strata.itertuples():
        part = smp[smp.stratum == s.stratum]
        assert len(part) == s.n_h == min(s.N_h, 12 if s.near else 28)
        assert np.allclose(part.weight, s.N_h / s.n_h)
    # weights add back to the frame size
    assert smp.weight.sum() == pytest.approx(len(df))
    assert list(smp.gid) == [f"G{i + 1:03d}" for i in range(len(smp))]
    assert smp.stratum.iloc[:20].nunique() > 1  # gids are shuffled across strata


def test_weighted_rate_bounds():
    df = pd.DataFrame({"gid": range(100), "stratum": ["a"] * 50 + ["b"] * 50, "N_h": [900] * 50 + [100] * 50})
    none = pd.Series(False, index=df.index)
    r = score.weighted_rate(df, none)
    assert r["rate"] == 0
    ub = score.cp_upper(0, 50, 0.025)
    assert r["upper"] == pytest.approx(ub) and ub == pytest.approx(1 - 0.025 ** (1 / 50))
    bad = none.copy()
    bad[50:55] = True  # 10% errors in the small stratum only
    r = score.weighted_rate(df, bad)
    assert r["rate"] == pytest.approx(0.1 * 100 / 1000)
    unsure = none.copy()
    unsure[0] = True
    r2 = score.weighted_rate(df, bad, unsure)
    assert r2["rate"] == pytest.approx(r["rate"]) and r2["upper"] > r["upper"]


def test_cohen_kappa():
    a = pd.Series(["dead", "survived", "dead", "unclear"])
    assert score.cohen_kappa(a, a) == 1.0
    b = pd.Series(["survived", "dead", "survived", "dead"])
    assert score.cohen_kappa(a, b) < 0


def test_bonding_curve_pda_matches_chain():
    # pairs read from Pump trade transactions of the development test set
    assert chain.bonding_curve("4VyMAxNFTUzYnWpyHvMKDVTXqivy87S3DMnE1diXpump") == \
        "DXq5koXPdMZPUt97gLcyNJSaBq7QkDU37kRZUTyT6Tdb"
    assert chain.bonding_curve("GHbk78ueLt2hkx8vTJSJn4J1iYG8ZEWbW9o7cFcpump") == \
        "86VNT23iCKtXbGXTjANYeE2jWQSEpoJtpKGASDoxRjME"
    assert not chain.on_curve(chain.b58decode("DXq5koXPdMZPUt97gLcyNJSaBq7QkDU37kRZUTyT6Tdb"))


def test_dedup_merges_identical_trades_in_one_transaction():
    a = {"user": "w1", "is_buy": True, "sol": 0.5, "real_sol": 1.0}
    rows = [a, dict(a, real_sol=1.5), dict(a, sol=0.6), dict(a, is_buy=False), dict(a, user="w2")]
    out = evidence.dedup(rows)
    assert len(out) == 4 and out[0]["real_sol"] == 1.0  # first copy kept


def test_signatures_seek_past_window_end(monkeypatch):
    rpc = chain.RPC(cache_dir=None)
    asked = []
    monkeypatch.setattr(rpc, "signature_at", lambda ts: asked.append(ts) or "SIG")
    page = [{"signature": "s2", "slot": 2, "blockTime": 1_000 + 86_400 + 10, "err": None},  # after the end: dropped
            {"signature": "s1", "slot": 1, "blockTime": 1_000 + 86_399, "err": None},
            {"signature": "s0", "slot": 0, "blockTime": 999, "err": None}]
    monkeypatch.setattr(rpc, "call", lambda method, params: page)
    sigs, complete = rpc.signatures("addr", 1_000, 1_000 + 86_400)
    assert asked == [1_000 + 86_400 + chain.SLOT_TOL_S]
    assert [s["sig"] for s in sigs] == ["s1"] and complete


def test_sample_joins_split_label_file(tmp_path):
    import duckdb
    tok = pd.DataFrame({"mint": ["a", "b"], "created_ts": [1, 2], "exclude": [False, False]})
    lab = pd.DataFrame({"mint": ["a", "b"], "label": [0, 1]})
    tok.to_parquet(tmp_path / "tokens.parquet")
    lab.to_parquet(tmp_path / "labels_final.parquet")
    con = duckdb.connect()
    src = sample.token_source(con, tmp_path / "tokens.parquet", None)
    assert con.execute(f"SELECT sum(label) FROM {src}").fetchone()[0] == 1
    lab.to_parquet(tmp_path / "tokens.parquet")  # a table that still has its labels is read as is
    assert sample.token_source(con, tmp_path / "tokens.parquet", None).startswith("'")
    (tmp_path / "labels_final.parquet").unlink()
    tok.to_parquet(tmp_path / "tokens.parquet")
    with pytest.raises(ValueError):
        sample.token_source(con, tmp_path / "tokens.parquet", None)


def _sheets(out, v1, v2):
    for k, v in ((1, v1), (2, v2)):
        pd.DataFrame({"gid": ["G001", "G002", "G003"], "mint": ["a", "b", "c"], "verdict": v,
                      "confidence": ["3", "2", "1"], "reason": [f"r{k}{i}" for i in range(3)]}).to_csv(
            out / f"reviewer_{k}.csv", index=False)


def test_adjudication_shows_both_reviewers(tmp_path):
    _sheets(tmp_path, ["survived", "dead", "dead"], ["survived", "survived", "dead"])
    key = pd.DataFrame({"gid": ["G001", "G002", "G003"]})
    score.reviewers(tmp_path, key, write_adjudication=True)
    adj = pd.read_csv(tmp_path / "adjudication.csv", dtype=str)
    assert adj.gid.tolist() == ["G002"]
    assert adj.loc[0, ["verdict_1", "reason_1", "verdict_2", "reason_2"]].tolist() == ["dead", "r11", "survived", "r21"]
    assert adj.verdict.isna().all()


def test_handout_packs_cards_and_one_sheet_only(tmp_path):
    import zipfile
    from src.golden import handout
    (tmp_path / "cards").mkdir()
    (tmp_path / "cards" / "G001.md").write_text("card")
    for f in ("key.csv", "chain.csv", "reviewer_1.csv", "reviewer_2.csv"):
        (tmp_path / f).write_text("x")
    handout.pack(tmp_path / "r1.zip", tmp_path, "reviewer_1.csv")
    names = set(zipfile.ZipFile(tmp_path / "r1.zip").namelist())
    assert names == {"cards/G001.md", "reviewer_1.csv", "REVIEWER_GUIDE.md"}
