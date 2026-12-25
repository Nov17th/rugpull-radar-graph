"""Main model on an event stream: creations, trades and graduations in, one score per open token and checkpoint out.

StreamScorer keeps the state of every token younger than 300 s and computes its features from the events received
so far. A clock event says that every event up to its second has arrived; the checkpoints that end in this second
are then scored. The features are those of src/features/baseline_features.py (default history columns) and
src/graph/propagate.py (k = 1), so a score must equal the batch score of the same model.

What a live system would also keep up to date is read from the folder written by scripts/build_stream_inputs.py:
- history.parquet: tokens created earlier, with the time each outcome became known. An outcome is counted only
  for tokens created after that time.
- wallets.parquet, wallet_counts.npy, wallet_hours.json: the wallet statistics of the main model at each hour.

Events are dictionaries; `type` is create, trade, graduate or clock.
"""
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

from src.config import CHECKPOINTS, LABEL_HORIZON_S, LOOKBACK_S, OPEN_MIN_FRAC
from src.graph.propagate import aggregate
from src.models.gbt import prepare

HOUR_S, DAY_S = 3_600, 86_400
SPACES = "".join(c for c in map(chr, range(0x3001)) if unicodedata.category(c) == "Zs")
# Columns of wallet_counts.npy: tokens linked to the wallet, those with a known outcome, how many of these were
# drained or survived, and tokens drained in the last 24 hours.
WALLET_COLS = ["degree", "n_seed", "bad", "good", "drain_24h"]


def same_text(value) -> str | None:
    """lower(trim(value)) as DuckDB computes it: any Unicode space is trimmed, each character is lowered alone."""
    return None if pd.isna(value) else "".join(c.lower()[0] for c in value.strip(SPACES))


class OutcomeLog:
    """Times of one kind of outcome, by creator or by name."""

    def __init__(self, keys: pd.Series, ts: pd.Series, void_ts: np.ndarray):
        codes, names = pd.factorize(keys, use_na_sentinel=False)
        order = np.lexsort((ts, codes))
        self.ts, self.void_ts = ts.to_numpy(np.int64)[order], void_ts[order]
        self.start = np.searchsorted(codes[order], np.arange(len(names) + 1))
        self.code = {None if pd.isna(k) else k: i for i, k in enumerate(names)}

    def count(self, key, first: int, last: int) -> int:
        """Outcomes dated first..last, without those that turned out to be ambiguous by `last`."""
        if (i := self.code.get(key)) is None:
            return 0
        a, b = self.start[i], self.start[i + 1]
        lo = a + self.ts[a:b].searchsorted(first)
        hi = a + self.ts[a:b].searchsorted(last, side="right")
        return int((self.void_ts[lo:hi] > last).sum())


class History:
    """Creator and name features of a new token. Outcomes come from the log, creations also from the stream."""

    def __init__(self, tokens: pd.DataFrame, start: int):
        tokens = tokens.assign(name=tokens.token_name.map(same_text), sym=tokens.symbol.map(same_text))
        self.created = {c: defaultdict(list) for c in ("creator", "name", "sym")}
        old = tokens[tokens.created_ts < start].sort_values(["created_ts", "slot", "tx_index"])
        for column, times in self.created.items():
            for key, ts in zip(old[column], old.created_ts):
                times[None if pd.isna(key) else key].append(ts)
        # A token drained in hour 1 that still survives is ambiguous: it stops counting once both facts are known.
        used = tokens[~tokens.exclude]
        ambiguous = used.drain_ts.notna() & used.label.eq(1)
        void = used[["drain_ts", "outcome_ts"]].max(axis=1).where(ambiguous, np.inf).to_numpy(float)
        known = {"grad": used.graduated_ts.notna() & ~used.grad_5s, "drain": used.drain_ts.notna(),
                 "surv": used.label.eq(1)}
        date = {"grad": used.graduated_ts, "drain": used.drain_ts, "surv": used.outcome_ts}
        self.outcomes = {(prefix, kind): OutcomeLog(used[key][known[kind]], date[kind][known[kind]], void[known[kind]])
                         for prefix, key in (("cr", "creator"), ("nm", "name")) for kind in known}
        clear = ~ambiguous
        drained = clear & used.drain_ts.notna() & used.label.eq(0)
        self.resolved, self.resolved_drain = (
            OutcomeLog(used.creator[rows], used.created_ts[rows], void[rows]) for rows in (clear, drained))

    def add(self, creator, name, sym, ts: int) -> int | None:
        """Record a creation; return the seconds since the creator's previous one, if within the look-back."""
        previous = self.created["creator"][creator]
        gap = ts - previous[-1] if previous and ts - previous[-1] <= LOOKBACK_S else None
        for column, key in (("creator", creator), ("name", name), ("sym", sym)):
            self.created[column][key].append(ts)
        return gap

    def _earlier(self, column: str, key, ts: int, window: int) -> int:
        times = self.created[column][key]
        return len(times) - bisect_left(times, ts - window) - 1

    def features(self, creator, name, sym, ts: int) -> dict:
        """Call at the end of second ts: tokens created in the same second count, their outcomes do not."""
        first, last = ts - LOOKBACK_S, ts - 1
        f = {f"cr_prev_{label}": self._earlier("creator", creator, ts, window)
             for label, window in (("5d", LOOKBACK_S), ("24h", DAY_S), ("1h", HOUR_S))}
        f |= {f"{column}_dup_24h": self._earlier(column, key, ts, DAY_S)
              for column, key in (("name", name), ("sym", sym))}
        f |= {f"{prefix}_prev_{kind}": log.count(creator if prefix == "cr" else name, first, last)
              for (prefix, kind), log in self.outcomes.items()}
        settled = ts - LABEL_HORIZON_S - 1
        f["cr_prev_resolved"] = self.resolved.count(creator, first, settled)
        f["cr_prev_drain_rate"] = (self.resolved_drain.count(creator, first, settled) / f["cr_prev_resolved"]
                                   if f["cr_prev_resolved"] else None)
        return f


class WalletTable:
    """Trust and distrust scores and counts of the wallets, one table per hour."""

    def __init__(self, folder: Path):
        info = json.loads((folder / "wallet_hours.json").read_text())
        self.start, self.smoothing, self.prior = info["start"], info["smoothing"], np.array(info["prior"])
        self.index = pd.Index(pd.read_parquet(folder / "wallets.parquet").wallet)
        self.index.get_indexer(self.index[:1])      # build the hash table before the stream starts
        self.counts = np.load(folder / "wallet_counts.npy", mmap_mode="r")

    def features(self, creators: list[str], traders: list[dict], hour: int) -> pd.DataFrame:
        """Graph features of tokens created in the given hour. traders: first trade offset of each wallet."""
        token = np.repeat(np.arange(len(traders)), [len(w) for w in traders])
        offset = np.array([o for w in traders for o in w.values()], dtype=np.int64)
        code, wallets = pd.factorize(np.array([*creators, *(x for w in traders for x in w)], dtype=object))
        row = self.index.get_indexer(wallets)
        counts = np.where((row >= 0)[:, None], self.counts[hour, np.maximum(row, 0)], 0).astype(np.int64)
        degree, n_seed, bad, good, drains = counts.T
        scores = ((np.column_stack((bad, good)) + self.smoothing * self.prior[hour])
                  / (n_seed + self.smoothing)[:, None])
        n = len(creators)
        return aggregate(np.arange(n), code[:n], token, code[n:], offset, scores, degree, n_seed, drains)


class Token:
    """Running totals of one token since its creation. SOL sums are kept in lamports."""

    def __init__(self, event: dict):
        self.mint, self.creator = event["mint"], event["creator"]
        self.created_ts, self.slot = event["ts"], event["slot"]
        self.name, self.sym = same_text(event["token_name"]), same_text(event["symbol"])
        uri = event["uri"]
        self.fixed = {                              # known at creation; the scorer adds the history features
            "name_len": None if event["token_name"] is None else len(event["token_name"]),
            "sym_len": None if event["symbol"] is None else len(event["symbol"]),
            "uri_ipfs": None if uri is None else int("ipfs" in uri.lower()),
            "mayhem": int(bool(event["mayhem"])), "creator_ne_signer": int(event["creator"] != event["signer"]),
            "hour_utc": self.created_ts % DAY_S // HOUR_S}
        self.graduated = False
        self.wallets = {}                           # wallet -> offset of its first trade
        self.slot_wallets = set()                   # other wallets buying in the creation slot
        self.n_buys = self.n_sells = self.buy = self.sell = 0
        self.cr_buy = self.cr_sell = self.cr_sold = self.dev_buy_slot = self.slot_other = 0
        self.curve = self.peak = 0.0
        self.first_other = self.max_buy = None

    def trade(self, event: dict) -> None:
        wallet, offset = event["wallet"], event["ts"] - self.created_ts
        lamports, own = round(event["sol"] * 1e9), event["wallet"] == self.creator
        self.wallets.setdefault(wallet, offset)
        self.curve = event["real_sol"]
        self.peak = max(self.peak, self.curve)
        if not own and self.first_other is None:
            self.first_other = offset
        if not event["is_buy"]:
            self.n_sells += 1
            self.sell += lamports
            if own:
                self.cr_sell += lamports
                self.cr_sold = 1
            return
        self.n_buys += 1
        self.buy += lamports
        self.max_buy = max(self.max_buy or 0, event["sol"])
        if own:
            self.cr_buy += lamports
            self.dev_buy_slot |= int(event["slot"] == self.slot)
        elif event["slot"] == self.slot:
            self.slot_wallets.add(wallet)
            self.slot_other += lamports

    def is_open(self) -> bool:
        return not self.graduated and (self.peak == 0 or self.curve > OPEN_MIN_FRAC * self.peak)

    def features(self) -> dict:
        return {**self.fixed, "n_trades": self.n_buys + self.n_sells,
                "n_buys": self.n_buys, "n_sells": self.n_sells, "n_wallets": len(self.wallets),
                "n_wallets_other": len(self.wallets) - (self.creator in self.wallets),
                "buy_sol": self.buy / 1e9, "sell_sol": self.sell / 1e9, "cr_buy_sol": self.cr_buy / 1e9,
                "cr_sell_sol": self.cr_sell / 1e9, "cr_sold": self.cr_sold, "real_sol_now": self.curve,
                "real_sol_max": self.peak, "first_other_offset": self.first_other, "max_buy_sol": self.max_buy,
                "n_slot_other": len(self.slot_wallets), "slot_other_sol": self.slot_other / 1e9,
                "dev_buy_slot": self.dev_buy_slot}


class StreamScorer:
    """models: checkpoint -> models saved by src.models.gbt, one per seed."""

    def __init__(self, folder: Path, models: dict[int, list[dict]]):
        self.models = models
        self.wallets = WalletTable(folder)
        self.history = History(pd.read_parquet(folder / "history.parquet"), self.wallets.start)
        self.tokens = {}                            # mint -> Token, until its last checkpoint
        self.due = defaultdict(list)                # second -> [(token, checkpoint)]
        self.clock = None                           # last second that is complete

    def process(self, events) -> list[dict]:
        """Read events in stream order; return a score for every checkpoint that ended among them."""
        ready = []
        for event in events:
            kind = event["type"]
            if kind == "trade":
                if token := self.tokens.get(event["mint"]):
                    token.trade(event)
            elif kind == "clock":
                ready += self._checkpoints(event)
            elif kind == "create":
                self._create(event)
            elif token := self.tokens.get(event["mint"]):       # graduate
                token.graduated = True
        return self._score(ready)

    def _create(self, event: dict) -> None:
        token = self.tokens[event["mint"]] = Token(event)
        token.fixed["cr_gap_s"] = self.history.add(token.creator, token.name, token.sym, token.created_ts)
        for t in CHECKPOINTS:
            self.due[event["ts"] + t].append((token, t))

    def _checkpoints(self, clock: dict) -> list[dict]:
        """Copy the features now: later events of the same batch must not change them."""
        ready, self.clock = [], clock["ts"]
        for token, t in self.due.pop(self.clock, ()):
            if t == CHECKPOINTS[0]:
                token.fixed |= self.history.features(token.creator, token.name, token.sym, token.created_ts)
            if token.is_open():
                ready.append({"mint": token.mint, "checkpoint": t, "sent_ms": clock["sent_ms"],
                              "created_ts": token.created_ts, "creator": token.creator,
                              "traders": dict(token.wallets), "features": token.features()})
            if t == CHECKPOINTS[-1]:
                del self.tokens[token.mint]
        return ready

    def table(self, rows: list[dict]) -> pd.DataFrame:
        """Model inputs of checkpoints, in the order of rows."""
        base = pd.DataFrame([r["features"] for r in rows]).astype(float).assign(exclude=False, open_t=1)
        hours = np.array([(r["created_ts"] - self.wallets.start) // HOUR_S for r in rows])
        graph = []
        for hour in np.unique(hours):
            at = np.flatnonzero(hours == hour)
            part = self.wallets.features([rows[i]["creator"] for i in at], [rows[i]["traders"] for i in at], hour)
            graph.append(part.set_axis(at))
        return prepare(base).join(pd.concat(graph))

    def _score(self, ready: list[dict]) -> list[dict]:
        docs = []
        for t in CHECKPOINTS:
            rows = [r for r in ready if r["checkpoint"] == t]
            if not rows:
                continue
            table = self.table(rows)
            scores = np.column_stack([m["model"].predict_proba(table[m["cols"]])[:, 1] for m in self.models[t]])
            docs += [{"mint": r["mint"], "checkpoint": t, "created_ts": r["created_ts"], "sent_ms": r["sent_ms"],
                      "score": float(s.mean()), **{f"score_s{m['seed']}": float(x) for m, x in zip(self.models[t], s)}}
                     for r, s in zip(rows, scores)]
        return docs
