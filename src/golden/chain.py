"""Read Pump.fun activity straight from a Solana RPC node, independently of the Hugging Face tables.

Only the standard JSON-RPC methods are used (getSignaturesForAddress, getTransaction, getBlockTime, getBlock), so
any mainnet RPC with full history works. Set SOLANA_RPC_URL to use your own endpoint (keep keys out of the repo);
GOLDEN_RPS caps the request rate (default 1 per second: the public endpoint
answers 429 to faster getTransaction calls).

Events are decoded from the Anchor self-CPI event instructions (and from "Program data:" logs, older programs):
  Pump bonding curve (6EF8...): CreateEvent, TradeEvent, CompleteEvent
  PumpSwap AMM (pAMM...)      : BuyEvent, SellEvent (pool reserves after the swap)
Every decoded transaction is cached as one JSON line, so an interrupted run resumes without new requests.
"""
import base64
import hashlib
import http.client
import json
import os
import struct
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
PUMP_AMM = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"
LAMPORTS = 1e9
EVENT_IX_TAG = bytes.fromhex("e445a52e51cb9a1d")  # Anchor emit_cpi prefix
SLOT_TOL_S = 30  # slot_at finds a block within this many seconds of the target time


def _disc(name: str) -> bytes:
    return hashlib.sha256(f"event:{name}".encode()).digest()[:8]


EVENTS = {_disc(n): n for n in ("CreateEvent", "TradeEvent", "CompleteEvent", "BuyEvent", "SellEvent")}

# ---------------------------------------------------------------- base58

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_IDX = {c: i for i, c in enumerate(_B58)}


def b58decode(s: str) -> bytes:
    n = 0
    for ch in s:
        n = n * 58 + _B58_IDX[ch]
    body = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    return b"\0" * (len(s) - len(s.lstrip("1"))) + body


def b58encode(b: bytes) -> str:
    n, out = int.from_bytes(b, "big"), ""
    while n:
        n, r = divmod(n, 58)
        out = _B58[r] + out
    return "1" * (len(b) - len(b.lstrip(b"\0"))) + out

# ---------------------------------------------------------------- program-derived addresses

_P = 2 ** 255 - 19
_D = -121665 * pow(121666, _P - 2, _P) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def on_curve(b: bytes) -> bool:
    """True when 32 bytes decompress to an ed25519 point (a PDA must not)."""
    y = int.from_bytes(b, "little") & ((1 << 255) - 1)
    if y >= _P:
        return False
    u, v = (y * y - 1) % _P, (_D * y * y + 1) % _P
    x2 = u * pow(v, _P - 2, _P) % _P
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P:
        x = x * _SQRT_M1 % _P
    return (x * x - x2) % _P == 0


def find_pda(seeds: list[bytes], program: str) -> str:
    prog = b58decode(program)
    for bump in range(255, -1, -1):
        h = hashlib.sha256(b"".join(seeds) + bytes([bump]) + prog + b"ProgramDerivedAddress").digest()
        if not on_curve(h):
            return b58encode(h)
    raise ValueError("no PDA")


def bonding_curve(mint: str) -> str:
    """Pump bonding-curve account of a mint: it only trades until graduation, so its history stays small."""
    return find_pda([b"bonding-curve", b58decode(mint)], PUMP)

# ---------------------------------------------------------------- event decoding


def _pk(p: bytes, o: int) -> str:
    return b58encode(p[o:o + 32])


def _borsh_str(p: bytes, o: int) -> tuple[str, int]:
    n = struct.unpack_from("<I", p, o)[0]
    return p[o + 4:o + 4 + n].decode("utf-8", "replace"), o + 4 + n


def decode_event(data: bytes) -> dict | None:
    """Decode one event payload (8-byte discriminator + body). Unknown events -> None."""
    name = EVENTS.get(data[:8])
    p = data[8:]
    try:
        if name == "TradeEvent":
            sol, tok = struct.unpack_from("<QQ", p, 32)
            ts, vs, vt, rs, rt = struct.unpack_from("<qQQQQ", p, 81)
            return {"ev": "trade", "mint": _pk(p, 0), "sol": sol / LAMPORTS, "is_buy": bool(p[48]),
                    "user": _pk(p, 49), "ts": ts, "vsol": vs / LAMPORTS, "real_sol": rs / LAMPORTS, "real_tok": rt}
        if name == "CompleteEvent":
            return {"ev": "complete", "user": _pk(p, 0), "mint": _pk(p, 32), "ts": struct.unpack_from("<q", p, 96)[0]}
        if name == "CreateEvent":
            _, o = _borsh_str(p, 0)
            _, o = _borsh_str(p, o)
            _, o = _borsh_str(p, o)
            return {"ev": "create", "mint": _pk(p, o), "user": _pk(p, o + 64), "creator": _pk(p, o + 96)}
        if name in ("BuyEvent", "SellEvent"):
            ts, base, _, _, _, pool_base, pool_quote = struct.unpack_from("<q6Q", p, 0)
            return {"ev": "amm_buy" if name == "BuyEvent" else "amm_sell", "ts": ts,
                    "pool_base": pool_base, "pool_quote_sol": pool_quote / LAMPORTS}
    except (struct.error, IndexError, KeyError):
        return None
    return None


def summarize_tx(tx: dict) -> dict:
    """Keep what the golden set needs from a getTransaction result (json encoding)."""
    msg, meta = tx["transaction"]["message"], tx["meta"] or {}
    loaded = meta.get("loadedAddresses") or {}
    keys = msg["accountKeys"] + loaded.get("writable", []) + loaded.get("readonly", [])
    events = []
    for group in meta.get("innerInstructions") or []:
        for ins in group["instructions"]:
            raw = b58decode(ins["data"])
            if raw[:8] == EVENT_IX_TAG and keys[ins["programIdIndex"]] in (PUMP, PUMP_AMM):
                if (ev := decode_event(raw[8:])) is not None:
                    events.append(ev)
    if not events:  # older programs log events with emit!
        for line in meta.get("logMessages") or []:
            if line.startswith("Program data: "):
                try:
                    ev = decode_event(base64.b64decode(line[14:]))
                except ValueError:
                    ev = None
                if ev is not None:
                    events.append(ev)
    return {"slot": tx["slot"], "bt": tx.get("blockTime"), "payer": keys[0], "err": meta.get("err") is not None,
            "events": events}

# ---------------------------------------------------------------- RPC client


class RPC:
    def __init__(self, url: str | None = None, rps: float | None = None, cache_dir: Path | None = None):
        self.url = urlparse(url or os.environ.get("SOLANA_RPC_URL", "https://api.mainnet-beta.solana.com"))
        self.min_gap = 1.0 / float(rps or os.environ.get("GOLDEN_RPS", 1))
        self._lock, self._next = threading.Lock(), 0.0
        self._local = threading.local()
        self.cache_dir = cache_dir
        self._tx_cache: dict[str, dict] = {}
        self._cache_lock = threading.Lock()
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            f = cache_dir / "tx.jsonl"
            if f.exists():
                for line in f.read_text().splitlines():
                    if line.strip():
                        row = json.loads(line)
                        self._tx_cache[row["sig"]] = row
        self.calls = 0

    def _conn(self) -> http.client.HTTPSConnection:
        if getattr(self._local, "conn", None) is None:
            self._local.conn = http.client.HTTPSConnection(self.url.netloc, timeout=60)
        return self._local.conn

    def _wait_turn(self) -> None:
        with self._lock:
            now = time.monotonic()
            t = max(now, self._next)
            self._next = t + self.min_gap
        if t > now:
            time.sleep(t - now)

    def call(self, method: str, params: list, retries: int = 8):
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        path = self.url.path or "/"
        if self.url.query:
            path += "?" + self.url.query
        delay = 1.0
        for attempt in range(retries):
            self._wait_turn()
            try:
                conn = self._conn()
                conn.request("POST", path, body, {"Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read()
                self.calls += 1
                if resp.status == 429:
                    time.sleep(float(resp.getheader("Retry-After") or delay))
                    raise ConnectionError("HTTP 429")
                if resp.status in (500, 502, 503, 504):
                    raise ConnectionError(f"HTTP {resp.status}")
                out = json.loads(raw)
            except (OSError, http.client.HTTPException, json.JSONDecodeError, ConnectionError):
                self._local.conn = None
                time.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            if "error" in out:
                code = out["error"].get("code")
                if code in (-32005, -32014, 429) and attempt < retries - 1:  # rate limited / not yet available
                    time.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
                raise RuntimeError(f"{method}: {out['error']}")
            return out["result"]
        raise RuntimeError(f"{method}: no answer after {retries} attempts")

    # -- transactions

    def tx(self, sig: str) -> dict:
        if sig in self._tx_cache:
            return self._tx_cache[sig]
        res = self.call("getTransaction", [sig, {"encoding": "json", "maxSupportedTransactionVersion": 0,
                                                 "commitment": "finalized"}])
        row = {"sig": sig, **(summarize_tx(res) if res else {"missing": True, "events": []})}
        with self._cache_lock:
            self._tx_cache[sig] = row
            if self.cache_dir:
                with open(self.cache_dir / "tx.jsonl", "a") as f:
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")
        return row

    def txs(self, sigs: list[str], workers: int = 4) -> list[dict]:
        from concurrent.futures import ThreadPoolExecutor
        todo = [s for s in sigs if s not in self._tx_cache]
        if todo:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(self.tx, todo))
        return [self._tx_cache[s] for s in sigs]

    # -- time -> slot -> signature

    def block_time(self, slot: int) -> int | None:
        try:
            return self.call("getBlockTime", [slot])
        except RuntimeError:  # skipped slot
            return None

    def slot_at(self, ts: int, tol: int = SLOT_TOL_S) -> int:
        """A slot whose block time is within tol seconds of ts (secant search from the nearest slot already seen,
        skipped slots stepped over)."""
        anchors = getattr(self, "_anchors", None)
        if anchors is None:
            anchors = self._anchors = []
        if anchors:
            slot, bt = min(anchors, key=lambda a: abs(a[1] - ts))
        else:
            slot = self.call("getSlot", [{"commitment": "finalized"}])
            bt = self.block_time(slot)
        rate = 0.4
        for _ in range(40):
            if bt is not None:
                anchors.append((slot, bt))
            if bt is not None and abs(bt - ts) <= tol:
                return slot
            if bt is None:
                slot -= 1
                bt = self.block_time(slot)
                continue
            new = slot - int((bt - ts) / rate)
            new_bt = self.block_time(new)
            while new_bt is None:
                new += 1
                new_bt = self.block_time(new)
            if new_bt != bt and new != slot:
                rate = min(max((new_bt - bt) / (new - slot), 0.3), 0.6)
            slot, bt = new, new_bt
        raise RuntimeError(f"no slot found near {ts}")

    def signature_at(self, ts: int) -> str:
        slot = self.slot_at(ts)
        for s in range(slot, slot + 50):
            try:
                blk = self.call("getBlock", [s, {"transactionDetails": "signatures", "rewards": False,
                                                 "maxSupportedTransactionVersion": 0}])
            except RuntimeError:
                continue
            if blk and blk.get("signatures"):
                return blk["signatures"][0]
        raise RuntimeError(f"no block with transactions after slot {slot}")

    def signatures(self, address: str, start_ts: int, end_ts: int, max_pages: int = 300) -> tuple[list[dict], bool]:
        """Signatures touching address with start_ts <= blockTime < end_ts, oldest first, and whether the scan
        reached start_ts (False when max_pages ran out)."""
        # v2: lists cached before the seek moved past end_ts may miss its last seconds
        cache = self.cache_dir / "sigs" / f"{address}_{start_ts}_{end_ts}_v2.json" if self.cache_dir else None
        if cache and cache.exists():
            d = json.loads(cache.read_text())
            return d["sigs"], d["complete"]
        # Seek past end_ts by the slot tolerance so the first block is never before it (the filter below drops the
        # extra seconds); seeking at end_ts itself could miss up to SLOT_TOL_S seconds before end_ts.
        before = self.signature_at(end_ts + SLOT_TOL_S)
        out, complete = [], False
        for _ in range(max_pages):
            page = self.call("getSignaturesForAddress", [address, {"limit": 1000, "before": before,
                                                                   "commitment": "finalized"}])
            if not page:
                complete = True
                break
            for s in page:
                bt = s.get("blockTime")
                if bt is not None and start_ts <= bt < end_ts:
                    out.append({"sig": s["signature"], "slot": s["slot"], "bt": bt, "err": s["err"] is not None})
            last_bt = page[-1].get("blockTime")
            if len(page) < 1000 or (last_bt is not None and last_bt < start_ts):
                complete = True
                break
            before = page[-1]["signature"]
        out.reverse()  # RPC answers newest first; within a slot, later transactions first
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"sigs": out, "complete": complete}))
        return out, complete
