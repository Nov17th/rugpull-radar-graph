"""Collect on-chain evidence for every golden-set token and re-derive its label from the chain.

For each gid of data/golden/<name>/key.csv only mint and creation time are read, never the label. All signatures
of the token's bonding-curve account from creation to +24 h are listed (cheap; the account goes quiet at
graduation, unlike the mint, which carries every AMM swap afterwards); transactions are then decoded only as far
as needed to decide each part of the label rule exactly (docs/CONVENTIONS.md), because full decoding is too slow on the public
RPC (about one getTransaction per second):
  graduation  the last classified transaction before +24 h tells whether the curve was still trading; if not, a
              binary search finds the graduation (CompleteEvent);
  drain       the last curve trade of hour 1 gives last_1h; the curve never holds more than CURVE_MAX_SOL, so
              last_1h > CURVE_MAX_SOL * DRAIN_FRAC means "not drained"; otherwise hour 1 is decoded in a spread
              order until a trade at >= last_1h / DRAIN_FRAC proves the drain, or all of it is decoded;
  late trades hours 1-24 are decoded in time order until >= 5 trades from >= 3 wallets other than the creator
              (and >= SURV_MIN_SOL seen), or to the end.
Data gaps do not exist on chain, so no exclusion applies. A token that hit TOKEN_CAP is marked partial.
Set SOLANA_RPC_URL (and GOLDEN_RPS) for a faster endpoint; --full-h1 then decodes hour 1 completely.

Outputs in data/golden/<name>/:
  chain.csv           one row per gid: chain fields, chain label, status (no dataset label)
  evidence/<gid>.json decoded numbers behind the card
  cards/<gid>.md      the reviewer's evidence card (no label, no dataset field)
  cache/              RPC cache (resumable)

Example:
    python -m src.golden.evidence --name dev
"""
import argparse
import json
import time
from collections import Counter

import pandas as pd

from src.config import DRAIN_FRAC, DRAIN_WINDOW_S, LABEL_HORIZON_S, LATE_MIN_TRADES, LATE_MIN_WALLETS, SURV_MIN_SOL
from src.golden.chain import RPC, bonding_curve
from src.golden.sample import GOLDEN

WINDOW_S = LABEL_HORIZON_S + 3600   # list signatures to +25 h, for the state around hour 24
CURVE_MAX_SOL = 90.0                # real SOL on a curve stays below this (graduation near 85 SOL)
TOKEN_CAP = 2500                    # decoded transactions per token at most (label part)
SAMPLE_24H = 10                     # transactions decoded around hour 24, for the card
CHUNK = 8
GRAD_PROBE = 40                     # transactions walked back from +24 h to find a classified one


def spread(n: int) -> list[int]:
    """0..n-1 in an order that covers the range evenly early (bit-reversal style)."""
    order, seen, step = [], set(), 1 << max(0, (n - 1).bit_length())
    while step >= 1:
        for i in range(0, n, step):
            if i not in seen:
                seen.add(i)
                order.append(i)
        step //= 2
    return order


def dedup(trades: list[dict]) -> list[dict]:
    """Merge identical trades of one wallet in one transaction, keeping the first, as the pipeline does
    (docs/CONVENTIONS.md, De-duplication: key mint, wallet, slot, tx_index, is_buy, sol). trades: one transaction."""
    seen, out = set(), []
    for t in trades:
        k = (t["user"], t["is_buy"], t["sol"])
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


class Token:
    """Lazy decoder over the successful transactions of one mint in [0, 24 h], oldest first."""

    def __init__(self, rpc: RPC, mint: str, ok: list[dict]):
        self.rpc, self.mint, self.ok = rpc, mint, ok
        self.rows: dict[int, dict] = {}

    def get(self, idx: list[int]) -> None:
        todo = [i for i in idx if i not in self.rows]
        for i, row in zip(todo, self.rpc.txs([self.ok[i]["sig"] for i in todo], workers=1)):
            self.rows[i] = row

    def row(self, i: int) -> dict:
        self.get([i])
        return self.rows[i]

    def trades_in(self, i: int) -> list[dict]:
        r = self.rows[i]
        if r.get("err") or r.get("missing"):
            return []
        return dedup([{"i": i, "bt": r["bt"], "user": e["user"], "sol": e["sol"], "is_buy": e["is_buy"],
                       "real_sol": e["real_sol"], "vsol": e["vsol"]}
                      for e in r["events"] if e["ev"] == "trade" and e["mint"] == self.mint])

    def kind(self, i: int) -> str | None:
        """'post' (graduation or AMM swap), 'curve' (curve trade of this mint) or None."""
        evs = self.row(i)["events"]
        if any(e["ev"] == "complete" and e["mint"] == self.mint for e in evs):
            return "post"
        if any(e["ev"] == "trade" and e["mint"] == self.mint for e in evs):
            return "curve"
        if any(e["ev"] in ("amm_buy", "amm_sell") for e in evs):
            return "post"
        return None

    def trades(self) -> list[dict]:
        return [t for i in sorted(self.rows) for t in self.trades_in(i)]


def find_graduation(tok: Token) -> tuple[int | None, str]:
    """Index of the first post-graduation transaction in [0, 24 h], or None; and a note."""
    n = len(tok.ok)
    last = next(((i, k) for i in range(n - 1, max(-1, n - 1 - GRAD_PROBE), -1) if (k := tok.kind(i))), None)
    if last is None:  # nothing classified: fine when every transaction was read (no trade means no graduation)
        return None, "no curve or AMM transaction near +24 h" if n > GRAD_PROBE else ""
    j, k = last
    if k == "curve":
        return None, ""
    best, lo, hi = j, 0, j - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        found = next(((i, kk) for i in range(mid, min(hi, mid + 5) + 1) if (kk := tok.kind(i))), None)
        if found is None:
            hi = mid - 1
        elif found[1] == "post":
            best, hi = found[0], mid - 1
        else:
            lo = found[0] + 1
    return best, ""


def chain_label(trades: list[dict], created: int, creator: str | None, grad_ts: int | None) -> dict:
    """The label rule on decoded trades (time order): exact when every needed trade is decoded."""
    h1 = [t for t in trades if 0 <= t["bt"] - created <= DRAIN_WINDOW_S]
    late = [t for t in trades if DRAIN_WINDOW_S < t["bt"] - created <= LABEL_HORIZON_S and t["user"] != creator]
    peak = max((t["real_sol"] for t in h1), default=None)
    last = h1[-1]["real_sol"] if h1 else None
    drained = bool(h1) and peak > 0 and last <= DRAIN_FRAC * peak
    max24 = max((t["real_sol"] for t in trades if 0 <= t["bt"] - created <= LABEL_HORIZON_S), default=0.0)
    n_late, n_late_w = len(late), len({t["user"] for t in late})
    grad_24h = grad_ts is not None and grad_ts - created <= LABEL_HORIZON_S
    late_ok = n_late >= LATE_MIN_TRADES and n_late_w >= LATE_MIN_WALLETS and max24 >= SURV_MIN_SOL
    return {"n_trades_1h": len(h1), "peak_1h": peak, "last_1h": last, "drained_1h": drained,
            "n_late_trades": n_late, "n_late_wallets": n_late_w, "max_real_sol_24h": max24,
            "grad_24h": grad_24h, "label": int(grad_24h or (not drained and late_ok))}


def collect(rpc: RPC, mint: str, created_hint: int, full_h1: bool = False) -> dict:
    # The label only needs curve activity: list the bonding-curve account (quiet after graduation), not the mint
    # (busy with AMM swaps after graduation). The mint is listed for 23-25 h only, for the card.
    sigs, complete = rpc.signatures(bonding_curve(mint), created_hint - 5, created_hint + LABEL_HORIZON_S + 1)
    ok = [s for s in sigs if not s["err"]]
    tok, partial = Token(rpc, mint, ok), [] if complete else ["signature scan stopped before creation"]

    # Creation: the first transactions
    create = None
    for i in range(min(3, len(ok))):
        create = next(({"bt": tok.row(i)["bt"], "creator": e["creator"]} for e in tok.row(i)["events"]
                       if e["ev"] == "create" and e["mint"] == mint), None)
        if create:
            break
    created = create["bt"] if create else created_hint
    creator = create["creator"] if create else None
    off = [s["bt"] - created for s in ok]
    h1 = [i for i in range(len(ok)) if off[i] <= DRAIN_WINDOW_S]
    late = [i for i in range(len(ok)) if off[i] > DRAIN_WINDOW_S]

    # 1. Graduation within 24 h
    g, note = find_graduation(tok)
    if note:
        partial.append(note)
    grad_ts = None
    if g is not None:
        near = [i for i in range(max(0, g - 3), g + 1)]
        tok.get(near)
        grad_ts = next((tok.rows[i]["bt"] for i in near if any(
            e["ev"] == "complete" and e["mint"] == mint for e in tok.rows[i]["events"])), ok[g]["bt"])
    decided, peak_exact, late_complete = g is not None, False, False

    # 2. Drain in hour 1
    last_i = None
    if not decided or full_h1:
        last_i = next((i for i in reversed(h1) if tok.kind(i) in ("curve", "post") and tok.trades_in(i)), None)
    if full_h1:
        tok.get(h1)
        peak_exact = True
    elif not decided and last_i is not None:
        last = tok.trades_in(last_i)[-1]["real_sol"]
        if last <= CURVE_MAX_SOL * DRAIN_FRAC:
            for k in range(0, len(h1), CHUNK):
                tok.get([h1[x] for x in spread(len(h1))[k:k + CHUNK]])
                peak = max((t["real_sol"] for t in tok.trades() if 0 <= t["bt"] - created <= DRAIN_WINDOW_S),
                           default=0)
                if peak > 0 and last <= DRAIN_FRAC * peak:
                    break
                if len(tok.rows) > TOKEN_CAP:
                    partial.append(f"over {TOKEN_CAP} transactions decoded")
                    break
            else:
                peak_exact = True
    if last_i is None and not decided:
        peak_exact = True  # no curve trade in hour 1
    cur = chain_label(tok.trades(), created, creator, grad_ts)
    last_high = last_i is not None and tok.trades_in(last_i)[-1]["real_sol"] > CURVE_MAX_SOL * DRAIN_FRAC
    drain_known = peak_exact or cur["drained_1h"] or last_high
    decided = decided or cur["drained_1h"]

    # 3. Hours 1-24, in time order
    if not decided:
        for k in range(0, len(late), CHUNK):
            tok.get(late[k:k + CHUNK])
            cur = chain_label(tok.trades(), created, creator, grad_ts)
            if cur["label"] == 1:
                decided = True
                break
            if len(tok.rows) > TOKEN_CAP:
                partial.append(f"over {TOKEN_CAP} transactions decoded")
                break
        else:
            late_complete = True
        if not decided and late_complete and cur["n_late_trades"] >= LATE_MIN_TRADES and \
                cur["n_late_wallets"] >= LATE_MIN_WALLETS and not peak_exact:
            tok.get(h1)  # only the 24 h maximum is missing: decode the rest of hour 1
            peak_exact = True
    res = chain_label(tok.trades(), created, creator, grad_ts)
    if res["drained_1h"] and not cur["drained_1h"]:
        partial.append("drain found after the late scan")  # cannot happen if the rule is applied in order

    # Around hour 24, for the card
    msigs, mcomplete = rpc.signatures(mint, created + LABEL_HORIZON_S - 3600, created + WINDOW_S + 1, max_pages=20)
    around = [s for s in msigs if not s["err"]]
    step = max(1, len(around) // SAMPLE_24H)
    around_rows = rpc.txs([s["sig"] for s in around[::step][:SAMPLE_24H]], workers=1)

    trades = tok.trades()
    first = trades[0] if trades and trades[0]["i"] == 0 else None
    vsol0 = (first["vsol"] - first["sol"] if first["is_buy"] else first["vsol"] + first["sol"]) if first else None
    if any(r.get("missing") for r in tok.rows.values()):
        partial.append("some transactions were not returned by the RPC")
    return {"mint": mint, "created_ts": created, "created_from_chain": create is not None, "creator": creator,
            "graduated_ts": grad_ts, "status": "partial" if partial else "exact", "partial_reasons": partial,
            "peak_exact": peak_exact, "drain_known": bool(drain_known), "late_complete": late_complete,
            "h1_complete": all(i in tok.rows for i in h1), "n_decoded": len(tok.rows), "vsol0": vsol0,
            "n_sigs": len(sigs), "n_sigs_ok": len(ok), **res,
            "n_trades_1h": res["n_trades_1h"] if all(i in tok.rows for i in h1) else None,
            "trades": [{k: v for k, v in t.items() if k != "i"} for t in trades],
            "hourly": _hourly(sigs, created), "around": _around(around_rows, mint, created),
            "n_ok_23_25h": len(around), "mint_23_25h_complete": mcomplete}


def _hourly(sigs: list[dict], created: int) -> list[dict]:
    ok, bad = Counter(), Counter()
    for s in sigs:
        h = max(0, (s["bt"] - created) // 3600)
        (bad if s["err"] else ok)[h] += 1
    return [{"hour": h, "ok": ok[h], "failed": bad[h]} for h in range(LABEL_HORIZON_S // 3600)]


def _around(rows: list[dict], mint: str, created: int) -> dict:
    curve, amm, payers = [], [], set()
    for r in rows:
        if r.get("err") or r.get("missing"):
            continue
        payers.add(r["payer"])
        for ev in r["events"]:
            if ev["ev"] == "trade" and ev["mint"] == mint:
                curve.append((r["bt"] - created, ev["real_sol"], ev["user"]))
            elif ev["ev"] in ("amm_buy", "amm_sell"):
                amm.append((r["bt"] - created, ev["pool_quote_sol"], ev["ev"]))
    return {"n_sampled": len(rows), "n_payers": len(payers), "curve_trades": len(curve),
            "curve_traders": len({c[2] for c in curve}), "curve_sol_last": curve[-1][1] if curve else None,
            "amm_swaps": len(amm), "amm_buys": sum(a[2] == "amm_buy" for a in amm),
            "pool_quote_sol_last": amm[-1][1] if amm else None}


def fmt_dt(s: float | None) -> str:
    if s is None:
        return "?"
    s = int(s)
    return f"{s // 3600} h {s % 3600 // 60:02d} min" if s >= 3600 else f"{s // 60} min {s % 60:02d} s"


def fmt_sol(x: float | None) -> str:
    return "-" if x is None else f"{x:.4f}"


def card(gid: str, ev: dict) -> str:
    c, tr, cr = ev["created_ts"], ev["trades"], ev["creator"]
    t0 = pd.to_datetime(c, unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S UTC")
    grad = (f"yes, {fmt_dt(ev['graduated_ts'] - c)} after creation" if ev["graduated_ts"]
            else "not seen in 0-24 h")
    L = [f"# {gid}", "",
         f"- Mint: `{ev['mint']}` - [Solscan](https://solscan.io/token/{ev['mint']})",
         f"- Created: {t0}" + ("" if ev["created_from_chain"] else " (creation transaction not found)"),
         f"- Creator wallet: `{cr or 'unknown'}`",
         f"- Graduated within 24 h: {grad}",
         f"- Transactions on the bonding curve in 0-24 h: {ev['n_sigs_ok']} successful, "
         f"{ev['n_sigs'] - ev['n_sigs_ok']} failed."]
    if ev["partial_reasons"]:
        L.append(f"- Evidence incomplete: {'; '.join(ev['partial_reasons'])}.")
    L += ["", "## Activity per hour", "",
          "Transactions on the bonding-curve account, from the signature list (complete). After a graduation the "
          "market moves to an AMM pool and this count drops; see the section on hour 24.", "",
          "| Hour | Successful tx | Failed tx |", "|---|---:|---:|"]
    L += [f"| {h['hour']}-{h['hour'] + 1} | {h['ok']} | {h['failed']} |" for h in ev["hourly"]]
    L += ["", "## Decoded bonding-curve trades", "",
          f"{len(tr)} trades decoded" + (" (hour 1 complete)" if ev["h1_complete"] else
                                         " (a subset: hour 1 sampled across its length, later hours in time order)")
          + ". Curve SOL is the real SOL in the curve after the trade.", "",
          "| Time after creation | Side | SOL | Wallet | Curve SOL |", "|---|---|---:|---|---:|"]
    shown = tr if len(tr) <= 60 else tr[:30] + tr[-30:]
    for k, t in enumerate(shown):
        if len(tr) > 60 and k == 30:
            L.append(f"| ... {len(tr) - 60} more | | | | |")
        who = "creator" if t["user"] == cr else f"`{t['user'][:6]}...`"
        L.append(f"| {fmt_dt(t['bt'] - c)} | {'buy' if t['is_buy'] else 'sell'} | {t['sol']:.4f} | {who} | "
                 f"{t['real_sol']:.4f} |")
    a = ev["around"]
    L += ["", "## Around hour 24 (23-25 h)", "",
          f"- Successful transactions touching the mint: {ev['n_ok_23_25h']}"
          f"{'' if ev.get('mint_23_25h_complete', True) else ' or more'}; decoded sample {a['n_sampled']} "
          f"(distinct fee payers {a['n_payers']}).",
          f"- Curve trades in the sample: {a['curve_trades']} by {a['curve_traders']} wallets; curve SOL last seen "
          f"{fmt_sol(a['curve_sol_last'])}.",
          f"- PumpSwap swaps in the sample: {a['amm_swaps']} ({a['amm_buys']} buys); pool SOL last seen "
          f"{fmt_sol(a['pool_quote_sol_last'])}.",
          "- Other venues (Raydium, Meteora, aggregators) are not decoded: open Solscan when the activity above is "
          "not explained.", ""]
    return "\n".join(L)


def measured(ev: dict) -> dict:
    """Scalar fields for chain.csv, with the hour-1 fields blanked where the lazy scan did not measure them:
    after a graduation the drain is not needed, so hour 1 is decoded only in part."""
    row = {c: v for c, v in ev.items() if c not in ("trades", "hourly", "around", "partial_reasons", "notes")}
    if ev["graduated_ts"] is not None and not ev["h1_complete"]:
        row["last_1h"] = None
    if not ev["peak_exact"]:
        row["peak_1h"] = None
    if not ev["drain_known"]:
        row["drained_1h"] = None
    if not ev["late_complete"]:
        row["n_late_trades"] = row["n_late_wallets"] = None  # lower bounds only
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--only", nargs="*", help="gids to (re)collect")
    ap.add_argument("--full-h1", action="store_true", help="decode hour 1 completely (fast RPC only)")
    a = ap.parse_args()
    out = GOLDEN / a.name
    key = pd.read_csv(out / "key.csv", usecols=["gid", "mint", "created_ts"]).sort_values("gid")  # never the label
    if a.only:
        key = key[key.gid.isin(a.only)]
    rpc = RPC(cache_dir=out / "cache", rps=None)
    (out / "evidence").mkdir(exist_ok=True)
    (out / "cards").mkdir(exist_ok=True)
    rows, t0 = [], time.time()
    for k, r in enumerate(key.itertuples(), 1):
        f = out / "evidence" / f"{r.gid}.json"
        if f.exists():
            ev = json.loads(f.read_text())
        else:
            ev = collect(rpc, r.mint, int(r.created_ts), a.full_h1)
            f.write_text(json.dumps(ev))
        (out / "cards" / f"{r.gid}.md").write_text(card(r.gid, ev))
        rows.append({"gid": r.gid, **measured(ev), "partial_reasons": "; ".join(ev["partial_reasons"])})
        print(f"[{k}/{len(key)}] {r.gid} {ev['status']:<8} chain label {ev['label']} ({ev['n_sigs_ok']} ok tx, "
              f"{ev['n_decoded']} decoded, {rpc.calls} calls, {time.time() - t0:.0f}s)", flush=True)
    done = pd.DataFrame(rows)
    old = out / "chain.csv"
    if a.only and old.exists():
        done = pd.concat([pd.read_csv(old).query("gid not in @done.gid"), done]).sort_values("gid")
    done.to_csv(old, index=False)
    print(f"-> {old}")


if __name__ == "__main__":
    main()
