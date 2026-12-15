"""Time-respecting wallet-token TrustRank / BadRank propagation.

Adapted from the TV3 code snapshot distributed with the pilot. Each hourly
snapshot uses only earlier edges and outcomes; target wallets use trades no
later than their scoring checkpoint. A propagation step is one round trip
through the bipartite graph. Scores at k=1 are wallet seed averages.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import CHECKPOINTS, DATA, PROC, TRADES_DIR, duck

EARLY_S = 300
SNIPE_S = 2


def parse_day(value: str) -> int:
    return int(datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def load(t_lo: int, t_hi: int, tokens: Path, trades_dir: Path):
    """Encode wallets and tokens on disk before loading compact edge arrays."""
    if not tokens.is_file():
        raise FileNotFoundError(f"Missing token table: {tokens}")
    files = sorted(str(p) for p in trades_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No trade Parquet files in {trades_dir}")
    DATA.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="propagate-", dir=DATA) as work:
        with duck(duckdb.connect(str(Path(work) / "work.duckdb"))) as con:
            cols = {r[0] for r in con.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)", [str(tokens)]
            ).fetchall()}
            required = {"mint", "creator", "created_ts", "slot", "tx_index", "label",
                        "exclude", "outcome_ts", "grad_5s", "graduated_ts"}
            missing = required - cols
            if missing or not ({"drain_ts", "rug_ts"} & cols):
                raise ValueError(f"Token table lacks seed columns: {sorted(missing)}; "
                                 "drain_ts or rug_ts is also required. Use labeled pilot tokens.")
            drain = "drain_ts" if "drain_ts" in cols else "rug_ts"
            con.execute(f"""
                CREATE TABLE tk AS
                SELECT (row_number() OVER (ORDER BY created_ts, slot, tx_index NULLS LAST, mint) - 1)::INT AS m,
                       mint, creator, created_ts, {drain} AS rug_ts, label, exclude, outcome_ts,
                       grad_5s, graduated_ts
                FROM read_parquet(?) WHERE created_ts < ?
            """, [str(tokens), t_hi])
            con.execute("""
                CREATE TABLE edges AS
                SELECT wallet, mint, min(ts) AS ts, min(offset_s)::INT AS offset_s
                FROM (
                    SELECT t.wallet, t.mint, t.ts, t.offset_s
                    FROM read_parquet(?) t SEMI JOIN tk USING (mint)
                    WHERE t.offset_s BETWEEN 0 AND ? AND t.ts >= ? AND t.ts < ?
                    UNION ALL
                    SELECT creator, mint, created_ts, 0 FROM tk WHERE created_ts >= ?
                ) WHERE wallet IS NOT NULL GROUP BY wallet, mint
            """, [files, EARLY_S, t_lo, t_hi + EARLY_S, t_lo])
            con.execute("""
                CREATE TABLE wallets AS
                SELECT wallet, (row_number() OVER (ORDER BY wallet) - 1)::INT AS w
                FROM (SELECT wallet FROM edges UNION SELECT creator FROM tk)
            """)
            edges = con.execute("""
                SELECT w, m, ts, offset_s FROM edges
                JOIN tk USING (mint) JOIN wallets USING (wallet) ORDER BY ts, w, m
            """).fetchnumpy()
            tok = con.execute("""
                SELECT m, mint, created_ts, label, exclude, outcome_ts,
                       CASE WHEN exclude THEN NULL ELSE rug_ts END AS rug_ts,
                       CASE WHEN exclude OR grad_5s THEN NULL ELSE graduated_ts END AS graduated_ts,
                       w AS creator_w
                FROM tk JOIN wallets ON wallets.wallet = tk.creator ORDER BY m
            """).df()
            n_wallets = con.execute("SELECT count(*) FROM wallets").fetchall()[0][0]
    return tok, edges, n_wallets


def propagate(B: sp.csr_matrix, seed: np.ndarray, k: int, alpha: float) -> np.ndarray:
    """Average token seeds onto wallets, with k-1 restarted round trips."""
    dw = np.asarray(B.sum(axis=1)).ravel()
    Pw = sp.diags(1.0 / np.maximum(dw, 1)) @ B
    tok = seed.astype(float)
    if k > 1:
        dt = np.asarray(B.sum(axis=0)).ravel()
        Pt = sp.diags(1.0 / np.maximum(dt, 1)) @ B.T.tocsr()
        for _ in range(k - 1):
            tok = alpha * seed + (1 - alpha) * (Pt @ (Pw @ tok))
    return Pw @ tok


def aggregate(targets, creator_w, pm, pw, po, scores, degree, roles):
    df = pd.DataFrame({
        "m": np.r_[targets, pm], "w": np.r_[creator_w[targets], pw],
        "is_cr": np.r_[np.ones(len(targets), dtype=bool), np.zeros(len(pm), dtype=bool)],
        "off": np.r_[np.zeros(len(targets), dtype=int), po],
    }).drop_duplicates(["m", "w"])
    df["bad"], df["good"], df["deg"] = scores[df.w, 0], scores[df.w, 1], degree[df.w]
    df["known"] = (df.deg > 0).astype(np.int8)
    g = df.groupby("m")
    buy = df[~df.is_cr].groupby("m")
    cr = df[df.is_cr].set_index("m")
    f = pd.DataFrame(index=pd.Index(targets, name="m"))
    f["g_cr_bad"], f["g_cr_good"], f["g_cr_deg"] = cr.bad, cr.good, cr.deg
    f["g_bad_mean"], f["g_good_mean"] = g.bad.mean(), g.good.mean()
    f["g_bad_max"], f["g_good_max"] = g.bad.max(), g.good.max()
    f["g_n_known"] = g.known.sum()
    f["g_buy_bad_mean"], f["g_buy_good_mean"] = buy.bad.mean(), buy.good.mean()
    f["g_buy_known_share"] = buy.known.mean()
    if roles:
        for name, sel in (("snp", df.off <= SNIPE_S), ("late", df.off > SNIPE_S)):
            r = df[~df.is_cr & sel].groupby("m")
            f[f"g_{name}_bad_mean"], f[f"g_{name}_good_mean"] = r.bad.mean(), r.good.mean()
            f[f"g_{name}_bad_max"], f[f"g_{name}_known_share"] = r.bad.max(), r.known.mean()
            f[f"g_{name}_n"] = r.size()
    return f


def run(start: str, end: str, ks: list[int], alpha: float, window_days: float,
        step_hours: float, hub_max: int, checkpoints: list[int], tokens: Path,
        trades_dir: Path, out_dir: Path, suffix: str = "", t0_mode: str = "second",
        roles: bool = False) -> dict:
    s, e = parse_day(start), parse_day(end)
    window, step = int(window_days * 86400), int(step_hours * 3600)
    ks, checkpoints = sorted(set(ks)), sorted(set(checkpoints))
    if s >= e or window <= 0 or step <= 0 or not ks or min(ks) < 1:
        raise ValueError("Require start < end, positive window/step and k >= 1.")
    if not 0 <= alpha <= 1 or hub_max < 1:
        raise ValueError("Require 0 <= alpha <= 1 and hub-max >= 1.")
    if not checkpoints or min(checkpoints) < 0 or max(checkpoints) > EARLY_S:
        raise ValueError(f"Checkpoints must lie between 0 and {EARLY_S} seconds.")
    paths = {(k, t): out_dir / f"graph_feats_{t}s_k{k}{suffix}.parquet"
             for k in ks for t in checkpoints}
    report_path = out_dir / f"propagation_k{'_'.join(map(str, ks))}{suffix}.json"
    for p in [*paths.values(), report_path]:
        if p.exists():
            raise FileExistsError(f"Preserving existing output: {p}. Choose another --out-dir or --suffix.")
    started = time.monotonic()
    # A non-midnight step may start its first snapshot before s.
    tok, ed, nW = load(s - s % step - window, e, tokens, trades_dir)
    if tok.empty or not ((tok.created_ts >= s) & (tok.created_ts < e)).any():
        raise ValueError("No tokens to score in the requested date range.")
    print(f"Loaded {len(tok):,} tokens, {len(ed['w']):,} edges, {nW:,} wallets", flush=True)
    created = tok.created_ts.to_numpy(dtype=np.int64)
    if created.min() > s - window:
        print("WARNING: token history starts after the requested lookback; "
              "early snapshots use only the available history.", flush=True)
    times = lambda col: tok[col].astype("float64").fillna(np.inf).to_numpy()
    rug_ts = times("rug_ts")
    good_ts = np.minimum(times("graduated_ts"), np.where(
        (tok.label == 1) & ~tok.exclude.astype(bool), times("outcome_ts"), np.inf))
    creator_w, mints = tok.creator_w.to_numpy(), tok.mint.to_numpy()
    sel = (created[ed["m"]] >= s) & (created[ed["m"]] < e)
    order = np.argsort(ed["m"][sel], kind="stable")
    p_m, p_w, p_off = (ed[c][sel][order] for c in ("m", "w", "offset_s"))
    outs = {key: [] for key in paths}
    snapshots = []
    for i, h in enumerate(range(s - s % step, e, step)):
        a, b = np.searchsorted(created, [max(h, s), min(h + step, e)])
        if a == b:
            continue
        lo, hi = np.searchsorted(ed["ts"], [h - window, h])
        w, m = ed["w"][lo:hi], ed["m"][lo:hi]
        deg = np.bincount(w, minlength=nW)
        keep = deg[w] <= hub_max
        B = sp.csr_matrix((np.ones(keep.sum()), (w[keep], m[keep])), shape=(nW, len(tok)))
        B.data[:] = 1
        degree = np.asarray(B.sum(axis=1)).ravel()
        seeds = np.column_stack((rug_ts < h, good_ts < h)).astype(float)
        pa, pb = np.searchsorted(p_m, [a, b])
        targets = np.arange(a, b)
        for k in ks:
            scores = propagate(B, seeds, k, alpha)
            for t in checkpoints:
                visible = p_off[pa:pb] <= t
                if t == 0 and t0_mode == "creator":
                    visible[:] = False
                f = aggregate(targets, creator_w, p_m[pa:pb][visible], p_w[pa:pb][visible],
                              p_off[pa:pb][visible], scores, degree, roles)
                f["mint"] = mints[f.index]
                outs[k, t].append(f.reset_index(drop=True))
        snapshots.append({"ts": h, "targets": int(b - a), "edges": int(B.nnz),
                          "hub_wallets_removed": int((deg > hub_max).sum()),
                          "hub_edges_removed": int((~keep).sum())})
        if i % 24 == 0:
            print(f"Snapshot {datetime.fromtimestamp(h, timezone.utc).isoformat()}: "
                  f"{B.nnz:,} edges, {(deg > hub_max).sum():,} hubs removed, "
                  f"{time.monotonic() - started:.0f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, parts in outs.items():
        pd.concat(parts, ignore_index=True).to_parquet(paths[key], index=False)
        print(f"-> {paths[key]}", flush=True)
    report = {"start": start, "end_exclusive": end, "ks": ks, "alpha": alpha,
              "window_days": window_days, "step_hours": step_hours, "hub_max": hub_max,
              "checkpoints": checkpoints, "t0_mode": t0_mode, "roles": roles,
              "tokens": str(tokens.resolve()), "trades_dir": str(trades_dir.resolve()),
              "history_available_from": datetime.fromtimestamp(int(created.min()), timezone.utc).isoformat(),
              "scored_tokens": int(((created >= s) & (created < e)).sum()),
              "elapsed_seconds": time.monotonic() - started, "snapshots": snapshots}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", required=True, help="First scoring day, YYYY-MM-DD (UTC)")
    ap.add_argument("--end", required=True, help="Exclusive final scoring day (UTC)")
    ap.add_argument("--k", type=int, nargs="+", default=[2])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--window-days", type=float, default=7)
    ap.add_argument("--step-hours", type=float, default=1)
    ap.add_argument("--hub-max", type=int, default=2000)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--tokens", type=Path, default=PROC / "tokens.parquet")
    ap.add_argument("--trades-dir", type=Path, default=TRADES_DIR)
    ap.add_argument("--out-dir", type=Path, default=PROC)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--t0", choices=["creator", "second"], default="second")
    ap.add_argument("--roles", action="store_true")
    a = ap.parse_args()
    try:
        run(a.start, a.end, a.k, a.alpha, a.window_days, a.step_hours, a.hub_max,
            a.checkpoints, a.tokens, a.trades_dir, a.out_dir, a.suffix, a.t0, a.roles)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        ap.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
