"""Causal wallet-token propagation with mature seeds and empirical-Bayes smoothing.

Hourly snapshots retain activity features on the full historical graph, while
trust/distrust propagate only through eligible, resolved tokens older than 24 h.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import CHECKPOINTS, DATA, DRAIN_WINDOW_S, LABEL_HORIZON_S, OUT, TRADES_DIR, duck
from src.lock import require_unlock

EARLY_S = 300
SNIPE_S = 2
DAY_S = 86_400


def parse_day(value: str) -> int:
    return int(datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(t_lo: int, t_hi: int, tokens: Path, trades_dir: Path, no_creator: bool = False):
    """Encode binary creator/early-trader edges, preserving the last checkpoint tail."""
    if not tokens.is_file():
        raise FileNotFoundError(f"Missing token table: {tokens}")
    files = sorted(str(p) for p in trades_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No trade Parquet files in {trades_dir}")
    DATA.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="propagate-", dir=DATA) as work:
        with duck(duckdb.connect(str(Path(work) / "work.duckdb"))) as con:
            cols = {r[0] for r in con.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)", [str(tokens)]).fetchall()}
            required = {"mint", "creator", "created_ts", "slot", "tx_index", "label",
                        "exclude", "outcome_ts", "drain_ts", "grad_5s", "graduated_ts"}
            if missing := required - cols:
                raise ValueError(f"Token table lacks seed columns: {sorted(missing)}. "
                                 "Use labeled history; rug_ts cannot replace the time-certain drain_ts.")
            con.execute("""
                CREATE TABLE tk AS
                SELECT (row_number() OVER (ORDER BY created_ts, slot, tx_index NULLS LAST, mint) - 1)::INT AS m,
                       mint, creator, created_ts, drain_ts, label, exclude, outcome_ts,
                       grad_5s, graduated_ts
                FROM read_parquet(?) WHERE created_ts < ?
            """, [str(tokens), t_hi])
            n, unique, missing = con.execute(
                "SELECT count(*), count(DISTINCT mint), count(*) FILTER "
                "(WHERE mint IS NULL OR creator IS NULL) FROM tk").fetchone()
            if n != unique or missing:
                raise ValueError("Token history must have unique, non-null mints and creators.")
            invalid_clock = con.execute("""
                SELECT count(*) FROM tk WHERE NOT exclude AND NOT grad_5s
                  AND drain_ts IS NOT NULL AND drain_ts <> created_ts + ?
            """, [DRAIN_WINDOW_S]).fetchone()[0]
            if invalid_clock:
                raise ValueError("Require time-certain drain_ts = created_ts + 3600; rebuild the seed labels.")
            # Preserve each pair's first event across a lookback boundary, even
            # when a later trade in its 300-second burst falls inside the window.
            context_lo = t_lo - EARLY_S
            con.execute("""
                CREATE TABLE edges AS
                SELECT wallet, mint, min(ts) AS ts, min(offset_s)::INT AS offset_s
                FROM (
                    SELECT t.wallet, t.mint, t.ts, t.offset_s
                    FROM read_parquet(?) t JOIN tk c USING (mint)
                    WHERE t.offset_s BETWEEN 0 AND ? AND t.ts >= ? AND t.ts < ?
                      AND (NOT ? OR t.wallet <> c.creator)
                    UNION ALL
                    SELECT creator, mint, created_ts, 0 FROM tk WHERE created_ts >= ? AND NOT ?
                ) WHERE wallet IS NOT NULL GROUP BY wallet, mint
            """, [files, EARLY_S, context_lo, t_hi + EARLY_S, no_creator, context_lo, no_creator])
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
                SELECT m, mint, created_ts, label, exclude, outcome_ts, drain_ts,
                       grad_5s, graduated_ts, w AS creator_w
                FROM tk JOIN wallets ON wallets.wallet = tk.creator ORDER BY m
            """).df()
            n_wallets = con.execute("SELECT count(*) FROM wallets").fetchone()[0]
    return tok, edges, n_wallets


def seed_snapshot(tok: pd.DataFrame, h: int, history: np.ndarray,
                  policy: str = "exclude", shuffle_seed: int | None = None):
    """Resolved reference population, two outcome channels, and a separate recent-drain signal.

    Neutral resolved tokens count in n, as in cr_prev_resolved. They are zero in
    both channels: a non-survivor is not necessarily a first-hour drain.
    """
    if policy not in ("exclude", "good-only"):
        raise ValueError(f"Unknown overlap policy: {policy}")
    ts = lambda c: tok[c].astype("float64").fillna(np.inf).to_numpy()
    created, outcome, drain, grad = (ts(c) for c in
                                   ("created_ts", "outcome_ts", "drain_ts", "graduated_ts"))
    valid = (history & ~tok.exclude.fillna(True).to_numpy(dtype=bool)
             & ~tok.grad_5s.fillna(True).to_numpy(dtype=bool))
    mature = (valid & (created < h - LABEL_HORIZON_S) & (outcome < h)
              & tok.label.isin([0, 1]).to_numpy())
    bad = valid & (drain < h)
    good = valid & ((grad < h) | (tok.label.eq(1).fillna(False).to_numpy() & (outcome < h)))
    overlap = bad & good
    eligible = mature & (~overlap if policy == "exclude" else True)
    labels = np.column_stack((bad & ~overlap, good)).astype(float)
    labels[~eligible] = 0
    prior = labels.sum(axis=0) / eligible.sum() if eligible.any() else np.zeros(2)
    # This is an observed event count, not a seed class: retain it under both overlap policies.
    recent = (valid & (drain >= h - DAY_S) & (drain < h)).astype(float)
    if shuffle_seed is not None:
        rng = np.random.default_rng(np.random.SeedSequence([shuffle_seed, h]))
        selected = np.flatnonzero(eligible)
        labels[selected] = labels[rng.permutation(selected)]
        drain_known_at = created + DRAIN_WINDOW_S
        selected = np.flatnonzero(valid & (drain_known_at >= h - DAY_S) & (drain_known_at < h))
        recent[selected] = recent[rng.permutation(selected)]
    stats = {"resolved_sources": int(eligible.sum()), "good_sources": int(labels[:, 1].sum()),
             "bad_sources": int(labels[:, 0].sum()), "mature_overlap": int((mature & overlap).sum()),
             "recent_drain_sources": int(recent.sum()), "prior_bad": float(prior[0]),
             "prior_good": float(prior[1])}
    return eligible, labels, prior, recent, stats


def propagate(B: sp.csr_matrix, seed: np.ndarray, ks: list[int], alpha: float,
              smoothing: float, prior: np.ndarray) -> dict[int, np.ndarray]:
    """Smoothed wallet scores at each depth on the resolved-only adjacency B."""
    n = np.asarray(B.sum(axis=1)).ravel()
    dt = np.asarray(B.sum(axis=0)).ravel()
    Bt, tok, out = B.T.tocsr(), seed.copy(), {}
    for k in range(1, max(ks) + 1):
        numerator = B @ tok + smoothing * prior
        scores = np.divide(numerator, (n + smoothing)[:, None],
                           out=np.broadcast_to(prior, numerator.shape).copy(),
                           where=(n + smoothing)[:, None] > 0)
        if k in ks:
            out[k] = scores.copy()
        if k < max(ks):
            back = np.divide(Bt @ scores, dt[:, None], out=np.zeros_like(seed),
                             where=dt[:, None] > 0)
            tok = alpha * seed + (1 - alpha) * back
    return out


def participants(targets, creator_w, pm, pw, po, include_creator=True):
    """One visible wallet per target, with the creator taking precedence over its own trades."""
    creators = targets if include_creator else targets[:0]
    return pd.DataFrame({
        "m": np.r_[creators, pm], "w": np.r_[creator_w[creators], pw],
        "is_cr": np.r_[np.ones(len(creators), dtype=bool), np.zeros(len(pm), dtype=bool)],
        "off": np.r_[np.zeros(len(creators), dtype=int), po],
    }).drop_duplicates(["m", "w"])


def aggregate(targets, creator_w, pm, pw, po, scores, degree, n_seed, recent, include_creator=True):
    df = participants(targets, creator_w, pm, pw, po, include_creator)
    df["bad"], df["good"], df["deg"] = scores[df.w, 0], scores[df.w, 1], degree[df.w]
    df["n_seed"], df["drain_24h"] = n_seed[df.w], recent[df.w]
    df["known"] = (df.deg > 0).astype(np.int64)
    g, buy = df.groupby("m"), df[~df.is_cr].groupby("m")
    cr = df[df.is_cr].set_index("m")
    f = pd.DataFrame(index=pd.Index(targets, name="m"))
    f["g_cr_bad"], f["g_cr_good"], f["g_cr_deg"] = cr.bad, cr.good, cr.deg
    f["g_bad_mean"], f["g_good_mean"] = g.bad.mean(), g.good.mean()
    f["g_bad_max"], f["g_good_max"] = g.bad.max(), g.good.max()
    f["g_n_known"] = g.known.sum().reindex(f.index, fill_value=0)
    f["g_buy_bad_mean"], f["g_buy_good_mean"] = buy.bad.mean(), buy.good.mean()
    f["g_buy_known_share"] = buy.known.mean()
    f["g_cr_n_seed"], f["g_cr_drain_24h"] = cr.n_seed, cr.drain_24h
    for name, grouped in (("", g), ("buy_", buy)):
        for value in ("n_seed", "drain_24h"):
            f[f"g_{name}{value}_mean"] = grouped[value].mean()
            peak = grouped[value].max()
            f[f"g_{name}{value}_max"] = peak.astype(float) if name else peak
            if not name:
                f[f"g_{value}_sum"] = grouped[value].sum().reindex(f.index, fill_value=0)
    for name, sel in (("snp", df.off <= SNIPE_S), ("late", df.off > SNIPE_S)):
        r = df[~df.is_cr & sel].groupby("m")
        f[f"g_{name}_bad_mean"], f[f"g_{name}_good_mean"] = r.bad.mean(), r.good.mean()
        f[f"g_{name}_bad_max"], f[f"g_{name}_known_share"] = r.bad.max(), r.known.mean()
        f[f"g_{name}_n"] = r.size().reindex(f.index, fill_value=0)
        for value in ("n_seed", "drain_24h"):
            f[f"g_{name}_{value}_mean"] = r[value].mean()
            f[f"g_{name}_{value}_max"] = r[value].max().astype(float)
    return f if include_creator else f.drop(columns=[c for c in f if c.startswith("g_cr_")])


def feature_groups(columns) -> dict[str, list[str]]:
    groups = {"activity": [], "trust": [], "seed_support": [], "recent_drain": []}
    for c in columns:
        if c == "mint":
            continue
        group = ("seed_support" if "n_seed" in c else "recent_drain" if "drain_24h" in c
                 else "trust" if "_bad" in c or "_good" in c else "activity")
        groups[group].append(c)
    return groups


def history_graph(ed, h, window, hub_max, n_wallets, n_tokens):
    """Binary past-only graph and the shared pre-removal hub/population diagnostics."""
    lo, hi = np.searchsorted(ed["ts"], [h - window, h])
    w, m = ed["w"][lo:hi], ed["m"][lo:hi]
    deg = np.bincount(w, minlength=n_wallets)
    keep = deg[w] <= hub_max
    B = sp.csr_matrix((np.ones(keep.sum()), (w[keep], m[keep])), shape=(n_wallets, n_tokens))
    B.data[:] = 1
    degree = np.asarray(B.sum(axis=1)).ravel()
    history = np.bincount(m, minlength=n_tokens) > 0
    return B, degree, history, {"edges": int(B.nnz), "hub_wallets_removed": int((deg > hub_max).sum()),
                                "hub_edges_removed": int((~keep).sum())}


def run(start: str, end: str, ks: list[int], alpha: float, window_days: float,
        step_hours: float, hub_max: int, checkpoints: list[int], tokens: Path,
        trades_dir: Path, out_dir: Path, smoothing: float = 5, policy: str = "exclude",
        shuffle_seed: int | None = None, suffix: str = "", data_tag: str = "unversioned",
        unlock: bool = False, no_creator: bool = False) -> dict:
    s, e = parse_day(start), parse_day(end)
    require_unlock(s, e, unlock, "graph propagation")
    if not all(np.isfinite(x) for x in (alpha, window_days, step_hours, smoothing)):
        raise ValueError("Graph parameters must be finite.")
    window, step = int(window_days * DAY_S), int(step_hours * 3600)
    ks, checkpoints = sorted(set(ks)), sorted(set(checkpoints))
    if s >= e or window <= 0 or step <= 0 or not ks or min(ks) < 1:
        raise ValueError("Require start < end, positive window/step and k >= 1.")
    if not 0 <= alpha <= 1 or hub_max < 1 or smoothing < 0:
        raise ValueError("Require 0 <= alpha <= 1, hub-max >= 1 and smoothing >= 0.")
    if policy not in ("exclude", "good-only") or (shuffle_seed is not None and shuffle_seed < 0):
        raise ValueError("Use policy exclude/good-only and a nonnegative shuffle seed.")
    if not checkpoints or min(checkpoints) < 0 or max(checkpoints) > EARLY_S:
        raise ValueError(f"Checkpoints must lie between 0 and {EARLY_S} seconds.")
    if "/" in suffix or "\\" in suffix:
        raise ValueError("The suffix must be a filename suffix, not a path.")
    suffix = f"_mature_l{smoothing:g}_{policy.replace('-', '_')}" + (
        f"_shuf{shuffle_seed}" if shuffle_seed is not None else "") + suffix
    if no_creator:
        suffix += "_no_creator"
    paths = {(k, t): out_dir / f"graph_feats_{t}s_k{k}{suffix}.parquet"
             for k in ks for t in checkpoints}
    report_path = out_dir / f"propagation_k{'_'.join(map(str, ks))}{suffix}.json"
    for p in [*paths.values(), report_path]:
        if p.exists():
            raise FileExistsError(f"Preserving existing output: {p}; choose another output directory/suffix.")
    started = time.monotonic()
    implementation_hash = file_sha256(Path(__file__))
    tok, ed, nW = load(s - s % step - window, e, tokens, trades_dir, no_creator)
    if tok.empty or not ((tok.created_ts >= s) & (tok.created_ts < e)).any():
        raise ValueError("No tokens to score in the requested range.")
    print(f"Loaded {len(tok):,} tokens, {len(ed['w']):,} edges, {nW:,} wallets", flush=True)
    created = tok.created_ts.to_numpy(dtype=np.int64)
    if created.min() > s - window:
        print("WARNING: early snapshots have less than the requested history.", flush=True)
    creator_w, mints = tok.creator_w.to_numpy(), tok.mint.to_numpy()
    sel = (created[ed["m"]] >= s) & (created[ed["m"]] < e)
    order = np.argsort(ed["m"][sel], kind="stable")
    p_m, p_w, p_off = (ed[c][sel][order] for c in ("m", "w", "offset_s"))
    outs, snapshots = {key: [] for key in paths}, []
    for i, h in enumerate(range(s - s % step, e, step)):
        a, b = np.searchsorted(created, [max(h, s), min(h + step, e)])
        if a == b:
            continue
        B, degree, history, graph_stats = history_graph(ed, h, window, hub_max, nW, len(tok))
        eligible, seeds, prior, recent, stats = seed_snapshot(tok, h, history, policy, shuffle_seed)
        resolved = B.multiply(eligible).tocsr()
        resolved.eliminate_zeros()
        n_seed = np.asarray(resolved.sum(axis=1)).ravel().astype(np.int64)
        recent_counts = np.asarray(B @ recent).ravel().astype(np.int64)
        all_scores = propagate(resolved, seeds, ks, alpha, smoothing, prior)
        pa, pb = np.searchsorted(p_m, [a, b])
        targets = np.arange(a, b)
        for k, scores in all_scores.items():
            for t in checkpoints:
                visible = p_off[pa:pb] <= t
                f = aggregate(targets, creator_w, p_m[pa:pb][visible], p_w[pa:pb][visible],
                              p_off[pa:pb][visible], scores, degree, n_seed, recent_counts,
                              include_creator=not no_creator)
                f["mint"] = mints[f.index]
                outs[k, t].append(f.reset_index(drop=True))
        snapshots.append({"ts": h, "targets": int(b - a), **graph_stats,
                          "resolved_edges": int(resolved.nnz), **stats})
        if i % 24 == 0:
            print(f"Snapshot {datetime.fromtimestamp(h, timezone.utc).isoformat()}: {B.nnz:,} edges, "
                  f"{stats['resolved_sources']:,} resolved sources, {time.monotonic() - started:.0f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, parts in outs.items():
        pd.concat(parts, ignore_index=True).to_parquet(paths[key], index=False)
        print(f"-> {paths[key]}", flush=True)
    tokens_hash = file_sha256(tokens)
    trade_manifest = trades_dir / "download.json"
    report = {"schema_version": "tv4_mature_v1", "data_tag": data_tag,
              "implementation_sha256": implementation_hash,
              "start": start, "end_exclusive": end, "ks": ks, "alpha": alpha,
              "window_days": window_days, "step_hours": step_hours, "hub_max": hub_max,
              "smoothing": smoothing, "overlap_policy": policy, "shuffle_seed": shuffle_seed,
              "no_creator": no_creator,
              "checkpoints": checkpoints, "graph_suffix": suffix,
              "tokens": str(tokens.resolve()), "tokens_sha256": tokens_hash,
              "trades_dir": str(trades_dir.resolve()),
              "trade_source": json.loads(trade_manifest.read_text()) if trade_manifest.exists() else None,
              "history_available_from": datetime.fromtimestamp(int(created.min()), timezone.utc).isoformat(),
              "scored_tokens": int(((created >= s) & (created < e)).sum()),
              "feature_groups": feature_groups(f.columns),
              "outputs": [{"k": k, "checkpoint_s": t, "file": p.name} for (k, t), p in paths.items()],
              "elapsed_seconds": time.monotonic() - started, "snapshots": snapshots}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True, help="Exclusive creation-date end (UTC)")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--window-days", type=float, default=7)
    ap.add_argument("--step-hours", type=float, default=1)
    ap.add_argument("--hub-max", type=int, default=2000)
    ap.add_argument("--smoothing", type=float, default=5, help="Try 2, 5, 10 on validation; 5 is not a tuned winner")
    ap.add_argument("--seed-policy", choices=["exclude", "good-only"], default="exclude")
    ap.add_argument("--shuffle-seeds", type=int, metavar="SEED")
    ap.add_argument("--no-creator", action="store_true",
                    help="Remove creator-token links, own-token trades and graph creator-role predictors")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--tokens", type=Path, default=OUT / "tokens.parquet")
    ap.add_argument("--trades-dir", type=Path, default=TRADES_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--data-tag", default="unversioned")
    ap.add_argument("--unlock-test", action="store_true")
    a = ap.parse_args()
    try:
        run(a.start, a.end, a.k, a.alpha, a.window_days, a.step_hours, a.hub_max,
            a.checkpoints, a.tokens, a.trades_dir, a.out_dir, a.smoothing, a.seed_policy,
            a.shuffle_seeds, a.suffix, a.data_tag, a.unlock_test, a.no_creator)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        ap.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
