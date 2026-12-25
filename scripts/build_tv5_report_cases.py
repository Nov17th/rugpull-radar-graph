"""Rebuild the four report cases using the frozen TV4 graph and TV5 model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import run_tv5_official as tv5
from scripts.build_tv5_demo import CHECKPOINTS, FLAGS, by_mint
from scripts.build_tv5_kibana_data import REVISION, scores

EN_FLAGS = {"description": "Description", "x": "X", "website": "Website", "telegram": "Telegram"}
EN_HOSTS = {"ipfs_io": "ipfs.io", "j7tracker": "j7tracker", "uxento": "Uxento",
            "rapidlaunch": "RapidLaunch", "other_ipfs": "Other IPFS", "other_http": "Other HTTP",
            "inline": "Inline JSON", "unknown": "Unrecognized URI"}

CASES = (
    ("POOPINS", "2pwXGw2WRKMFgJ4aDKmyatjiqYquAUpVkoEUeaGLpump"),
    ("CALL", "DWX5YZEFmPapoL3NDzPmbpnDc5Dq23dDWjQcwhu1pump"),
    ("Marvin", "3nxs2fcmKqcayu4rqujKxXge5UZgJ6bTYSWdyNDUpump"),
    ("LARP", "HRqJo5pmxzjXSFbmjttxrLEhVmXa2PrXwhExpvocpump"),
)


def read_tokens():
    return by_mint(pd.read_parquet(tv5.PROC / "dev/tokens.parquet", columns=[
        "mint", "creator", "created_ts", "token_name", "uri", "label", "graduated_ts", "drained_1h",
    ])).loc[[mint for _, mint in CASES]]


def fetch_metadata(tokens, output):
    from src.data.crawl_metadata import crawl_uri
    from src.data.metadata_http import GATEWAYS, PILOT_IPFS_GATEWAYS, PublicJsonClient, ipfs_path

    client = PublicJsonClient(timeout=8, interval=0.1)
    gateways = (*PILOT_IPFS_GATEWAYS, *GATEWAYS)

    def fetch(mint):
        uri = tokens.at[mint, "uri"]
        uri = uri if isinstance(uri, str) else ""
        # Resolve an identifiable CID via the existing vetted gateway list.
        crawled = crawl_uri(uri, client, ipfs_gateways=gateways if ipfs_path(uri) else None)
        print(f"{mint}: {crawled.basis}", flush=True)
        return mint, asdict(crawled)

    with ThreadPoolExecutor(max_workers=len(tokens)) as pool:
        items = dict(pool.map(fetch, tokens.index))
    output.parent.mkdir(parents=True, exist_ok=True)
    tv5.write_json(output, items)


def wallet_names(token_path, trade_dir, lo, end):
    # Match the wallet numbering of the frozen propagate.load without changing it.
    paths = sorted(str(path) for path in trade_dir.glob("*.parquet"))
    with duckdb.connect(config={"threads": 4}) as db:
        return db.execute("""
            WITH tk AS (SELECT mint, creator FROM read_parquet(?) WHERE created_ts < ?)
            SELECT wallet FROM read_parquet(?) JOIN tk USING (mint)
            WHERE ts >= ? AND ts < ? AND offset_s BETWEEN 0 AND 300 AND wallet IS NOT NULL
            UNION SELECT creator FROM tk
            ORDER BY wallet
        """, [str(token_path), end, paths, lo - 300, end + 300]).fetchnumpy()["wallet"]


def state_for(g, toks, edges, n_wallets, hour):
    graph, degree, history, hub = g.history_graph(edges, hour, 7 * g.DAY_S, 2000, n_wallets, len(toks))
    eligible, seed, prior, recent, stats = g.seed_snapshot(toks, hour, history, "exclude")
    resolved = graph.multiply(eligible).tocsr()
    resolved.eliminate_zeros()
    support = np.asarray(resolved.sum(axis=1)).ravel().astype(int)
    drains = np.asarray(graph @ recent).ravel().astype(int)
    result = g.propagate(resolved, seed, [1], 0.5, 2, prior)[1]
    return (result, degree, support, drains), {**hub, **stats}


def without_each_wallet(g, creator, ids, offsets, state, columns):
    count = len(ids)
    result = [g.aggregate(np.array([0]), np.array([creator]), np.zeros(count, dtype=int),
                          ids, offsets, *state, include_creator=False).reindex(columns=columns)]
    if count:
        # Each synthetic target represents removing just one non-creator wallet.
        # Reuse the official aggregation on all of these targets in one batch.
        pos = np.arange(count)
        keep = (pos[:, None] != pos).ravel()
        result.append(g.aggregate(pos, np.full(count, creator), np.repeat(pos, count)[keep],
                                  np.tile(ids, count)[keep], np.tile(offsets, count)[keep],
                                  *state).reindex(columns=columns))
    return pd.concat(result, ignore_index=True)


def metadata_text(mint, supplement, frozen):
    if frozen["content_metadata_available"] == 1:
        flags = {key: frozen[f"content_has_{key}"] for key in FLAGS}
        host = next(EN_HOSTS[key] for key in EN_HOSTS if frozen[f"content_host_{key}"] == 1)
        return "TV5 snapshot with metadata", host, flags
    extra = supplement[mint]
    return ("Supplementary demo metadata" if extra["flags"] is not None else "Metadata unavailable",
            extra["origin"], extra["flags"])


def build(tokens, trade_dir, supplement):
    from src.graph import propagate as g
    from src.models import gbt

    source = json.loads((trade_dir / "download.json").read_text())
    if source["revision"] != REVISION or set(source["edge_files"]) != {p.name for p in trade_dir.glob("*.parquet")}:
        raise ValueError("Trade snapshot is missing files or differs from its pinned catalog")
    start = int(tokens.created_ts.min())
    end = int(tokens.created_ts.max()) + 1
    lo = start - start % 3600 - 7 * g.DAY_S
    if source["lo"] > lo - 300 or source["hi"] < end + 300:
        raise ValueError("Trade snapshot does not cover the case history and checkpoint tail")
    token_path = tv5.PROC / "dev/tokens.parquet"
    historical, edges, n_wallets = g.load(lo, end, token_path, trade_dir)
    wallets = wallet_names(token_path, trade_dir, lo, end)
    if len(wallets) != n_wallets:
        raise ValueError("Wallet identifier mapping differs from TV4")
    history_by_mint = by_mint(historical)
    creators = historical.creator_w.to_numpy()
    dev = tv5.WORK / "snapshot/dev"
    states = {}
    for mint in tokens.index:
        hour = int(tokens.loc[mint, "created_ts"]) // 3600 * 3600
        if hour not in states:
            states[hour] = state_for(g, historical, edges, n_wallets, hour)
    manifest = json.loads((tv5.WORK / "complete.json").read_text())
    hashes = {Path(row["path"]).name: row["sha256"] for row in manifest["files"] if row["split"] == "dev"}
    cases, audit = [], []
    for t in CHECKPOINTS:
        path = tv5.EXPERIMENTS / "preds" / f"{tv5.MODEL}_dev_{t}s.parquet"
        if tv5.digest(path) != hashes[path.name]:
            raise ValueError(f"Frozen TV5 predictions differ at {t}s")
        reference = by_mint(pd.read_parquet(path).loc[lambda d: d.split.eq("test")])
        graph = by_mint(pd.read_parquet(dev / f"graph_feats_{t}s_k1{tv5.GRAPH_SUFFIX}.parquet"))
        content = by_mint(pd.read_parquet(dev / f"content_feats_{t}s.parquet"))
        table, _, _ = tv5.load_features(gbt, t, dev)
        selected = by_mint(table[table.mint.isin(tokens.index)])
        stage = tv5.WORK / f"trained_{t}s/models"
        full = [joblib.load(stage / tv5.MODEL / f"{t}s_s{seed}.joblib") for seed in tv5.SEEDS]
        base = [joblib.load(stage / tv5.BASE / f"{t}s_s{seed}.joblib") for seed in tv5.SEEDS]
        for order, (symbol, mint) in enumerate(CASES):
            token = tokens.loc[mint]
            current = history_by_mint.loc[mint]
            m, creator = int(current.m), int(current.creator_w)
            if wallets[creator] != token.creator:
                raise ValueError(f"{symbol}: mapped creator does not match the token table")
            hour = int(token.created_ts) // 3600 * 3600
            state, _ = states[hour]
            bad_good, degree, support, drains = state
            keep = (edges["m"] == m) & (edges["w"] != creator) & (edges["offset_s"] <= t)
            ids, offsets = edges["w"][keep], edges["offset_s"][keep]
            graph_row = graph.loc[mint]
            rebuilt = g.aggregate(np.array([m]), creators, np.full(len(ids), m), ids, offsets, *state).iloc[0]
            observed = graph_row.to_numpy(dtype=float)
            actual = rebuilt.reindex(graph_row.index).to_numpy(dtype=float)
            np.testing.assert_allclose(actual, observed, atol=1e-12, rtol=0, equal_nan=True,
                                       err_msg=f"{symbol} at {t}s")
            difference = float(np.nanmax(np.abs(actual - observed)))
            risk_graph = risk_content = None
            deltas = [None] * (len(ids) + 1)
            if mint in reference.index:
                model_inputs = selected.loc[[mint]]
                with threadpool_limits(limits=2):
                    ref = scores(full, model_inputs)[0]
                    np.testing.assert_allclose(ref, reference.loc[mint, tv5.SCORE_COLUMNS].to_numpy(dtype=float),
                                               atol=1e-12, rtol=0)
                    risk_content = 1 - float(ref.mean())
                    risk_graph = 1 - float(scores(base, model_inputs).mean())
                    changed = without_each_wallet(g, creator, ids, offsets, state, graph_row.index)
                    inputs = pd.concat([model_inputs] * len(changed), ignore_index=True)
                    inputs[graph_row.index] = changed.to_numpy(dtype=float)
                    deltas = ((scores(full, inputs).mean(axis=1) - ref.mean()) * 100).tolist()
            elif mint in selected.index:
                raise ValueError(f"{symbol} at {t}s is eligible but missing frozen predictions")
            all_ids = np.r_[creator, ids]
            addresses = wallets[all_ids]
            rows = []
            for pos, (w, address, offset, delta) in enumerate(zip(all_ids, addresses, np.r_[0, offsets], deltas, strict=True)):
                rows.append({"wallet": address, "role": "Creator" if pos == 0 else
                             ("Trade ≤2s" if offset <= 2 else "Trade >2s"),
                             "offset": int(offset), "trust": float(bad_good[w, 1]), "bad": float(bad_good[w, 0]),
                             "known": bool(degree[w] > 0), "seeds": int(support[w]), "drains": int(drains[w]),
                             "delta_risk_pp": delta})
            rows[1:] = sorted(rows[1:], key=lambda r: (-abs(r["delta_risk_pp"] or 0), r["offset"], r["wallet"]))
            for i, row in enumerate(rows):
                row["position"] = i
            metadata, host, flags = metadata_text(mint, supplement, content.loc[mint])
            signals = (" · ".join(f"{label} {'✓' if flags[key] else '—'}" for key, label in EN_FLAGS.items())
                       if flags is not None else "Content flags unknown")
            result = "Graduated at " + str(int(token.graduated_ts - token.created_ts)) + "s" \
                if pd.notna(token.graduated_ts) and token.graduated_ts <= token.created_ts + t else "Closed"
            outcome = ("Survived 24h" if token.label == 1 else
                       ("Drained in hour 1" if token.drained_1h else "Did not survive 24h"))
            cases.append({"mint": mint, "symbol": symbol, "title": token.token_name, "order": order,
                          "created": pd.Timestamp(token.created_ts, unit="s", tz="UTC").isoformat(),
                          "checkpoint": t, "risk_graph": risk_graph, "risk_content": risk_content,
                          "closed_reason": result, "outcome": outcome, "metadata": metadata, "host": host, "signals": signals,
                          "wallets": rows})
            audit.append({"case": symbol, "checkpoint_s": t, "wallets": len(rows),
                          "graph_columns_verified": len(graph_row), "max_abs_graph_diff": difference,
                          "frozen_tv5_scores_verified": risk_content is not None})
            print(f"{symbol} {t}s: {len(rows)} wallets; 41 TV4 aggregates match, max |Δ| {difference:.3g}", flush=True)
    return {"cohort": "dev_test", "trade_source": source, "cases": cases, "verification": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("metadata", "build"))
    parser.add_argument("--trades", type=Path, default=tv5.CRAWL / "case_trade_edges")
    parser.add_argument("--metadata", type=Path, default=tv5.CRAWL / "report_case_metadata.json")
    parser.add_argument("--out", type=Path, default=tv5.EXPERIMENTS / "tv5_kibana_report_cases.json")
    args = parser.parse_args()
    tokens = read_tokens()
    if args.action == "metadata":
        fetch_metadata(tokens, args.metadata)
        return
    revision = tv5.upstream_code()
    if revision != json.loads((tv5.WORK / "frozen_model.json").read_text())["code_revision"]:
        raise ValueError("The loaded code differs from the frozen TV5 code")
    cases = build(tokens, args.trades, json.loads(args.metadata.read_text()))
    tv5.write_json(args.out, {"code_revision": revision, **cases})


if __name__ == "__main__":
    main()
