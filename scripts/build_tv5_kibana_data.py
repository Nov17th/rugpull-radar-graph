"""Assemble validation replay cases and check every TV4 aggregate before export."""

import argparse
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from scripts import run_tv5_official as tv5
from scripts.build_tv5_demo import CHECKPOINTS, FLAGS, HOSTS, by_mint, read_predictions

REVISION = "5e7101aa39db6d16b6f05335d1ec9e0be8d03bc4"
SOURCE = (
    f"https://huggingface.co/datasets/Slinky21/Pumpfun_v2_dataset/resolve/{REVISION}/"
    "p01_2026-08_to_2026-11/2026-08_d13-24/trade/trade_20260822T140735.parquet"
)
MINTS = (
    "9ECoThnteJxNV5EoWuyAAVg4gTwj1VuqWK5XZRMTpump",
    "558LFdaijTRZcz6joZxvZEWFBTKBAhfZn7SRM6edpump",
    "7UUbe6BsiYw37XnaDmj716yjcsF3vgmFX1ScBTjwpump",
)


def observed_wallets(path, tokens):
    # Same selection as TV4 graph_trades.py and propagate.load. A wallet linked
    # by several early trades contributes only its first event.
    with duckdb.connect() as db:
        db.register("cases", tokens.reset_index())
        return db.execute("""
            SELECT p.mint, p.trade_user AS wallet,
                   min(epoch(p.block_time)::BIGINT - t.created_ts)::INT AS offset_s
            FROM read_parquet(?) p JOIN cases t USING (mint)
            WHERE p.trade_user IS NOT NULL
              AND epoch(p.block_time)::BIGINT - t.created_ts BETWEEN 0 AND 300
              AND p.trade_user <> t.creator
            GROUP BY 1, 2 ORDER BY 1, 3, 2
        """, [str(path)]).df()


def wallet_rows(token, traders, graph):
    wallets = [{"wallet": token.creator, "role": "Tạo token", "offset": 0,
                "trust": graph.g_cr_good, "bad": graph.g_cr_bad,
                "degree": graph.g_cr_deg, "seeds": graph.g_cr_n_seed,
                "drains": graph.g_cr_drain_24h}]
    for group, label, matching in (
        ("snp", "Giao dịch ≤2 giây", traders[traders.offset_s.le(2)]),
        ("late", "Giao dịch sau 2 giây", traders[traders.offset_s.gt(2)]),
    ):
        if len(matching) != graph[f"g_{group}_n"] or len(matching) > 1:
            raise ValueError(f"{token.name}: {group} must match TV4 and contain at most one wallet")
        if not matching.empty:
            row = matching.iloc[0]
            # A singleton's group mean is its value. For non-creators aggregate
            # uses degree only as the indicator degree > 0.
            wallets.append({"wallet": row.wallet, "role": label, "offset": int(row.offset_s),
                            "trust": graph[f"g_{group}_good_mean"],
                            "bad": graph[f"g_{group}_bad_mean"],
                            "degree": graph[f"g_{group}_known_share"],
                            "seeds": graph[f"g_{group}_n_seed_mean"],
                            "drains": graph[f"g_{group}_drain_24h_mean"]})
    return wallets


def aggregate_without(wallets, excluded=None):
    from src.graph.propagate import aggregate

    indices = np.array([i for i in range(1, len(wallets)) if i != excluded], dtype=int)
    return aggregate(
        np.array([0]), np.array([0]), np.zeros(len(indices), dtype=int), indices,
        np.array([wallets[i]["offset"] for i in indices], dtype=int),
        np.array([[row["bad"], row["trust"]] for row in wallets]),
        np.array([row["degree"] for row in wallets]),
        np.array([row["seeds"] for row in wallets]),
        np.array([row["drains"] for row in wallets]),
        include_creator=excluded != 0,
    )


def scores(models, table):
    return np.array([saved["model"].predict_proba(table[saved["cols"]])[:, 1]
                     for saved in models]).T


def build(trade_file):
    from src.models import gbt

    dev = tv5.WORK / "snapshot/dev"
    tokens = by_mint(pd.read_parquet(tv5.PROC / "dev/tokens.parquet", columns=[
        "mint", "creator", "created_ts", "token_name", "symbol",
    ])).loc[list(MINTS)]
    observed = observed_wallets(trade_file, tokens)
    index_rows = []
    for t in CHECKPOINTS:
        validation = read_predictions(t).loc[tokens.index]
        graph = by_mint(pd.read_parquet(dev / f"graph_feats_{t}s_k1{tv5.GRAPH_SUFFIX}.parquet"))
        content = by_mint(pd.read_parquet(dev / f"content_feats_{t}s.parquet"))
        table, _, _ = tv5.load_features(gbt, t, dev)
        stage = tv5.WORK / f"trained_{t}s/models"
        model = [joblib.load(stage / tv5.MODEL / f"{t}s_s{seed}.joblib") for seed in tv5.SEEDS]
        base = [joblib.load(stage / tv5.BASE / f"{t}s_s{seed}.joblib") for seed in tv5.SEEDS]
        selected = by_mint(table).loc[tokens.index]
        batch_scores = scores(model, selected)
        np.testing.assert_allclose(batch_scores, validation[tv5.SCORE_COLUMNS].to_numpy(), atol=1e-12, rtol=0)
        base_scores = scores(base, selected).mean(axis=1)
        for order, (mint, token) in enumerate(tokens.iterrows()):
            original = graph.loc[mint]
            visible = observed[observed.mint.eq(mint) & observed.offset_s.le(t)]
            wallets = wallet_rows(token, visible, original)
            check = aggregate_without(wallets).iloc[0].reindex(original.index)
            np.testing.assert_allclose(check.to_numpy(dtype=float), original.to_numpy(dtype=float),
                                       atol=1e-12, rtol=0, equal_nan=True, err_msg=f"{mint} at {t}s")
            score = float(batch_scores[order].mean())
            delta_rows = []
            for i in range(len(wallets)):
                altered = selected.loc[[mint]].copy()
                remaining = aggregate_without(wallets, i).reindex(columns=original.index)
                altered[original.index] = remaining.to_numpy(dtype=float)
                delta_rows.append(altered)
            no_wallet_scores = scores(model, pd.concat(delta_rows, ignore_index=True)).mean(axis=1)
            for i, row in enumerate(wallets):
                row["position"] = i
                # Risk = 1 - score(survives). This is a one-at-a-time sensitivity
                # of graph features, holding non-graph model inputs fixed.
                row["delta_risk_pp"] = float((no_wallet_scores[i] - score) * 100)
                row["known"] = bool(row.pop("degree") > 0)
                row["seeds"] = int(row["seeds"])
                row["drains"] = int(row["drains"])
            metadata = content.loc[mint]
            available = bool(metadata[tv5.AVAILABILITY])
            host = next(HOSTS[key] for key in HOSTS if metadata[f"content_host_{key}"] == 1)
            index_rows.append({
                "mint": mint, "title": token.token_name, "symbol": token.symbol, "order": order,
                "checkpoint": t, "created": pd.Timestamp(token.created_ts, unit="s", tz="UTC").isoformat(),
                "risk_graph": float(1 - base_scores[order]), "risk_content": 1 - score,
                "metadata": "Đã đọc metadata" if available else "Chưa đọc được metadata",
                "host": host,
                "signals": " · ".join(
                    f"{title} {'✓' if metadata[f'content_has_{key}'] else '—'}" for key, title in FLAGS.items()
                ) if available else "Các cờ nội dung chưa biết",
                "wallets": wallets,
            })
        print(f"{t}s: verified all TV4 graph columns and all three frozen scores for {len(tokens)} tokens", flush=True)
    return index_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades", type=Path, required=True, help="Trade Parquet from the pinned SOURCE")
    parser.add_argument("--out", type=Path, default=tv5.EXPERIMENTS / "tv5_kibana_cases.json")
    args = parser.parse_args()
    revision = tv5.upstream_code()
    frozen = json.loads((tv5.WORK / "frozen_model.json").read_text())
    if revision != frozen["code_revision"]:
        raise ValueError("The loaded code differs from the frozen TV5 code")
    tv5.write_json(args.out, {"trade_source": SOURCE, "code_revision": revision, "cases": build(args.trades)})


if __name__ == "__main__":
    main()
