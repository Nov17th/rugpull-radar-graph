"""Past-only wallet PageRank/HITS baselines on the same hourly, hub-filtered graph."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import CHECKPOINTS, OUT, TRADES_DIR
from src.graph.propagate import (DAY_S, SNIPE_S, file_sha256, history_graph, load,
                                 parse_day, participants)
from src.lock import require_unlock


def wallet_centrality(B: sp.csr_matrix, iterations=200, tolerance=1e-7, damping=0.85):
    """PageRank on the undirected bipartite graph and HITS wallet hubs, each with active-wallet mean 1."""
    if iterations < 1 or not np.isfinite(tolerance) or tolerance <= 0 or not 0 < damping < 1:
        raise ValueError("Require positive iterations/tolerance and damping in (0, 1).")
    wr = np.flatnonzero(np.asarray(B.sum(axis=1)).ravel() > 0)
    tc = np.flatnonzero(np.asarray(B.sum(axis=0)).ravel() > 0)
    result = {method: np.zeros(B.shape[0]) for method in ("pagerank", "hits")}
    stats = {"active_wallets": len(wr), "active_tokens": len(tc)}
    if not len(wr):
        return result, {**stats, "pagerank_iterations": 0, "hits_iterations": 0,
                        "pagerank_residual": 0., "hits_residual": 0.,
                        "pagerank_converged": True, "hits_converged": True}
    M = B[wr][:, tc].tocsr()
    Mt = M.T.tocsr()
    dw, dt = np.asarray(M.sum(axis=1)).ravel(), np.asarray(M.sum(axis=0)).ravel()
    nw, nt = M.shape
    rw, rt = np.full(nw, 1. / (nw + nt)), np.full(nt, 1. / (nw + nt))
    for i in range(iterations):
        next_w = (1 - damping) / (nw + nt) + damping * (M @ (rt / dt))
        next_t = (1 - damping) / (nw + nt) + damping * (Mt @ (rw / dw))
        residual = float(np.abs(next_w - rw).sum() + np.abs(next_t - rt).sum())
        rw, rt = next_w, next_t
        if residual < tolerance:
            break
    result["pagerank"][wr] = rw * (nw / rw.sum())
    stats.update(pagerank_iterations=i + 1, pagerank_residual=residual, pagerank_converged=residual < tolerance)
    hub = np.full(nw, 1. / np.sqrt(nw))
    for i in range(iterations):
        authority = Mt @ hub
        authority /= np.linalg.norm(authority)
        next_hub = M @ authority
        next_hub /= np.linalg.norm(next_hub)
        residual = float(np.linalg.norm(next_hub - hub))
        hub = next_hub
        if residual < tolerance:
            break
    result["hits"][wr] = hub * (nw / hub.sum())
    stats.update(hits_iterations=i + 1, hits_residual=residual, hits_converged=residual < tolerance)
    return result, stats


def aggregate_ranks(targets, creator_w, pm, pw, po, scores, method):
    visible = participants(targets, creator_w, pm, pw, po)
    visible["rank"] = scores[visible.w]
    result = pd.DataFrame(index=pd.Index(targets, name="m"))
    result[f"r_{method}_creator"] = visible[visible.is_cr].set_index("m")["rank"]
    for role, selected in (("all", np.ones(len(visible), dtype=bool)), ("buyer", ~visible.is_cr),
                           ("snipe", ~visible.is_cr & (visible.off <= SNIPE_S)),
                           ("late", ~visible.is_cr & (visible.off > SNIPE_S))):
        grouped = visible[selected].groupby("m")["rank"]
        result[f"r_{method}_{role}_mean"] = grouped.mean()
        result[f"r_{method}_{role}_max"] = grouped.max()
    return result


def run(start, end, tokens: Path, trades_dir: Path, out_dir: Path, window_days=7.,
        hub_max=2000, iterations=200, tolerance=1e-7, unlock=False):
    s, e = parse_day(start), parse_day(end)
    require_unlock(s, e, unlock, "centrality features")
    if s >= e or not np.isfinite(window_days) or window_days <= 0 or hub_max < 1:
        raise ValueError("Require start < end and positive window/hub cutoff.")
    paths = {(method, t): out_dir / f"{method}_feats_{t}s.parquet"
             for method in ("pagerank", "hits") for t in CHECKPOINTS}
    report_path = out_dir / "centrality_report.json"
    for p in [*paths.values(), report_path]:
        if p.exists():
            raise FileExistsError(f"Preserving existing centrality output: {p}")
    window, step = int(window_days * DAY_S), 3600
    started = time.monotonic()
    tok, ed, n_wallets = load(s - s % step - window, e, tokens, trades_dir)
    created, creators = tok.created_ts.to_numpy(np.int64), tok.creator_w.to_numpy()
    if not ((created >= s) & (created < e)).any():
        raise ValueError("No target tokens in the requested range.")
    selected = (created[ed["m"]] >= s) & (created[ed["m"]] < e)
    order = np.argsort(ed["m"][selected], kind="stable")
    pm, pw, po = (ed[c][selected][order] for c in ("m", "w", "offset_s"))
    outputs, snapshots = {key: [] for key in paths}, []
    for hour in range(s - s % step, e, step):
        a, b = np.searchsorted(created, [max(s, hour), min(e, hour + step)])
        if a == b:
            continue
        B, _, _, graph_stats = history_graph(ed, hour, window, hub_max, n_wallets, len(tok))
        scores, stats = wallet_centrality(B, iterations, tolerance)
        pa, pb = np.searchsorted(pm, [a, b])
        targets = np.arange(a, b)
        for t in CHECKPOINTS:
            visible = po[pa:pb] <= t
            for method, values in scores.items():
                frame = aggregate_ranks(targets, creators, pm[pa:pb][visible], pw[pa:pb][visible],
                                        po[pa:pb][visible], values, method)
                frame["mint"] = tok.mint.to_numpy()[frame.index]
                outputs[method, t].append(frame.reset_index(drop=True))
        snapshots.append({"hour": hour, "targets": int(b - a), **graph_stats, **stats})
        if len(snapshots) % 24 == 1:
            print(f"{datetime.fromtimestamp(hour, timezone.utc).isoformat()}: "
                  f"{B.nnz:,} edges, {time.monotonic() - started:.0f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, frames in outputs.items():
        pd.concat(frames, ignore_index=True).to_parquet(paths[key], index=False)
    report = {"method": "past-only bipartite PageRank and HITS wallet-hub features",
              "start": start, "end_exclusive": end, "window_days": window_days,
              "hub_max": hub_max, "step_hours": 1, "iterations_max": iterations, "outcome_seeded": False,
              "tolerance": tolerance, "pagerank_damping": 0.85,
              "normalization": "mean 1 over active historical wallets; unseen wallets 0",
              "tokens_sha256": file_sha256(tokens), "implementation_sha256": file_sha256(Path(__file__)),
              "outputs": [{"method": method, "checkpoint_s": t, "file": path.name}
                          for (method, t), path in paths.items()],
              "elapsed_seconds": time.monotonic() - started, "snapshots": snapshots}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True, help="Exclusive target creation-date end")
    ap.add_argument("--tokens", type=Path, default=OUT / "tokens.parquet")
    ap.add_argument("--trades-dir", type=Path, default=TRADES_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--window-days", type=float, default=7)
    ap.add_argument("--hub-max", type=int, default=2000)
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--tolerance", type=float, default=1e-7)
    ap.add_argument("--unlock-test", action="store_true")
    a = ap.parse_args()
    run(a.start, a.end, a.tokens, a.trades_dir, a.out_dir, a.window_days,
        a.hub_max, a.iterations, a.tolerance, a.unlock_test)


if __name__ == "__main__":
    main()
