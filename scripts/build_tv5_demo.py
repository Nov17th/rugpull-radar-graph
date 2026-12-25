"""Build a self-contained presentation demo from frozen Web Mining validation predictions."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts import run_tv5_official as tv5

TEMPLATE = tv5.ROOT / "demo/tv5_content.html"
CHECKPOINTS = (0, 30, 60, 300)
FLAGS = {"description": "Mô tả", "x": "X", "website": "Website", "telegram": "Telegram"}
HOSTS = {"ipfs_io": "ipfs.io", "j7tracker": "j7tracker", "uxento": "Uxento",
         "rapidlaunch": "RapidLaunch", "other_ipfs": "IPFS khác", "other_http": "HTTP khác",
         "inline": "JSON nhúng", "unknown": "URI không nhận dạng được"}


def by_mint(table: pd.DataFrame) -> pd.DataFrame:
    indexed = table.set_index("mint")
    if not indexed.index.is_unique:
        raise ValueError("The replay requires one row per mint")
    return indexed


def read_predictions(t: int) -> pd.DataFrame:
    from src.config import SPLITS
    from src.models.gbt import day_range

    name = f"{tv5.MODEL}_dev_{t}s.parquet"
    data = pd.read_parquet(tv5.EXPERIMENTS / "preds" / name)
    validation = by_mint(data.loc[data.split.eq("val")])
    lo, hi = day_range(SPLITS["val"])
    if not validation.created_ts.between(lo, hi, inclusive="left").all() or not validation.label.isin([0, 1]).all():
        raise ValueError(f"The demo requires valid development validation rows at {t}s")
    return validation.sort_values(["created_ts", "label"])


def choose_cases(predictions, content: pd.DataFrame) -> pd.DataFrame:
    common = set.intersection(*(set(pred.index) for pred in predictions.values()))
    first = predictions[0].loc[lambda df: df.index.isin(common)].join(content[[tv5.AVAILABILITY]], validate="one_to_one")
    first = first.reset_index().sort_values(["created_ts", "mint"]).set_index("mint")
    selections = []
    for available, label, title in ((1, 1, "Có metadata · sống sót"), (1, 0, "Có metadata · không sống sót"),
                                    (0, None, "Thiếu metadata")):
        candidates = first[first[tv5.AVAILABILITY].eq(available)]
        if label is not None:
            candidates = candidates[candidates.label.eq(label)]
        if candidates.empty:
            raise ValueError(f"No validation token open at all four checkpoints for {title}")
        selections.append(candidates.head(1).assign(title=title))
    selected = pd.concat(selections)
    if not selected.index.is_unique:
        raise ValueError("Demo cases must be distinct validation mints")
    return selected


def scores_for(t, cases, validation, snapshot):
    from src.models import gbt

    table, _, _ = tv5.load_features(gbt, t, snapshot / "dev")
    selected = by_mint(table).loc[cases.index]
    stage = tv5.WORK / f"trained_{t}s"
    baseline = []
    content = []
    for seed in tv5.SEEDS:
        for variant, scores in ((tv5.BASE, baseline), (tv5.MODEL, content)):
            saved = joblib.load(stage / "models" / variant / f"{t}s_s{seed}.joblib")
            scores.append(saved["model"].predict_proba(selected[saved["cols"]])[:, 1])
    np.testing.assert_allclose(np.asarray(content).T, validation.loc[cases.index, tv5.SCORE_COLUMNS].to_numpy(),
                               atol=1e-12, rtol=0)
    graph = pd.read_parquet(snapshot / "dev" / f"graph_feats_{t}s_k1{tv5.GRAPH_SUFFIX}.parquet",
                            columns=["mint", "g_n_known", "g_buy_known_share"]).set_index("mint")
    data = graph.loc[cases.index].copy()
    data["graphScore"] = np.asarray(baseline).mean(axis=0)
    data["contentScore"] = np.asarray(content).mean(axis=0)
    return data


def build(snapshot: Path) -> dict:
    predictions = {t: read_predictions(t) for t in CHECKPOINTS}
    fields = ["mint", tv5.AVAILABILITY, "content_name_template_matches_24h",
              *(f"content_has_{flag}" for flag in FLAGS), *(f"content_host_{host}" for host in HOSTS)]
    content = pd.read_parquet(snapshot / "dev/content_feats_0s.parquet", columns=fields).set_index("mint")
    cases = choose_cases(predictions, content)
    scores = {t: scores_for(t, cases, predictions[t], snapshot) for t in CHECKPOINTS}
    checks = json.loads((tv5.WORK / "report_checks.json").read_text())
    p95 = {int(row["t"]): row["p95_ms"] for row in checks["local_replay"]}
    items = []
    for mint, case in cases.iterrows():
        info = content.loc[mint]
        available = bool(info[tv5.AVAILABILITY])
        host = next(HOSTS[key] for key in HOSTS if info[f"content_host_{key}"] == 1)
        steps = []
        for t in CHECKPOINTS:
            row = scores[t].loc[mint]
            steps.append({"t": t, "scoreGraph": float(row.graphScore), "scoreContent": float(row.contentScore),
                          "knownWallets": int(row.g_n_known) if pd.notna(row.g_n_known) else None,
                          "knownBuyerFraction": float(row.g_buy_known_share) if pd.notna(row.g_buy_known_share) else None,
                          "p95": p95[t]})
        items.append({"mint": mint, "title": case.title, "label": int(case.label),
                      "date": pd.Timestamp(case.created_ts, unit="s", tz="UTC").strftime("%d/%m/%Y %H:%M:%S UTC"),
                      "available": available, "host": host,
                      "signals": {title: bool(info[f"content_has_{key}"]) if available else None
                                  for key, title in FLAGS.items()},
                      "templateMatches": int(info.content_name_template_matches_24h) if available else None,
                      "steps": steps})
    return {"checkpoints": list(CHECKPOINTS), "cases": items}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=tv5.EXPERIMENTS / "tv5_demo.html")
    args = ap.parse_args()
    revision = tv5.upstream_code()
    frozen = json.loads((tv5.WORK / "frozen_model.json").read_text())
    if revision != frozen["code_revision"]:
        raise ValueError("Use the same official code checkout as the frozen TV5 model")
    snapshot = tv5.WORK / "snapshot"
    payload = json.dumps(build(snapshot), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("__TV5_DATA__") != 1:
        raise ValueError("Unexpected TV5 demo template")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = args.out.with_suffix(".tmp")
    stage.write_text(template.replace("__TV5_DATA__", payload), encoding="utf-8")
    stage.replace(args.out)
    print(f"Wrote {args.out} with 3 validation tokens and verified batch score parity", flush=True)


if __name__ == "__main__":
    main()
