"""Freeze the official TV5 crawl, compare on matched validation, and export the eight score files."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
CRAWL = PROC / "tv5_official_metadata"
UPSTREAM = CRAWL / "upstream_main"
WORK = CRAWL / "official_model_run"
EXPERIMENTS = ROOT / "experiments"
MODEL = "gbt_walletprop_content"
BASE = "gbt_walletprop"
GRAPH_SUFFIX = "_mature_l2_exclude"
AVAILABILITY = "content_metadata_available"
SEEDS = (0, 1, 2)
SCORE_COLUMNS = [f"score_s{seed}" for seed in SEEDS]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def upstream_code() -> str:
    override = os.environ.get("TV5_UPSTREAM")
    code_root = Path(override).expanduser().resolve() if override else (UPSTREAM if UPSTREAM.is_dir() else ROOT)
    if not (code_root / "src/models/gbt.py").is_file():
        raise ValueError(f"The TV5 scoring source is missing at {code_root}")
    sys.path.insert(0, str(code_root))
    from src.models import gbt

    if "drop" not in getattr(gbt, "AMB_MODES", ()):
        raise ValueError("TV5 requires the official GBT history modes; set TV5_UPSTREAM to the team checkout")
    return subprocess.check_output(["git", "-C", str(code_root), "rev-parse", "HEAD"], text=True).strip()


def filenames(checkpoints) -> list[str]:
    return [name for t in checkpoints for name in (
        f"features_{t}s.parquet", f"graph_feats_{t}s_k1{GRAPH_SUFFIX}.parquet", f"content_feats_{t}s.parquet",
    )]


def check_input_schemas(checkpoints) -> None:
    for t in checkpoints:
        name = f"features_{t}s.parquet"
        dev = set(pq.read_schema(PROC / "dev" / name).names)
        final = set(pq.read_schema(PROC / "final" / name).names)
        if "label" not in dev or "label" in final or not {"mint", "created_ts", "open_t", "exclude"} <= final:
            raise ValueError(f"Unexpected official dev/final feature schemas at {t}s")
        for bundle in ("dev", "final"):
            graph = PROC / bundle / f"graph_feats_{t}s_k1{GRAPH_SUFFIX}.parquet"
            content = PROC / bundle / f"content_feats_{t}s.parquet"
            if "mint" not in pq.read_schema(graph).names or AVAILABILITY not in pq.read_schema(content).names:
                raise ValueError(f"Missing graph or content columns at {bundle}/{t}s")
            if pq.read_metadata(content).num_rows != pq.read_metadata(PROC / bundle / "tokens.parquet").num_rows:
                raise ValueError(f"Content and token row counts disagree at {bundle}/{t}s")


def load_features(gbt, t: int, root: Path, *, keep_uri_when_missing: bool = False
                  ) -> tuple[pd.DataFrame, list[str], pd.Series]:
    table = gbt.load_table(t, graph_k=1, graph_suffix=GRAPH_SUFFIX, extra=("content",), out=root)
    if not table.mint.is_unique or not table[AVAILABILITY].isin([0, 1]).all():
        raise ValueError(f"Invalid mint keys or metadata flags at {t}s in {root}")
    covered = table.pop(AVAILABILITY).eq(1)
    content = [name for name in table if name.startswith("content_")]
    if not content:
        raise ValueError(f"No content predictors at {t}s in {root}")
    numeric = table[content].astype(float)
    masked = content
    if keep_uri_when_missing:
        # These fields come from creation records and earlier names, independent of the downloaded JSON.
        masked = [name for name in content if not name.startswith("content_host_")
                  and name != "content_name_template_matches_24h"]
    numeric[masked] = numeric[masked].where(covered, np.nan, axis=0)
    table[content] = numeric
    return table, content, covered


def preflight(api_revision: str) -> None:
    from src.config import CHECKPOINTS, SPLITS
    from src.models import gbt

    check_input_schemas(CHECKPOINTS)
    t = CHECKPOINTS[0]
    table, columns, covered = load_features(gbt, t, PROC / "dev")
    parts = gbt.split(table.assign(metadata=covered), SPLITS)
    val = parts["val"]
    if parts["train"].label.nunique() != 2 or val.loc[val.metadata, "label"].nunique() != 2:
        raise ValueError("Train and matched validation need both labels")
    no_content = set(gbt.feature_cols(table, columns))
    with_content = set(gbt.feature_cols(table))
    if with_content - no_content != set(columns):
        raise ValueError("The compared groups must differ only in content predictors")
    record = {"code_revision": api_revision, "checkpoint_s": t, "train_tokens": len(parts["train"]),
              "validation_tokens": len(val), "validation_with_metadata": int(val.metadata.sum()),
              "development_test_tokens": len(parts["test"]), "prepared_at": utc_now()}
    write_json(WORK / "preflight.json", record)
    print(json.dumps(record), flush=True)


def wait_for_snapshot(checkpoints, interval: int) -> Path:
    snapshot = WORK / "snapshot"
    if (snapshot / "input_manifest.json").is_file():
        return snapshot
    cohort_size = len(pd.read_parquet(CRAWL / "queue.parquet", columns=["cid_path"], filters=[("priority", ">", 0)]))
    while True:
        with (CRAWL / "run.lock").open("a") as crawl_lock:
            try:
                fcntl.flock(crawl_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                running = True
            else:
                running = False
            progress = json.loads((CRAWL / "progress.json").read_text())
            counts = progress["scoring_cohort_keys"]
            if sum(counts.values()) != cohort_size:
                raise ValueError("The crawl progress does not account for all official scoring-cohort keys")
            pending = counts.get("pending", 0)
            if not running and pending == 0:
                check_input_schemas(checkpoints)
                with TemporaryDirectory(prefix="snapshot-", dir=WORK) as temporary:
                    staged = Path(temporary) / "snapshot"
                    manifest = {"crawl": progress, "frozen_at": utc_now(), "files": {}}
                    for bundle in ("dev", "final"):
                        (staged / bundle).mkdir(parents=True)
                        for name in filenames(checkpoints):
                            source = (PROC / bundle / name).resolve(strict=True)
                            target = staged / bundle / name
                            os.link(source, target)
                            manifest["files"][f"{bundle}/{name}"] = digest(target)
                    for name in ("coverage.csv", "final_cohorts.parquet"):
                        os.link(CRAWL / name, staged / name)
                        manifest["files"][name] = digest(staged / name)
                    write_json(staged / "input_manifest.json", manifest)
                    staged.rename(snapshot)
                return snapshot
        print(f"[{utc_now()}] waiting for crawler: {pending:,} scoring-cohort keys pending in latest export; "
              f"crawler active: {running}", flush=True)
        time.sleep(interval)


def read_verified(path: Path, split_names: set[str], expected_rows: int) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if len(df) != expected_rows or not df.mint.is_unique or set(df.split) != split_names:
        raise ValueError(f"Unexpected split composition or token count in {path}")
    scores = df[SCORE_COLUMNS].to_numpy()
    if not df.open_t.eq(1).all() or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError(f"Invalid predictions in {path}")
    final = df.split.eq("final")
    if not df.loc[final, "label"].isna().all() or df.loc[~final, "label"].isna().any():
        raise ValueError(f"Label layout is inconsistent with splits in {path}")
    return df


def add_scores(df: pd.DataFrame, gbt_model: dict, fields: list[str], name: str) -> None:
    model = gbt_model["model"]
    if gbt_model["cols"] != fields or any(column not in df for column in fields):
        raise ValueError(f"Frozen model features differ from the scoring table for {name}")
    df[name] = model.predict_proba(df[fields])[:, 1]


def train_checkpoint(t: int, snapshot: Path) -> None:
    from src import preds
    from src.config import SPLITS
    from src.eval import best_threshold
    from src.evaluate import B_DEFAULT, paired_bootstrap
    from src.models import gbt

    completed = WORK / f"trained_{t}s"
    if completed.exists():
        return
    development = {split: SPLITS[split] for split in ("train", "val")}
    table, content, covered = load_features(gbt, t, snapshot / "dev")
    parts = gbt.split(table.assign(metadata=covered), SPLITS)
    matched = parts["val"].loc[lambda d: d.metadata].drop(columns="metadata").reset_index(drop=True)
    training = parts["train"].drop(columns="metadata")
    if training.label.nunique() != 2 or matched.label.nunique() != 2:
        raise ValueError(f"Train and matched validation need both labels at {t}s")
    coverage = pd.read_csv(snapshot / "coverage.csv").set_index(["split", "checkpoint_s"])
    coverage_counts = coverage.loc[("validation", t)]
    if (len(parts["val"]), len(matched)) != (coverage_counts.eligible_tokens, coverage_counts.metadata_tokens):
        raise ValueError(f"The validation comparison does not match the exported coverage at {t}s")
    cohort = pd.concat([training, matched], ignore_index=True)
    predictions = {}
    configurations = {}
    with TemporaryDirectory(prefix=f"train-{t}s-", dir=WORK) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        models_dir, preds_dir = gbt.MODELS_DIR, preds.PREDS_DIR
        gbt.MODELS_DIR = stage / "models"
        preds.PREDS_DIR = stage / "preds"
        try:
            for variant, dropped in ((BASE, content), (MODEL, ())):
                print(f"[{t}s] fitting {variant}: {len(training):,} train, {len(matched):,} matched validation",
                      flush=True)
                result = gbt.fit_report(cohort, t, development, seeds=SEEDS, preds_name=variant, drop_cols=dropped)
                pred = preds.read(variant, t)
                pd.testing.assert_frame_equal(pred[["mint", "label", "created_ts"]],
                                              matched[["mint", "label", "created_ts"]], check_dtype=False)
                if not pred.split.eq("val").all():
                    raise ValueError("The comparison must only score its matched validation cohort")
                predictions[variant] = pred[SCORE_COLUMNS].mean(axis=1).to_numpy()
                configurations[variant] = {
                    "features": result["features"],
                    "runs": [{k: run[k] for k in ("seed", "params", "n_iter")} for run in result["runs"]],
                }
            dev = pd.concat([parts[s].drop(columns="metadata").assign(split=s) for s in ("val", "test")],
                            ignore_index=True)
            for seed, score_col in zip(SEEDS, SCORE_COLUMNS):
                saved = joblib.load(gbt.MODELS_DIR / MODEL / f"{t}s_s{seed}.joblib")
                add_scores(dev, saved, configurations[MODEL]["features"], score_col)
            val = dev.loc[dev.split.eq("val")]
            threshold = float(best_threshold(val.label.to_numpy().astype(int), val[SCORE_COLUMNS].mean(axis=1).to_numpy()))
            preds.write(dev, f"{MODEL}_dev", t)
            dev_path = preds.path(f"{MODEL}_dev", t)
            read_verified(dev_path, {"val", "test"}, len(dev))
        finally:
            gbt.MODELS_DIR, preds.PREDS_DIR = models_dir, preds_dir
        statistics = paired_bootstrap(matched.label.to_numpy(), predictions[BASE], predictions[MODEL],
                                      matched.created_ts.to_numpy() // 3600, B_DEFAULT, np.random.default_rng(t))
        for key in ("ap_base", "ap_new", "delta", "ci_low", "ci_high", "p_two"):
            if not np.isfinite(statistics[key]):
                raise ValueError(f"Undefined validation statistic {key} at {t}s")
        write_json(stage / "validation.json", {"checkpoint_s": t, "matched_validation": len(matched),
                   "positives": int(matched.label.sum()), "dev_rows": len(dev), "validation_threshold": threshold,
                   "dev_fingerprint": digest(dev_path), "models": configurations,
                   "selected_model_sha256": {str(seed): digest(stage / "models" / MODEL / f"{t}s_s{seed}.joblib")
                                              for seed in SEEDS},
                   "comparison": {key: statistics[key] for key in ("ap_base", "ap_new", "delta", "ci_low", "ci_high", "p_two", "B")}})
        stage.rename(completed)


def freeze_configuration(checkpoints, snapshot: Path, code_revision: str) -> dict:
    from src.config import FINAL, SPLITS
    from src.evaluate import holm

    destination = WORK / "frozen_model.json"
    input_sha = digest(snapshot / "input_manifest.json")
    if destination.exists():
        frozen = json.loads(destination.read_text())
        if frozen["input_sha256"] != input_sha or frozen["code_revision"] != code_revision:
            raise ValueError("The frozen model does not match the current inputs or pinned code")
        return frozen
    rows = [json.loads((WORK / f"trained_{t}s/validation.json").read_text()) for t in checkpoints]
    for row, adjusted in zip(rows, holm([row["comparison"]["p_two"] for row in rows])):
        row["comparison"]["p_holm"] = adjusted
    frozen = {"model": MODEL, "graph_suffix": GRAPH_SUFFIX, "code_revision": code_revision,
              "input_sha256": input_sha, "dev_splits": SPLITS, "final_score_range": FINAL["test"],
              "seeds": list(SEEDS), "frozen_at": utc_now(), "checkpoints": rows}
    write_json(destination, frozen)
    return frozen


def score_checkpoint(config: dict, snapshot: Path, score_range: tuple[str, str]) -> int:
    from src import preds
    from src.lock import require_unlock
    from src.models import gbt

    t = config["checkpoint_s"]
    stage = WORK / f"trained_{t}s"
    dev_path = stage / "preds" / f"{MODEL}_dev_{t}s.parquet"
    if digest(dev_path) != config["dev_fingerprint"]:
        raise ValueError(f"The frozen dev predictions changed at {t}s")
    dev = read_verified(dev_path, {"val", "test"}, config["dev_rows"])
    final_path = stage / "preds" / f"{MODEL}_final_{t}s.parquet"
    expected = pd.read_parquet(snapshot / "final_cohorts.parquet", columns=["mint", "checkpoint_s"])
    expected_mints = pd.Index(expected.loc[expected.checkpoint_s.eq(t), "mint"])
    if not expected_mints.is_unique or expected_mints.empty:
        raise ValueError(f"Unexpected final mint cohort at {t}s")
    if not final_path.exists():
        require_unlock(*gbt.day_range(score_range), True, f"official TV5 scoring at {t}s")
        table, _, _ = load_features(gbt, t, snapshot / "final")
        if "label" in table:
            raise ValueError("The final scoring table must not contain labels")
        final = gbt.split(table, {"final": score_range})["final"].assign(split="final")
        if not pd.Index(final.mint).sort_values().equals(expected_mints.sort_values()):
            raise ValueError(f"Final scoring mints do not match the official cohort at {t}s")
        for seed, col in zip(SEEDS, SCORE_COLUMNS):
            model_file = stage / "models" / MODEL / f"{t}s_s{seed}.joblib"
            if digest(model_file) != config["selected_model_sha256"][str(seed)]:
                raise ValueError(f"Frozen model file changed at {t}s, seed {seed}")
            add_scores(final, joblib.load(model_file), config["models"][MODEL]["features"], col)
        joined = pd.concat([dev.loc[dev.split.eq("val")], final], ignore_index=True)
        previous = preds.PREDS_DIR
        try:
            with TemporaryDirectory(prefix="score-", dir=stage) as temporary:
                preds.PREDS_DIR = Path(temporary)
                preds.write(joined, f"{MODEL}_final", t)
                pending = preds.path(f"{MODEL}_final", t)
                read_verified(pending, {"val", "final"}, len(joined))
                pending.replace(final_path)
        finally:
            preds.PREDS_DIR = previous
        print(f"[{t}s] scored {len(final):,} official final tokens with the frozen models", flush=True)
    out = read_verified(final_path, {"val", "final"}, int(dev.split.eq("val").sum()) + len(expected_mints))
    pd.testing.assert_frame_equal(out[out.split.eq("val")].reset_index(drop=True),
                                  dev[dev.split.eq("val")].reset_index(drop=True), check_dtype=False)
    if not pd.Index(out.loc[out.split.eq("final"), "mint"]).sort_values().equals(expected_mints.sort_values()):
        raise ValueError(f"Saved final predictions use unexpected mints at {t}s")
    return len(expected_mints)


def publish(frozen: dict, rows: dict[int, int], snapshot: Path) -> None:
    folder = EXPERIMENTS / "preds"
    folder.mkdir(parents=True, exist_ok=True)
    deliverables = []
    for config in frozen["checkpoints"]:
        t = config["checkpoint_s"]
        for part, count in (("dev", config["dev_rows"]), ("final", rows[t])):
            name = f"{MODEL}_{part}_{t}s.parquet"
            source = WORK / f"trained_{t}s" / "preds" / name
            target = folder / name
            sha = digest(source)
            if target.exists() and digest(target) != sha:
                raise ValueError(f"Refusing to replace an existing prediction file: {target}")
            deliverables.append((source, target, sha, count, part))
    for source, target, _, _, _ in deliverables:
        if not target.exists():
            os.link(source, target)
    for _, target, sha, _, _ in deliverables:
        if digest(target) != sha:
            raise ValueError(f"Published prediction file differs from the verified file: {target}")
    comparison = []
    for row in frozen["checkpoints"]:
        comparison.append({"checkpoint_s": row["checkpoint_s"], "matched_validation": row["matched_validation"],
                           "positives": row["positives"], **row["comparison"]})
    pd.DataFrame(comparison).to_csv(EXPERIMENTS / "tv5_official_validation.csv", index=False)
    coverage = pd.read_csv(snapshot / "coverage.csv")
    table_lines = ["| Mốc | Token val | PR-AUC đồ thị | PR-AUC đồ thị + metadata | Δ | KTC 95% |", "|---|---:|---:|---:|---:|---|"]
    for item in comparison:
        table_lines.append(f"| {item['checkpoint_s']}s | {item['matched_validation']:,} | {item['ap_base']:.4f} | "
                           f"{item['ap_new']:.4f} | {item['delta']:+.4f} | "
                           f"[{item['ci_low']:+.4f}, {item['ci_high']:+.4f}] |")
    coverage_lines = ["| Tập | Mốc | Có metadata | Đủ điều kiện | Độ phủ |", "|---|---:|---:|---:|---:|"]
    for row in coverage.itertuples(index=False):
        coverage_lines.append(f"| {row.split} | {row.checkpoint_s}s | {row.metadata_tokens:,} | "
                              f"{row.eligible_tokens:,} | {row.coverage_pct:.2f}% |")
    report_path = EXPERIMENTS / "tv5_official_results.md"
    if not report_path.exists():
        report_path.write_text("\n".join([
            "# TV5 Web Mining", "", "## Crawler và độ phủ", "",
            "Độ phủ là tỷ lệ token có metadata hợp lệ trong số token còn mở, đủ điều kiện và có đặc trưng đồ thị.",
            "", *coverage_lines, "", "## So sánh trên validation", "",
            "Hai bản GBT dùng cùng tập train và cùng các token validation có metadata. Khoảng tin cậy tính bằng "
            "bootstrap ghép cặp theo khối một giờ.", "", *table_lines, "", "## Dự đoán final", "",
            "Bản GBT + đồ thị + metadata dùng cấu hình đã chốt trên dev. File final có điểm validation để chọn "
            "ngưỡng theo quy ước nhóm và điểm final chưa gắn nhãn.", "",
        ]))
    write_json(WORK / "complete.json", {"completed_at": utc_now(), "frozen_model": str(WORK / "frozen_model.json"),
               "files": [{"path": str(target), "sha256": sha, "rows": count, "split": part}
                         for _, target, sha, count, part in deliverables]})


def check_existing_deliverables(checkpoints) -> None:
    for t in checkpoints:
        for part in ("dev", "final"):
            name = f"{MODEL}_{part}_{t}s.parquet"
            published = EXPERIMENTS / "preds" / name
            staged = WORK / f"trained_{t}s" / "preds" / name
            if published.is_file() and (not staged.is_file() or digest(published) != digest(staged)):
                raise ValueError(f"An existing prediction file was not produced by this run: {published}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "when-ready"))
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.poll_seconds < 1:
        parser.error("--poll-seconds must be positive")
    WORK.mkdir(parents=True, exist_ok=True)
    revision = upstream_code()
    if args.command == "preflight":
        preflight(revision)
        return
    from src.config import CHECKPOINTS

    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_existing_deliverables(CHECKPOINTS)
        snapshot = wait_for_snapshot(CHECKPOINTS, args.poll_seconds)
        for t in CHECKPOINTS:
            train_checkpoint(t, snapshot)
        frozen = freeze_configuration(CHECKPOINTS, snapshot, revision)
        score_range = tuple(frozen["final_score_range"])
        counts = {row["checkpoint_s"]: score_checkpoint(row, snapshot, score_range) for row in frozen["checkpoints"]}
        publish(frozen, counts, snapshot)
        print(f"[{utc_now()}] verified and published four dev and four final files", flush=True)


if __name__ == "__main__":
    main()
