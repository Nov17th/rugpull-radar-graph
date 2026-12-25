"""Kafka → Spark → Elasticsearch replay of TV5 checkpoint-ready records.

The frozen dev feature snapshot is the lookup source. This measures the
scoring and serving path, with new inferences, from Kafka publication to the
Elasticsearch bulk acknowledgement. It does not time feature computation.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import run_tv5_official as tv5
from scripts.build_tv5_demo import by_mint

CHECKPOINTS = (0, 30, 60, 300)
TOLERANCE = 1e-12


def load_inputs(day):
    revision = tv5.upstream_code()
    frozen = json.loads((tv5.WORK / "frozen_model.json").read_text())
    if revision != frozen["code_revision"] or list(CHECKPOINTS) != [row["checkpoint_s"] for row in frozen["checkpoints"]]:
        raise ValueError("Replay requires the frozen TV5 code and checkpoints")
    if not date.fromisoformat(frozen["dev_splits"]["val"][0]) <= day < date.fromisoformat(frozen["dev_splits"]["val"][1]):
        raise ValueError("Only a day in the official validation window may be replayed")
    from src.models import gbt

    midnight = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
    lo, hi = int(midnight.timestamp()), int((midnight + timedelta(days=1)).timestamp())
    features, references, models = {}, {}, {}
    events = []
    manifest = json.loads((tv5.WORK / "complete.json").read_text())
    hashes = {Path(row["path"]).name: row["sha256"] for row in manifest["files"] if row["split"] == "dev"}
    snapshot = tv5.WORK / "snapshot/dev"
    for t in CHECKPOINTS:
        stage = tv5.WORK / f"trained_{t}s"
        model_hashes = json.loads((stage / "validation.json").read_text())["selected_model_sha256"]
        models[t] = []
        for seed in tv5.SEEDS:
            path = stage / "models" / tv5.MODEL / f"{t}s_s{seed}.joblib"
            if tv5.digest(path) != model_hashes[str(seed)]:
                raise ValueError(f"Frozen model checksum mismatch at {t}s, seed {seed}")
            models[t].append(joblib.load(path))
        table, _, _ = tv5.load_features(gbt, t, snapshot)
        fields = list(dict.fromkeys(col for model in models[t] for col in model["cols"]))
        selected = by_mint(table[table.created_ts.between(lo, hi, inclusive="left")])
        features[t] = selected[fields].copy()
        events.extend((int(ts) + t, mint, t) for mint, ts in selected.created_ts.items())
        path = tv5.EXPERIMENTS / "preds" / f"{tv5.MODEL}_dev_{t}s.parquet"
        if tv5.digest(path) != hashes[path.name]:
            raise ValueError(f"Frozen batch prediction checksum mismatch at {t}s")
        ref = pd.read_parquet(path, columns=["mint", "split", "created_ts", *tv5.SCORE_COLUMNS])
        references[t] = by_mint(ref[ref.split.eq("val") & ref.created_ts.between(lo, hi, inclusive="left")])[tv5.SCORE_COLUMNS]
        if set(references[t].index) != set(features[t].index):
            raise ValueError(f"Feature and batch cohorts differ at {t}s")
        print(f"{t}s: {len(selected):,} checkpoint events", flush=True)
    return sorted(events), features, models, references


def es_json(endpoint, method, route, body=None, mime="application/json"):
    req = Request(endpoint.rstrip("/") + route, data=body, method=method,
                  headers={"Content-Type": mime})
    with urlopen(req, timeout=90) as response:
        return json.load(response)


def publish(kafka, topic, events, speed):
    from confluent_kafka import Producer

    failures = []
    client = Producer({"bootstrap.servers": kafka, "enable.idempotence": True,
                       "linger.ms": 10, "message.timeout.ms": 60000})

    def delivered(error, _message):
        if error is not None:
            failures.append(str(error))

    start = time.monotonic()
    first = events[0][0]
    for ready_ts, mint, checkpoint in events:
        due = start + (ready_ts - first) / speed
        delay = due - time.monotonic()
        if delay > 0.005:
            time.sleep(delay)
        payload = json.dumps({"mint": mint, "checkpoint": checkpoint, "ready_ts": ready_ts,
                              "sent_ms": time.time_ns() / 1e6})
        client.produce(topic, key=mint, value=payload, on_delivery=delivered)
        client.poll(0)
    remaining = client.flush(60)
    if failures or remaining:
        raise RuntimeError(f"Kafka publish failed: {failures[:3]}, {remaining} undelivered")
    print(f"Kafka acknowledged {len(events):,} records", flush=True)


def execute(args):
    from confluent_kafka.admin import AdminClient, NewTopic
    from pyspark.sql import SparkSession, functions as F

    events, features, models, references = load_inputs(args.day)
    if not events:
        raise ValueError("Validation replay has no eligible events")
    run = f"tv5-speed-{args.day:%Y%m%d}-{uuid4().hex[:8]}"
    topic = index = run
    args.out.mkdir(parents=True, exist_ok=True)
    admin = AdminClient({"bootstrap.servers": args.kafka})
    admin.create_topics([NewTopic(topic, 3, 1)], operation_timeout=20)[topic].result()
    mapping = {"mappings": {"properties": {"mint": {"type": "keyword"},
                                           "checkpoint": {"type": "integer"},
                                           "score": {"type": "double"}}}}
    es_json(args.elastic, "PUT", f"/{index}", json.dumps(mapping).encode())
    spark = (SparkSession.builder.appName(run)
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "3").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    completed = defaultdict(dict)
    counts = defaultdict(int)

    def score_batch(batch, batch_id):
        records = batch.collect()
        if not records:
            return
        grouped = defaultdict(list)
        for row in records:
            grouped[row.checkpoint].append(row)
        docs = []
        for t, rows in grouped.items():
            mints = [row.mint for row in rows]
            frame = features[t].loc[mints]
            with threadpool_limits(limits=2):
                result = np.column_stack([m["model"].predict_proba(frame[m["cols"]])[:, 1]
                                          for m in models[t]])
            for row, scores in zip(rows, result, strict=True):
                doc = {"mint": row.mint, "checkpoint": t, "ready_ts": row.ready_ts,
                       "sent_ms": row.sent_ms, "kafka_ms": row.kafka_ms, "score": float(scores.mean()),
                       **dict(zip(tv5.SCORE_COLUMNS, map(float, scores), strict=True))}
                docs.append(doc)
        lines = []
        for doc in docs:
            lines.extend((json.dumps({"index": {"_id": f"{doc['mint']}:{doc['checkpoint']}"}}, separators=(",", ":")),
                          json.dumps(doc, allow_nan=False, separators=(",", ":"))))
        response = es_json(args.elastic, "POST", f"/{index}/_bulk",
                           ("\n".join(lines) + "\n").encode(), "application/x-ndjson")
        ack_ms = time.time_ns() / 1e6
        if response["errors"] or len(response["items"]) != len(docs):
            errors = [item["index"] for item in response["items"] if item["index"]["status"] >= 300]
            raise RuntimeError(f"Elasticsearch bulk failed: {errors[:3]}")
        for doc in docs:
            t = doc["checkpoint"]
            completed[t][doc["mint"]] = (*[doc[c] for c in tv5.SCORE_COLUMNS], ack_ms - doc["sent_ms"])
            counts[t] += 1
        print(f"Spark batch {batch_id}: Elasticsearch acknowledged {len(docs):,}, total {sum(counts.values()):,}",
              flush=True)

    stream = (spark.readStream.format("kafka")
              .option("kafka.bootstrap.servers", args.kafka).option("subscribe", topic)
              .option("startingOffsets", "earliest").option("maxOffsetsPerTrigger", 5000).load())
    parsed = stream.select(
        F.from_json(F.col("value").cast("string"), "mint STRING, checkpoint INT, ready_ts LONG, sent_ms DOUBLE").alias("event"),
        F.unix_millis("timestamp").alias("kafka_ms"),
    ).select("event.*", "kafka_ms")
    query = (parsed.writeStream.foreachBatch(score_batch)
             .option("checkpointLocation", str(args.out / run / "spark-checkpoint"))
             .trigger(processingTime="1 second").start())
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            producer = pool.submit(publish, args.kafka, topic, events, args.speed)
            deadline = time.monotonic() + max(240, 86400 / args.speed + 180)
            while sum(counts.values()) < len(events):
                if producer.done():
                    producer.result()
                if not query.isActive:
                    raise RuntimeError(f"Spark query stopped: {query.exception()}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Received {sum(counts.values())} of {len(events)} scores")
                time.sleep(0.5)
            producer.result()
    finally:
        query.stop()
        spark.stop()
    es_json(args.elastic, "POST", f"/{index}/_refresh")
    observed = es_json(args.elastic, "GET", f"/{index}/_count")["count"]
    if observed != len(events):
        raise ValueError(f"Elasticsearch contains {observed} of {len(events)} expected unique scores")
    rows = []
    for t in CHECKPOINTS:
        actual = pd.DataFrame.from_dict(completed[t], orient="index", columns=[*tv5.SCORE_COLUMNS, "ms"])
        ref = references[t]
        if set(ref.index) != set(actual.index) or counts[t] != len(ref):
            raise ValueError(f"Streaming coverage or uniqueness failed at {t}s")
        delta = np.abs(actual.loc[ref.index, tv5.SCORE_COLUMNS].to_numpy() - ref.to_numpy())
        row = {"checkpoint_s": t, "stream_rows": len(actual), "matched_all_seeds": int((delta <= TOLERANCE).all(axis=1).sum()),
               "max_abs_score_delta": float(delta.max()), "p50_ms": float(actual.ms.quantile(0.5)),
               "p95_ms": float(actual.ms.quantile(0.95))}
        rows.append(row)
        print(row, flush=True)
    report = {"run": run, "validation_day_utc": args.day.isoformat(), "replay_speed": args.speed,
              "latency_boundary": "checkpoint_ready_kafka_send_to_elasticsearch_bulk_ack",
              "feature_source": "frozen_tv5_dev_checkpoint_features", "score_tolerance": TOLERANCE,
              "rows": rows}
    tv5.write_json(args.out / "tv5_speed_replay.json", report)
    if any(row["matched_all_seeds"] != row["stream_rows"] for row in rows):
        raise ValueError("Streaming score parity failed; see replay report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", type=date.fromisoformat, default=date(2026, 8, 22))
    parser.add_argument("--speed", type=float, default=3600)
    parser.add_argument("--kafka", default="127.0.0.1:19094")
    parser.add_argument("--elastic", default="http://127.0.0.1:19200")
    parser.add_argument("--out", type=Path, default=tv5.WORK / "speed_replay")
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")
    execute(args)


if __name__ == "__main__":
    main()
