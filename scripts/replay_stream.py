"""Replay one past day through Kafka, Spark and Elasticsearch, and compare the stream scores with the batch scores.

A producer sends every creation, trade and graduation of the day to Kafka, --speed times faster than they happened,
and a clock event after each second of the day. Spark reads the topic in micro-batches; src/stream.py computes the
features from the events and scores the tokens; the scores go to Elasticsearch. The time reported for a score runs
from the clock event that ends its checkpoint to the reply of Elasticsearch that the score is stored.

Prepare the day with scripts/build_stream_inputs.py first. --model names saved models of src.models.gbt with the
graph features of the main model; experiments/preds/ must hold their validation scores.

Example (Kafka and Elasticsearch from the two files in demo/):
    PROC_OUT=dev python -m scripts.replay_stream --day 2026-08-22 --model gbt_walletprop_check_dev --speed 60
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import time
from urllib.request import Request, urlopen
from uuid import uuid4

import joblib
import pandas as pd
import pyarrow.parquet as pq

from src import preds
from src.config import CHECKPOINTS, OUT
from src.graph.propagate import DAY_S, parse_day
from src.models.gbt import MODELS_DIR
from src.stream import StreamScorer

SPARK_KAFKA = "org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.2"
MAX_EVENTS = 50_000         # per micro-batch; only reached when the replay is faster than the scorer
TOLERANCE = 1e-12


def now_ms() -> float:
    return time.time_ns() / 1e6


def publish(servers: str, topic: str, path: str, first: int, last: int, speed: float) -> float:
    """Send the events of seconds first..last on schedule; return the largest delay behind schedule (s)."""
    from confluent_kafka import Producer

    failures, late = [], 0.0
    client = Producer({"bootstrap.servers": servers, "enable.idempotence": True, "linger.ms": 5})
    begin = time.monotonic()

    def send(event: dict) -> None:
        while True:
            try:
                return client.produce(topic, json.dumps(event), on_delivery=lambda e, _: e and failures.append(str(e)))
            except BufferError:
                client.poll(0.05)

    def end_seconds(start: int, stop: int) -> None:
        nonlocal late
        for second in range(start, stop):
            wait = begin + (second + 1 - first) / speed - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            late = max(late, -wait)
            send({"type": "clock", "ts": second, "sent_ms": now_ms()})
            client.poll(0)

    current = first
    for batch in pq.ParquetFile(path).iter_batches(20_000):
        for event in batch.to_pylist():
            end_seconds(current, event["ts"])
            current = event["ts"]
            send(event)
    end_seconds(current, last + 1)
    if client.flush(60) or failures:
        raise RuntimeError(f"Kafka did not accept every event: {failures[:3]}")
    return late


def elastic(url: str, method: str, route: str, body: str | None = None, mime: str = "application/json") -> dict:
    request = Request(url.rstrip("/") + route, data=body and body.encode(), method=method,
                      headers={"Content-Type": mime})
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def store(url: str, index: str, docs: list[dict]) -> None:
    lines = "".join(json.dumps({"index": {"_id": f"{d['mint']}:{d['checkpoint']}"}}) + "\n" + json.dumps(d) + "\n"
                    for d in docs)
    if elastic(url, "POST", f"/{index}/_bulk", lines, "application/x-ndjson")["errors"]:
        raise RuntimeError("Elasticsearch rejected some scores")


def stream_scores(scorer: StreamScorer, args, first: int, last: int) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Run the replay; return the scores with their latency, one row per micro-batch, and the producer's delay."""
    from confluent_kafka.admin import AdminClient, NewTopic
    from pyspark.sql import SparkSession

    run = f"stream-{args.day}-{uuid4().hex[:8]}"
    admin = AdminClient({"bootstrap.servers": args.kafka})
    admin.create_topics([NewTopic(run, 1, 1)])[run].result()       # one partition keeps the events in order
    elastic(args.elastic, "PUT", f"/{run}", json.dumps({"mappings": {"properties": {
        "mint": {"type": "keyword"}, "checkpoint": {"type": "integer"}, "score": {"type": "double"}}}}))
    spark = (SparkSession.builder.appName(run).master("local[2]")
             .config("spark.jars.packages", SPARK_KAFKA).getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    scores, batches = [], []

    def score_batch(batch, _batch_id) -> None:
        began = time.monotonic()
        rows = sorted(batch.selectExpr("offset", "CAST(value AS STRING) AS value").collect())
        read = time.monotonic()
        docs = scorer.process([json.loads(row.value) for row in rows])
        scored = time.monotonic()
        if docs:
            store(args.elastic, run, docs)
            stored_ms = now_ms()
            scores.extend({**d, "latency_ms": stored_ms - d["sent_ms"]} for d in docs)
        batches.append({"events": len(rows), "scores": len(docs), "read_s": read - began, "score_s": scored - read,
                        "store_s": time.monotonic() - scored})

    query = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", args.kafka)
             .option("subscribe", run).option("startingOffsets", "earliest")
             .option("maxOffsetsPerTrigger", MAX_EVENTS).load()
             .writeStream.foreachBatch(score_batch).option("checkpointLocation", str(args.folder / "spark" / run))
             .trigger(processingTime=f"{args.trigger} seconds").start())
    try:
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            producer = pool.submit(publish, args.kafka, run, str(args.folder / "events.parquet"), first, last,
                                   args.speed)
            while scorer.clock != last:
                if error := query.exception() or (producer.done() and producer.exception()):
                    raise RuntimeError("The replay stopped") from error
                time.sleep(0.5)
            late = producer.result()
        query.processAllAvailable()
    finally:
        query.stop()
        spark.stop()
    elastic(args.elastic, "POST", f"/{run}/_refresh")
    stored = elastic(args.elastic, "GET", f"/{run}/_count")["count"]
    if stored != len(scores):
        raise ValueError(f"{len(scores):,} scores sent, {stored:,} stored")
    return pd.DataFrame(scores), pd.DataFrame(batches), late


def compare(scores: pd.DataFrame, model: str, first: int) -> list[dict]:
    """Per checkpoint, for the tokens of the validation set: agreement with the batch scores, and latency."""
    rows = []
    for t in CHECKPOINTS:
        batch = preds.read(model, t)
        batch = batch[(batch.split == "val") & batch.created_ts.between(first, first + DAY_S - 1)].set_index("mint")
        stream = scores[scores.checkpoint == t].set_index("mint").reindex(batch.index)
        if missing := int(stream.score.isna().sum()):
            raise ValueError(f"{missing:,} tokens of the validation set have no stream score at {t}s")
        columns = preds.score_cols(batch)
        gap = (stream[columns] - batch[columns]).abs().max(axis=1)
        rows.append({"checkpoint_s": t, "scores": len(batch), "same_score": int((gap <= TOLERANCE).sum()),
                     "max_difference": float(gap.max()), "median_s": float(stream.latency_ms.median() / 1e3),
                     "p95_s": float(stream.latency_ms.quantile(0.95) / 1e3)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--day", default="2026-08-22", help="day prepared by scripts/build_stream_inputs.py")
    ap.add_argument("--model", required=True, help="folder in experiments/models/, e.g. gbt_walletprop_check_dev")
    ap.add_argument("--speed", type=float, default=60, help="how many times faster than real time")
    ap.add_argument("--trigger", type=float, default=1, help="seconds between two micro-batches")
    ap.add_argument("--kafka", default="127.0.0.1:19094")
    ap.add_argument("--elastic", default="http://127.0.0.1:19200")
    args = ap.parse_args()
    args.folder = OUT / f"stream_{args.day}"
    models = {t: [joblib.load(p) for p in sorted((MODELS_DIR / args.model).glob(f"{t}s_s*.joblib"))]
              for t in CHECKPOINTS}
    if not all(models.values()):
        ap.exit(1, f"No saved models in {MODELS_DIR / args.model}: train them with src.models.gbt.\n")
    first = parse_day(args.day)
    last = first + DAY_S + CHECKPOINTS[-1]
    scores, batches, late = stream_scores(StreamScorer(args.folder, models), args, first, last)
    scores.to_parquet(args.folder / "stream_scores.parquet", index=False)
    rows = compare(scores, args.model, first)
    busy = batches[batches.scores > 0]
    report = {"day": args.day, "model": args.model, "speed": args.speed, "trigger_s": args.trigger,
              "events": int(batches.events.sum()), "scores": len(scores), "producer_max_delay_s": late,
              "checkpoints": rows,
              "micro_batches": {"n": len(busy), **{f"median_{c}": float(busy[c].median())
                                                  for c in ("events", "scores", "read_s", "score_s", "store_s")}}}
    (args.folder / "replay_report.json").write_text(json.dumps(report, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(report["micro_batches"]), f"\n-> {args.folder / 'replay_report.json'}")


if __name__ == "__main__":
    main()
