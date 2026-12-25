"""Extend TV5's IPFS coverage for one development split and check the step-3 input.

Run validation after the pilot crawl:
    PROC_OUT=pilot_l2_s01 python -m scripts.extend_validation_metadata --sample-cids 900

Then add independently crawled training metadata to that result:
    PROC_OUT=pilot_l2_s01 python -m scripts.extend_validation_metadata --split train --sample-cids 1500 --seed 17

The run samples CIDs without using labels, reuses exact CID/path matches within the
selected split, and publishes a separate PROC_OUT with the combined feature tables.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from src.config import CHECKPOINTS, OUT, SPLITS
from src.data.crawl_metadata import (
    CRAWL_DIR, SIGNALS, Crawl, crawl_uri, host_group, load_sample, one_checkpoint, write_outputs,
)
from src.data.hf_files import parse_day
from src.data.metadata_http import (
    PILOT_IPFS_GATEWAYS, PublicJsonClient, ipfs_path, normalized_ipfs_path, routes,
)
from src.models.gbt import load_table

GRAPH_SUFFIX = "_v3"


def content_key(uri: str) -> str:
    return normalized_ipfs_path(ipfs_path(uri))


def pilot_cache(pilot: Path, bounds: tuple[int, int] | None = None) -> dict[str, Crawl]:
    audit = pd.read_parquet(pilot / CRAWL_DIR / "sample.parquet")
    if bounds is not None:
        audit = audit[audit.created_ts.between(*bounds, inclusive="left")]
    eligible = audit.loc[audit.basis.eq("ipfs_cid") & audit.eligible_0s,
                         ["mint", "origin_host", "host_group", "observed_ts"]]
    columns = ["mint", *["content_has_" + field for field in SIGNALS]]
    old = pd.read_parquet(pilot / "content_feats_0s.parquet", columns=columns)
    with duckdb.connect() as con:
        records = con.execute("""
            SELECT e.*, trim(coalesce(t.uri, '')) AS uri
            FROM eligible e JOIN read_parquet(?) t USING (mint)
        """, [str(pilot / "tokens.parquet")]).df().merge(old, on="mint", validate="one_to_one")
    known = {}
    for row in records.itertuples(index=False):
        if key := content_key(row.uri):
            flags = {k: int(getattr(row, "content_has_" + k)) for k in SIGNALS}
            known[key] = Crawl(row.origin_host, row.host_group, flags, "ipfs_cid", row.observed_ts, [])
    return known


def crawl_candidates(sample: pd.DataFrame, workers: int, split: str) -> dict[str, Crawl]:
    client = PublicJsonClient(timeout=6, interval=0.55)

    def fetch(item):
        i, uri = item
        offset = i % len(PILOT_IPFS_GATEWAYS)
        hosts = PILOT_IPFS_GATEWAYS[offset:] + PILOT_IPFS_GATEWAYS[:offset]
        return crawl_uri(uri, client, ipfs_gateways=hosts)

    results = {}
    print(f"Crawling {len(sample):,} distinct {split} CID/path pairs", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for seen, (uri, result) in enumerate(zip(sample.uri, pool.map(fetch, enumerate(sample.uri))), start=1):
            results[uri] = result
            if seen % 100 == 0 or seen == len(sample):
                n = sum(r.basis == "ipfs_cid" for r in results.values())
                print(f"[{split} crawl] {seen:,}/{len(sample):,} complete, {n:,} recovered", flush=True)
    return results


def write_split_features(base: Path, stage: Path, cohort: pd.DataFrame, cache: dict[str, Crawl]) -> None:
    crawled = {}
    for uri, key in cohort[["uri", "cid_path"]].drop_duplicates().itertuples(index=False, name=None):
        origin, path, _ = routes(uri)
        crawled[uri] = replace(cache[key], origin=origin, host_group=host_group(origin, path), attempts=[])
    for t in CHECKPOINTS:
        f = f"content_feats_{t}s.parquet"
        old = pd.read_parquet(base / f)
        new = one_checkpoint(cohort, crawled, t)
        merged = pd.concat([old[~old.mint.isin(cohort.mint)], new], ignore_index=True)
        if not merged.mint.is_unique:
            raise ValueError("duplicate mints in the combined content feature tables")
        merged.to_parquet(stage / f, index=False)
        for source in (f"features_{t}s.parquet", f"graph_feats_{t}s_k1{GRAPH_SUFFIX}.parquet"):
            (stage / source).symlink_to((base / source).resolve(strict=True))
    (stage / "tokens.parquet").symlink_to((base / "tokens.parquet").resolve(strict=True))


def readiness(stage: Path, coverage: dict[str, pd.DataFrame]) -> pd.DataFrame:
    counts = []
    ranges = {s: tuple(int(parse_day(day).timestamp()) for day in SPLITS[s]) for s in ("train", "val")}
    for t in CHECKPOINTS:
        table = load_table(t, graph_k=1, graph_suffix=GRAPH_SUFFIX, extra=("content",), out=stage)
        for s, (lo, hi) in ranges.items():
            rows = table[table.created_ts.between(lo, hi, inclusive="left")]
            eligible = rows[rows.content_metadata_available.eq(1)]
            positive = int(eligible.label.sum())
            cohort = coverage.get(s)
            cid_count = cohort.loc[cohort.mint.isin(eligible.mint), "cid_path"].nunique() if cohort is not None else None
            counts.append(dict(checkpoint_s=t, split=s, open_tokens=len(rows), metadata_tokens=len(eligible),
                               positive=positive, negative=len(eligible) - positive,
                               distinct_validation_cids=cid_count if s == "val" else None,
                               distinct_training_cids=cid_count if s == "train" else None))
    return pd.DataFrame(counts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--sample-cids", type=int, default=900)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--base", type=Path, help="feature bundle to extend")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    validation_bundle = OUT / "validation_metadata_tv5"
    base = a.base or (validation_bundle if a.split == "train" else OUT)
    destination = a.out or (OUT / "train_validation_metadata_tv5" if a.split == "train" else validation_bundle)
    if a.sample_cids < 1 or not 1 <= a.workers <= 48:
        ap.error("use a positive sample size and 1–48 workers")
    if not base.is_dir() or not (base / "content_feats_0s.parquet").is_file():
        ap.error(f"missing existing content feature bundle: {base}")
    if destination.exists():
        ap.error("the output directory already exists; choose a new path with --out")

    lo, hi = (int(parse_day(day).timestamp()) for day in SPLITS[a.split])
    selected = load_sample(OUT / "tokens.parquet", lo, hi, None, a.seed)
    selected["cid_path"] = selected.uri.map(content_key)
    candidates = selected[selected.cid_path.ne("")]
    # Keep training coverage independent of which metadata was recovered for validation.
    cached = pilot_cache(OUT, (lo, hi) if a.split == "train" else None)
    sample = candidates[~candidates.cid_path.isin(cached)].drop_duplicates("cid_path").head(a.sample_cids)
    if sample.empty:
        ap.error(f"no uncached IPFS CID/path pairs in the {a.split} split")
    crawled = crawl_candidates(sample, a.workers, a.split)
    learned = {key: crawled[uri] for key, uri in zip(sample.cid_path, sample.uri)
               if crawled[uri].basis == "ipfs_cid"}
    cache = cached | learned
    cohort = candidates[candidates.cid_path.isin(cache)].copy()
    name = "validation" if a.split == "val" else "train"
    cohort["source"] = cohort.cid_path.map(lambda key: name + "_crawl" if key in learned else "pilot_cache")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".content-extension-", dir=destination.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        write_outputs(sample, crawled, [], stage / "crawl")
        cohort[["mint", "created_ts", "cid_path", "source"]].to_parquet(
            stage / f"{name}_coverage.parquet", index=False
        )
        coverage = {a.split: cohort}
        other_split, other_name = ("val", "validation") if a.split == "train" else ("train", "train")
        other_coverage = base / f"{other_name}_coverage.parquet"
        if other_coverage.is_file():
            (stage / other_coverage.name).symlink_to(other_coverage.resolve())
            coverage[other_split] = pd.read_parquet(other_coverage, columns=["mint", "cid_path"])
        write_split_features(base, stage, cohort, cache)
        counts = readiness(stage, coverage)
        counts.to_csv(stage / "readiness.csv", index=False)
        stage.rename(destination)
    print(f"{name.title()}: {len(cohort):,} mints with content from {cohort.cid_path.nunique():,} distinct CID/path pairs")
    print(counts.to_string(index=False))
    print(f"Results: {destination}")


if __name__ == "__main__":
    main()
