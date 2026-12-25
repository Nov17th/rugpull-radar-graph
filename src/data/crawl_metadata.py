"""Measure recovery of token metadata and build numeric content features.

Example using the TV3 development pilot:
    PROC_OUT=pilot_l2_s01 python -m src.data.crawl_metadata --sample-size 1000

The audit measures what can be fetched today. For a historical checkpoint, content
comes from an inline URI, a trusted IPFS gateway serving the creation CID, or a
snapshot fetched by the checkpoint. Current responses from mutable URLs are
reported in the audit without backfilling the model features.
"""

import argparse
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import duckdb
import pandas as pd

from src.config import CHECKPOINTS, DATA_START, OUT, SPLITS, duck
from src.data.hf_files import parse_day
from src.data.metadata_http import (
    TRUSTED_GATEWAYS, PublicJsonClient, gateway_host, inline_json, ipfs_path, normalized_ipfs_path, routes,
)
from src.lock import require_unlock

SOCIAL_DOMAINS = {"x": ("x.com", "twitter.com"), "telegram": ("t.me", "telegram.me", "telegram.org")}
LINK_KEYS = ("website", "external_url", "twitter", "x", "telegram", "homepage")
HOST_GROUPS = ("ipfs_io", "j7tracker", "uxento", "rapidlaunch", "other_ipfs", "other_http", "inline", "unknown")
CRAWL_DIR = "metadata_crawl"
SIGNALS = ("description", "x", "website", "telegram")


@dataclass
class Crawl:
    origin: str
    host_group: str
    flags: dict[str, int] | None
    basis: str
    observed_ts: float | None
    attempts: list[dict]


def on_domain(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def is_j7tracker(host: str) -> bool:
    return any(on_domain(host, d) for d in ("j7tracker.io", "j7tracker.com"))


def link_kind(value: str) -> str | None:
    try:
        p = urlsplit(value if "://" in value else "https://" + value)
        host = p.hostname or ""
        if p.scheme not in {"http", "https"} or p.username is not None or "." not in host:
            return None
        if not re.fullmatch(r"[\w.-]+", host):
            return None
    except ValueError:
        return None
    for kind, domains in SOCIAL_DOMAINS.items():
        if any(on_domain(host, domain) for domain in domains):
            return kind
    return "website"


def flags_for(body: dict | None) -> dict[str, int] | None:
    def has_text(value):
        return isinstance(value, str) and bool(value.strip())

    if body is None or body.get("error"):
        return None
    flags = dict.fromkeys(SIGNALS, 0)
    flags["description"] = int(has_text(body.get("description")))
    for section in (body, body.get("extensions"), body.get("links")):
        if not isinstance(section, dict):
            continue
        for key in LINK_KEYS:
            value = section.get(key)
            if has_text(value) and (kind := link_kind(value.strip())):
                flags[kind] = 1
    return flags if any(flags.values()) or any(has_text(body.get(k)) for k in ("name", "symbol", "image")) else None


def host_group(origin: str, path: str) -> str:
    if origin == "ipfs.io":
        return "ipfs_io"
    if is_j7tracker(origin):
        return "j7tracker"
    if on_domain(origin, "uxento.io"):
        return "uxento"
    if on_domain(origin, "rapidlaunch.io"):
        return "rapidlaunch"
    if path:
        return "other_ipfs"
    if origin == "(inline)":
        return "inline"
    return "unknown" if origin.startswith("(") else "other_http"


def load_sample(path: Path, start_ts: int, end_ts: int, sample_size: int | None, seed: int) -> pd.DataFrame:
    with duck(duckdb.connect()) as con:
        # Compute the history over the input before choosing the sample. Earlier tokens in the same
        # second are deliberately omitted. Subtract exact normalized names, already in the baseline.
        return con.execute(r"""
            WITH named AS (
                SELECT mint, created_ts, trim(coalesce(uri, '')) AS uri,
                       lower(trim(regexp_replace(coalesce(token_name, ''), '\s+', ' ', 'g'))) AS name
                FROM read_parquet(?)
                WHERE created_ts >= ? - 86400 AND created_ts < ?
            ), templates AS (
                SELECT *, trim(regexp_replace(regexp_replace(name, '\p{N}+', '0', 'g'),
                                              '[^\p{L}\p{N}]+', ' ', 'g')) AS template
                FROM named
            ), history AS (
                SELECT mint, created_ts, uri,
                       CASE WHEN template = '' THEN 0 ELSE
                           count(*) OVER (PARTITION BY template ORDER BY created_ts
                                          RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING)
                         - count(*) OVER (PARTITION BY template, name ORDER BY created_ts
                                          RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING)
                       END AS content_name_template_matches_24h
                FROM templates
            )
            SELECT *
            FROM history
            WHERE created_ts >= ?
            ORDER BY md5(mint || ':' || CAST(? AS VARCHAR)), mint
            LIMIT ?
        """, [str(path), start_ts, end_ts, start_ts, seed, sample_size]).df()


def crawl_uri(uri: str, client: PublicJsonClient, ipfs_gateways: tuple[str, ...] | None = None) -> Crawl:
    origin, path, urls = routes(uri)
    family = host_group(origin, path)
    attempts = []
    if ipfs_gateways is not None:
        urls = tuple(f"https://{host}/ipfs/{path}" for host in ipfs_gateways) if path else ()
    if family == "inline":
        flags = flags_for(inline_json(uri))
        if flags is not None:
            return Crawl(origin, family, flags, "inline", time.time(), attempts)
    for index, url in enumerate(urls):
        start = time.monotonic()
        response = client.get(url)
        flags = flags_for(response.body)
        status = ("ok" if flags is not None else "unrecognized_metadata") if response.status == "json" else response.status
        attempts.append({
            "kind": "primary" if index == 0 and ipfs_gateways is None else "alternate_gateway",
            "endpoint": gateway_host(url),
            "status": status,
            "http_status": response.http_status,
            "elapsed_s": round(time.monotonic() - start, 3),
        })
        if flags is not None:
            final_path = ipfs_path(response.final_url)
            stable = (path and final_path and urlsplit(response.final_url).scheme == "https"
                      and gateway_host(response.final_url) in TRUSTED_GATEWAYS
                      and normalized_ipfs_path(path) == normalized_ipfs_path(final_path))
            return Crawl(origin, family, flags, "ipfs_cid" if stable else "http_snapshot", time.time(), attempts)
    return Crawl(origin, family, None, "unavailable", None, attempts)


def point_in_time(crawl: Crawl, created_ts: int, checkpoint: int) -> bool:
    return crawl.flags is not None and (
        crawl.basis in {"inline", "ipfs_cid"}
        or (crawl.observed_ts is not None and crawl.observed_ts <= created_ts + checkpoint)
    )


def one_checkpoint(sample: pd.DataFrame, crawled: dict[str, Crawl], checkpoint: int) -> pd.DataFrame:
    features = sample[["mint", "content_name_template_matches_24h"]].copy()
    results = [crawled[u] for u in sample.uri]
    available = [point_in_time(c, ts, checkpoint) for c, ts in zip(results, sample.created_ts)]
    features["content_metadata_available"] = pd.Series(available, index=sample.index, dtype="int8")
    for signal in SIGNALS:
        features["content_has_" + signal] = [
            float(c.flags[signal]) if known else float("nan") for c, known in zip(results, available)
        ]
    for family in HOST_GROUPS:
        features["content_host_" + family] = pd.Series(
            (c.host_group == family for c in results), index=sample.index, dtype="int8"
        )
    return features


def summarize_hosts(audit: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for host, group in audit.groupby("origin_host", sort=False):
        reasons = Counter(group.primary_status)
        any_http = group.primary_http_status.notna().any()
        if group.primary_ok.any() or (host == "(inline)" and group.retrieved.any()):
            health = "served_metadata"
        elif any_http:
            health = "responded_without_metadata"
        elif len(group) >= 3 and set(reasons) == {"dns_not_found"}:
            health = "dns_not_found"
        elif len(group) >= 3 and set(reasons) <= {"connect_error", "timeout", "tls_error", "dns_error", "dns_not_found"}:
            health = "unreachable_in_sample"
        else:
            health = "insufficient_evidence"
        rows.append(dict(
            origin_host=host, tokens=len(group), primary_ok=int(group.primary_ok.sum()),
            recovered_by_gateway=int(group.recovered_by_gateway.sum()), retrieved=int(group.retrieved.sum()),
            retrieve_rate=round(float(group.retrieved.mean()), 4), eligible_0s=int(group.eligible_0s.sum()),
            origin_health=health, primary_status_counts=json.dumps(reasons, sort_keys=True),
        ))
    return pd.DataFrame(rows).sort_values(["tokens", "origin_host"], ascending=[False, True])


def summarize_endpoints(detail: pd.DataFrame) -> pd.DataFrame:
    detail = detail.assign(
        recovered=detail.attempts.where(detail.status == "ok", 0),
        rate_limit_skipped=detail.attempts.where(detail.status == "rate_limit_skipped", 0),
    )
    totals = detail.groupby(["kind", "endpoint"], as_index=False)[
        ["attempts", "recovered", "rate_limit_skipped"]
    ].sum()
    totals["tried"] = totals.attempts - totals.rate_limit_skipped
    totals["recovery_rate"] = (totals.recovered / totals.tried.where(totals.tried > 0)).round(4)
    return totals.sort_values(["kind", "tried", "endpoint"], ascending=[True, False, True])


def probe_pump_api(sample: pd.DataFrame, crawled: dict[str, Crawl], client: PublicJsonClient, limit: int):
    """Check an alternate public source for failed j7tracker mints, for audit only."""
    for row in sample.itertuples(index=False):
        c = crawled[row.uri]
        if not limit:
            break
        if c.flags is not None or not is_j7tracker(c.origin) or not re.fullmatch(r"[1-9A-HJ-NP-Za-km-z]{32,44}", row.mint):
            continue
        response = client.get(f"https://frontend-api-v3.pump.fun/coins-v2/{row.mint}")
        status = response.status
        if response.body is not None:
            status = "wrong_mint"
            if response.body.get("mint") == row.mint:
                status = "ok" if flags_for(response.body) is not None else "unrecognized_metadata"
        yield {"mint": row.mint, "origin_host": c.origin, "status": status, "http_status": response.http_status}
        limit -= 1
        if response.http_status in {401, 403, 429}:
            break


def write_outputs(sample: pd.DataFrame, crawled: dict[str, Crawl], probes: list[dict], out: Path) -> None:
    rows = []
    attempts = []
    for row in sample.itertuples(index=False):
        c = crawled[row.uri]
        primary = next((attempt for attempt in c.attempts if attempt["kind"] == "primary"), {})
        rows.append({
            "mint": row.mint, "created_ts": row.created_ts, "origin_host": c.origin, "host_group": c.host_group,
            "retrieved": c.flags is not None, "basis": c.basis, "observed_ts": c.observed_ts,
            "primary_status": primary.get("status", "no_network_route"),
            "primary_http_status": primary.get("http_status"), "primary_ok": primary.get("status") == "ok",
            "recovered_by_gateway": any(
                a["kind"] == "alternate_gateway" and a["status"] == "ok" for a in c.attempts
            ),
            "eligible_0s": point_in_time(c, row.created_ts, 0),
        })
    for crawl in crawled.values():
        attempts.extend(crawl.attempts)
    audit = pd.DataFrame(rows)
    hosts = summarize_hosts(audit)
    columns = ["kind", "endpoint", "status", "http_status", "elapsed_s"]
    by_endpoint = (pd.DataFrame(attempts, columns=columns).groupby(columns[:4], dropna=False)
                   .size().rename("attempts").reset_index())
    audit_out = out / CRAWL_DIR
    audit_out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".metadata-", dir=out) as stage:
        stage = Path(stage)
        audit.to_parquet(stage / "sample.parquet", index=False)
        hosts.to_csv(stage / "by_host.csv", index=False)
        by_endpoint.to_csv(stage / "by_endpoint.csv", index=False)
        summarize_endpoints(by_endpoint).to_csv(stage / "endpoint_rates.csv", index=False)
        pd.DataFrame(probes, columns=["mint", "origin_host", "status", "http_status"]).to_csv(
            stage / "pump_api_probes.csv", index=False
        )
        for checkpoint in CHECKPOINTS:
            features = one_checkpoint(sample, crawled, checkpoint)
            features.to_parquet(stage / f"content_feats_{checkpoint}s.parquet", index=False)
        for path in stage.iterdir():
            path.replace((out if path.name.startswith("content_feats_") else audit_out) / path.name)
    print(f"Sample {len(audit):,} tokens, {len(crawled):,} distinct URIs")
    print(f"Retrieved {audit.retrieved.sum():,}; rescued by alternate gateway {audit.recovered_by_gateway.sum():,}; "
          f"eligible at creation {audit.eligible_0s.sum():,}")
    for row in hosts[hosts.origin_host.map(is_j7tracker)].itertuples():
        print(f"{row.origin_host}: {row.retrieved}/{row.tokens} recovered, {row.origin_health} "
              f"{row.primary_status_counts}")
    print(f"Content features and audit: {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=Path, default=OUT / "tokens.parquet")
    ap.add_argument("--out", type=Path, default=OUT, help="directory containing the matching feature tables")
    ap.add_argument("--start", default=DATA_START, help="first creation day (UTC)")
    ap.add_argument("--end", default=SPLITS["test"][1], help="exclusive end day (UTC)")
    ap.add_argument("--sample-size", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=6.0, help="HTTP timeout in seconds")
    ap.add_argument("--pump-probes", type=int, default=0, help="maximum failed j7tracker mints probed at Pump.fun")
    ap.add_argument("--unlock-test", action="store_true")
    a = ap.parse_args()
    if a.sample_size < 1 or not 1 <= a.workers <= 48 or not 0 < a.timeout <= 60 or not 0 <= a.pump_probes <= 100:
        ap.error("use a positive sample size, 1–48 workers, a timeout of 0–60 s and 0–100 Pump.fun probes")
    start, end = (int(parse_day(d).timestamp()) for d in (a.start, a.end))
    if start >= end:
        ap.error("--start must be earlier than --end")
    require_unlock(start, end, a.unlock_test, "the metadata sample")
    sample = load_sample(a.tokens, start, end, a.sample_size, a.seed)
    if sample.empty or sample.mint.duplicated().any():
        ap.error("the input must contain a nonempty sample of unique mints for this date range")
    uris = list(dict.fromkeys(sample.uri))
    print(f"Crawling {len(uris):,} distinct URIs for {len(sample):,} pilot tokens", flush=True)
    client = PublicJsonClient(timeout=a.timeout, interval=0.36)
    crawled = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, (uri, result) in enumerate(zip(uris, pool.map(lambda u: crawl_uri(u, client), uris)), start=1):
            crawled[uri] = result
            if i % 100 == 0 or i == len(uris):
                print(f"[crawl] {i:,}/{len(uris):,} distinct URIs", flush=True)
    probes = list(probe_pump_api(sample, crawled, client, a.pump_probes))
    write_outputs(sample, crawled, probes, a.out)


if __name__ == "__main__":
    main()
