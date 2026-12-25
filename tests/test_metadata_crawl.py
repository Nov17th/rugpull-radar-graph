import socket
from unittest.mock import Mock

import pandas as pd

from scripts.extend_validation_metadata import content_key, pilot_cache
from src.data.crawl_metadata import (
    crawl_uri, flags_for, load_sample, one_checkpoint, summarize_endpoints, summarize_hosts, write_outputs,
)
from src.data.metadata_http import PublicJsonClient, Response, resolve_public


CID = "QmWwj9YXptV8bjNsjGjC535SYN6VvLCJ88CgJfhYjpP1vU"


def test_ipfs_fallback_keeps_cid_and_counts_recovery():
    uri = f"https://ipfs.io/ipfs/{CID}/metadata.json"
    backup = f"https://ipfs.filebase.io/ipfs/{CID}/metadata.json"
    client = Mock()
    client.get.side_effect = [Response("not_found", 404),
                              Response("json", 200, {"name": "Test", "description": "hello"}, backup)]
    result = crawl_uri(uri, client)

    assert [call.args[0] for call in client.get.call_args_list] == [uri, backup]
    assert result.basis == "ipfs_cid"
    assert result.flags["description"] == 1
    assert [a["status"] for a in result.attempts] == ["not_found", "ok"]


def test_mutable_snapshot_waits_until_observed_for_model_features():
    uri = "https://example.com/meta"
    client = Mock()
    client.get.return_value = Response("json", 200, {"name": "Test"}, uri)
    result = crawl_uri(uri, client)
    result.observed_ts = 1055
    sample = pd.DataFrame({"mint": ["test"], "uri": [uri], "created_ts": [1000],
                           "content_name_template_matches_24h": [1]})

    early = one_checkpoint(sample, {uri: result}, 30).iloc[0]
    late = one_checkpoint(sample, {uri: result}, 60).iloc[0]
    assert early.content_metadata_available == 0 and pd.isna(early.content_has_description)
    assert late.content_metadata_available == 1 and late.content_has_description == 0
    assert early.content_name_template_matches_24h == late.content_name_template_matches_24h == 1


def test_redirect_to_mutable_http_cannot_backfill_ipfs_metadata():
    uri = f"https://ipfs.io/ipfs/{CID}"
    client = Mock()
    client.get.return_value = Response("json", 200, {"name": "Test"}, f"http://ipfs.io/ipfs/{CID}")
    assert crawl_uri(uri, client).basis == "http_snapshot"


def test_social_links_are_recognized_in_common_fields():
    assert flags_for({"description": "  ", "extensions": {"website": "twitter.com/example"},
                      "telegram": "https://t.me/example", "external_url": "https://example.com"}) == {
        "description": 0, "x": 1, "website": 1, "telegram": 1,
    }
    assert flags_for({"error": "not found"}) is None


def test_public_client_rejects_private_redirect(monkeypatch):
    def answer(host, port, **_kwargs):
        addr = "127.0.0.1" if host == "inside.example" else "93.184.216.34"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (addr, port))]

    monkeypatch.setattr(socket, "getaddrinfo", answer)
    resolve_public.cache_clear()
    try:
        client = PublicJsonClient(timeout=1, interval=0)
        request = Mock(return_value=Response("redirect", 302, final_url="https://inside.example/metadata"))
        monkeypatch.setattr(client, "request", request)
        assert client.get("https://=invalid.example/").status == "blocked_url"
        assert client.get("https://outside.example/").status == "blocked_ip"
        assert request.call_count == 1
    finally:
        resolve_public.cache_clear()


def test_name_template_only_counts_different_names_from_earlier_seconds(tmp_path):
    path = tmp_path / "tokens.parquet"
    pd.DataFrame({
        "mint": ["old", "prior", "exact", "same_second", "target", "future"],
        "created_ts": [100, 95_000, 95_100, 95_200, 95_200, 95_300],
        "token_name": ["Cat 1", "Cat 2", "Cat 3", "Cat 4", "Cat 3", "Cat 5"],
        "uri": [""] * 6,
    }).to_parquet(path)
    sample = load_sample(path, 95_200, 95_201, sample_size=5, seed=5)
    assert sample.set_index("mint").content_name_template_matches_24h.to_dict() == {
        "same_second": 2, "target": 1,
    }


def test_j7tracker_dns_failure_and_sample_export(tmp_path):
    uris = [f"https://metadata.j7tracker.io/metadata/{i}" for i in range(3)]
    sample = pd.DataFrame({"mint": ["a", "b", "c"], "uri": uris, "created_ts": [1000] * 3,
                           "content_name_template_matches_24h": [0] * 3})
    client = Mock()
    client.get.return_value = Response("dns_not_found")
    write_outputs(sample, {u: crawl_uri(u, client) for u in uris}, [], tmp_path)
    audit = pd.read_parquet(tmp_path / "metadata_crawl" / "sample.parquet")
    host = summarize_hosts(audit).iloc[0]
    assert host.origin_health == "dns_not_found"
    assert host.retrieved == 0
    for checkpoint in (0, 30, 60, 300):
        feats = pd.read_parquet(tmp_path / f"content_feats_{checkpoint}s.parquet")
        assert feats.mint.is_unique and list(feats.mint) == list(sample.mint)
        assert not feats.content_metadata_available.any()


def test_endpoint_rate_distinguishes_skipped_requests():
    totals = summarize_endpoints(pd.DataFrame({
        "kind": ["primary", "primary", "primary"], "endpoint": ["ipfs.io"] * 3,
        "status": ["ok", "http_error", "rate_limit_skipped"], "attempts": [4, 1, 100],
    })).iloc[0]
    assert (totals.tried, totals.recovered, totals.rate_limit_skipped, totals.recovery_rate) == (5, 4, 100, 0.8)


def test_training_cache_only_reuses_training_snapshots(tmp_path):
    train_uri = f"https://ipfs.io/ipfs/{CID}"
    val_uri = f"https://ipfs.io/ipfs/{CID[:-1]}V"
    mints = ["train", "validation"]
    pd.DataFrame({"mint": mints, "uri": [train_uri, val_uri]}).to_parquet(tmp_path / "tokens.parquet")
    pd.DataFrame({
        "mint": mints, "content_has_description": [1.0, 0.0], "content_has_x": [0.0, 0.0],
        "content_has_website": [0.0, 0.0], "content_has_telegram": [0.0, 0.0],
    }).to_parquet(tmp_path / "content_feats_0s.parquet")
    audit_dir = tmp_path / "metadata_crawl"
    audit_dir.mkdir()
    pd.DataFrame({
        "mint": mints, "created_ts": [1000, 2000], "basis": ["ipfs_cid"] * 2, "eligible_0s": [True] * 2,
        "origin_host": ["ipfs.io"] * 2, "host_group": ["ipfs_io"] * 2, "observed_ts": [3000.0] * 2,
    }).to_parquet(audit_dir / "sample.parquet")

    assert set(pilot_cache(tmp_path)) == {content_key(train_uri), content_key(val_uri)}
    assert set(pilot_cache(tmp_path, (1000, 2000))) == {content_key(train_uri)}
