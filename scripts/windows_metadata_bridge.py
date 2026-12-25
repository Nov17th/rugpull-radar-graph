"""Send one CID shard to the team's Windows computer and import its content flags over the LAN."""

import argparse
import gzip
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import threading
import time
from collections import Counter
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from scripts.crawl_official_metadata import SIGNALS, STATE, state_db

PLAN = STATE / "windows_shard.parquet"
ACCESS = STATE / "windows_bridge_access.json"
COMPLETE = STATE / "windows_shard_complete.json"
WORKER = STATE / "windows_shard_worker.py"
RESULT_LIMIT = 32 * 1024
ATTEMPT_TABLES = {1: "windows_attempts", 2: "windows_followup_attempts"}


def plan(size: int, path: Path = PLAN) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    with closing(state_db()) as db:
        done = {row[0] for row in db.execute("SELECT cid_path FROM results")}
    queue = pd.read_parquet(STATE / "queue.parquet", columns=["cid_path", "route"], filters=[("priority", ">", 0)])
    shard = queue.loc[~queue.cid_path.isin(done)].tail(size).reset_index(drop=True)
    if len(shard) != size or not shard.cid_path.is_unique:
        raise ValueError(f"Cannot allocate a shard of {size:,} distinct pending keys")
    staged = path.with_suffix(".tmp")
    shard.to_parquet(staged, index=False)
    staged.replace(path)
    return shard


def initialize_results(round_number: int = 1) -> None:
    table = ATTEMPT_TABLES[round_number]
    with closing(state_db()) as db, db:
        db.execute(f"CREATE TABLE IF NOT EXISTS {table} (entry INTEGER PRIMARY KEY, outcome INTEGER NOT NULL)")


def save_results(entries: list, keys: list[str], round_number: int = 1) -> None:
    if not isinstance(entries, list) or not 1 <= len(entries) <= 1000:
        raise ValueError("expected a batch of 1 to 1,000 results")
    received = []
    flags_rows = []
    for pair in entries:
        if not isinstance(pair, list) or len(pair) != 2 or any(type(value) is not int for value in pair):
            raise ValueError("each result must contain an integer entry and outcome")
        index, outcome = pair
        if not 0 <= index < len(keys) or not -3 <= outcome <= 15:
            raise ValueError("entry index or outcome is out of range")
        received.append((index, outcome))
        if outcome >= 0:
            flags = {name: (outcome >> bit) & 1 for bit, name in enumerate(SIGNALS)}
            flags_rows.append((keys[index], "fetched", json.dumps(flags), time.time(), '{"windows-kubo:ok":1}'))
    table = ATTEMPT_TABLES[round_number]
    with closing(state_db()) as db, db:
        db.executemany(f"""
            INSERT INTO {table} VALUES (?, ?)
            ON CONFLICT(entry) DO UPDATE SET outcome=excluded.outcome
            WHERE {table}.outcome < 0 AND excluded.outcome >= 0
        """, received)
        db.executemany("""
            INSERT INTO results VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cid_path) DO UPDATE SET status=excluded.status, flags=excluded.flags,
                observed_ts=excluded.observed_ts, attempts=excluded.attempts
            WHERE results.flags IS NULL
        """, flags_rows)


def status(total: int, round_number: int = 1) -> dict[str, int]:
    table = ATTEMPT_TABLES[round_number]
    with closing(state_db()) as db:
        counts = Counter(dict(db.execute(f"SELECT outcome, count(*) FROM {table} GROUP BY outcome")))
    attempted = counts.total()
    fetched = sum(count for outcome, count in counts.items() if outcome >= 0)
    return {"assigned": total, "attempted": attempted, "fetched": fetched,
            "missing": attempted - fetched, "unattempted": total - attempted}


def serve(bind: str, peer: str, size: int, round_number: int = 1, port: int = 0,
          header_sha256: str | None = None) -> None:
    if not all(ipaddress.ip_address(host).is_private for host in (bind, peer)):
        raise ValueError("bind and peer must be private interface addresses")
    plan_path, access, complete = (PLAN, ACCESS, COMPLETE) if round_number == 1 else (
        STATE / "windows_shard_round2.parquet", STATE / "windows_bridge_round2_access.json",
        STATE / "windows_shard_round2_complete.json",
    )
    if complete.exists():
        raise ValueError("the Windows shard has already completed")
    shard = plan(size, plan_path)
    keys = shard.cid_path.tolist()
    manifest = gzip.compress(("\n".join(shard.route) + "\n").encode(), compresslevel=4)
    initialize_results(round_number)
    token = None if header_sha256 is not None else secrets.token_urlsafe(32)
    expected_sha256 = header_sha256 or hashlib.sha256(f"Bearer {token}".encode()).hexdigest()
    request_serial = threading.Lock()

    class PrivateHandler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            pass

        def authorized(self) -> bool:
            supplied = hashlib.sha256(self.headers.get("Authorization", "").encode()).hexdigest()
            if self.client_address[0] != peer or not hmac.compare_digest(
                supplied, expected_sha256
            ):
                self.send_error(403)
                return False
            return True

        def reply(self, data: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not self.authorized():
                return
            if self.path == "/queue":
                self.reply(manifest, "application/gzip")
            elif self.path == "/worker" and WORKER.is_file():
                self.reply(WORKER.read_bytes(), "text/x-python")
            elif self.path == "/status":
                self.reply(json.dumps(status(len(keys), round_number)).encode(), "application/json")
            else:
                self.send_error(404)

        def do_POST(self):
            if not self.authorized():
                return
            if self.path == "/results":
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    if not 0 < length <= RESULT_LIMIT:
                        raise ValueError("invalid batch length")
                    self.connection.settimeout(15)
                    entries = json.loads(self.rfile.read(length))
                    with request_serial:
                        save_results(entries, keys, round_number)
                        snapshot = status(len(keys), round_number)
                except (ValueError, TimeoutError) as exc:
                    self.send_error(400, str(exc))
                    return
            elif self.path == "/complete":
                with request_serial:
                    snapshot = status(len(keys), round_number)
                    if snapshot["unattempted"]:
                        self.send_error(409, "some shard entries are unattempted")
                        return
                    staged = complete.with_suffix(".tmp")
                    staged.write_text(json.dumps(snapshot, indent=2) + "\n")
                    staged.replace(complete)
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self.send_error(404)
                return
            print(json.dumps(snapshot), flush=True)
            self.reply(json.dumps(snapshot).encode(), "application/json")

    with ThreadingHTTPServer((bind, port), PrivateHandler) as server:
        fd = os.open(access, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as out:
            config = {"url": f"http://{bind}:{server.server_port}", "entries": len(keys)}
            if token is not None:
                config["token"] = token
            json.dump(config, out)
        print(f"Serving the {len(keys):,}-CID shard to the Windows LAN peer", flush=True)
        try:
            server.serve_forever()
        finally:
            access.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--peer", required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--round", type=int, choices=(1, 2), default=1)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--header-sha256")
    args = parser.parse_args()
    if args.round == 2 and (not args.port or len(args.header_sha256 or "") != 64):
        parser.error("round two requires the previous port and its authorization digest")
    serve(args.bind, args.peer, args.size, args.round, args.port, args.header_sha256)
