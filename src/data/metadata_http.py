"""Resolve token metadata addresses and fetch small JSON documents over public HTTP."""

import base64
import binascii
import http.client
import ipaddress
import json
import re
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import unquote_to_bytes, urljoin, urlsplit

MAX_BODY = 256 * 1024
MAX_URL = 4096
GATEWAYS = ("ipfs.io", "ipfs.filebase.io", "gateway.pinata.cloud")
PILOT_IPFS_GATEWAYS = ("ipfs.orbitor.dev", "ipfs.4everland.io", "ipfs.filebase.io")
TRUSTED_GATEWAYS = frozenset((*GATEWAYS, *PILOT_IPFS_GATEWAYS, "dweb.link"))
CID_RE = re.compile(r"Qm[1-9A-HJ-NP-Za-km-z]{44}|b[a-z2-7]{20,112}|k[0-9a-z]{20,112}")
DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
REDIRECTS = {301, 302, 303, 307, 308}


@dataclass(frozen=True)
class Address:
    scheme: str
    host: str
    port: int
    path: str


@dataclass(frozen=True)
class Response:
    status: str
    http_status: int | None = None
    body: dict | None = None
    final_url: str = ""


def http_address(url: str) -> Address:
    if len(url) > MAX_URL or "\\" in url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError("invalid URL")
    p = urlsplit(url)
    default_port = {"http": 80, "https": 443}.get(p.scheme)
    if default_port is None or not p.hostname or p.username is not None or p.password is not None:
        raise ValueError("expected an HTTP(S) URL with no credentials")
    if p.port is not None and p.port != default_port:
        raise ValueError("nonstandard HTTP(S) port")
    host = p.hostname.rstrip(".").encode("idna").decode("ascii")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if len(host) > 253 or not all(DNS_LABEL.fullmatch(label) for label in host.split(".")):
            raise ValueError("invalid HTTP(S) hostname") from None
    path = p.path or "/"
    if p.query:
        path += "?" + p.query
    return Address(p.scheme, host, default_port, path)


def ipfs_path(url: str) -> str:
    """Extract the CID and optional file path from native, path and subdomain URIs."""
    try:
        p = urlsplit(url)
        if p.scheme == "ipfs":
            path = p.path.lstrip("/") if p.netloc == "ipfs" else p.netloc + p.path
        elif p.scheme in {"http", "https"} and ".ipfs." in (p.hostname or ""):
            path = p.hostname.split(".ipfs.", 1)[0] + p.path
        elif p.scheme in {"http", "https"} and p.path.startswith("/ipfs/"):
            path = p.path.removeprefix("/ipfs/")
        else:
            return ""
    except ValueError:
        return ""
    return path if CID_RE.fullmatch(path.partition("/")[0]) else ""


def normalized_ipfs_path(path: str) -> str:
    """Match a CIDv0 path with the equivalent CIDv1 gateway redirect."""
    cid, _, suffix = path.partition("/")
    if cid.startswith("Qm"):
        value = 0
        for ch in cid:
            value = value * 58 + BASE58.index(ch)
        block = b"\x01\x70" + value.to_bytes(34, "big")
        cid = "b" + base64.b32encode(block).decode("ascii").lower().rstrip("=")
    return cid + ("/" + suffix.rstrip("/") if suffix.rstrip("/") else "")


def gateway_host(url: str) -> str:
    host = http_address(url).host
    _, _, parent = host.partition(".ipfs.")
    return parent or host


def routes(uri: str) -> tuple[str, str, tuple[str, ...]]:
    """Return the original URI host, IPFS content path and ordered download routes."""
    if uri.lower().startswith("data:"):
        return "(inline)", "", ()
    origin = "(missing)" if not uri else "(unsupported)"
    path = ipfs_path(uri)
    urls = []
    if uri[:7].lower() == "ipfs://" and path:
        origin = "(ipfs protocol)"
    else:
        try:
            origin = http_address(uri).host
            urls.append(uri.split("#", 1)[0])
        except ValueError:
            return origin, "", ()
    if path:
        for host in GATEWAYS:
            url = f"https://{host}/ipfs/{path}"
            if url not in urls:
                urls.append(url)
    return origin, path, tuple(urls)


def parse_json(raw: bytes) -> dict | None:
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return body if isinstance(body, dict) else None


def inline_json(uri: str) -> dict | None:
    header, sep, encoded = uri.partition(",")
    media_type, *params = header.lower().removeprefix("data:").split(";")
    if not sep or media_type != "application/json" or len(encoded) > MAX_BODY * 3:
        return None
    raw = unquote_to_bytes(encoded)
    if "base64" in params:
        try:
            raw = base64.b64decode(raw, validate=True)
        except binascii.Error:
            return None
    return parse_json(raw) if len(raw) <= MAX_BODY else None


@lru_cache(maxsize=2048)
def resolve_public(host: str, port: int) -> tuple[str, tuple[str, ...]]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        return ("dns_not_found" if exc.errno == socket.EAI_NONAME else "dns_error"), ()
    addresses = tuple(dict.fromkeys(info[4][0] for info in infos))
    for addr in addresses:
        ip = ipaddress.ip_address(addr)
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            return "blocked_ip", ()
    return ("ok", addresses) if addresses else ("dns_error", ())


class PublicJsonClient:
    def __init__(self, timeout: float, interval: float, *, host_intervals: dict[str, float] | None = None):
        self.timeout = timeout
        self.interval = interval
        self.host_intervals = host_intervals or {}
        self.context = ssl.create_default_context()
        self.lock = threading.Lock()
        self.next_request: dict[str, float] = {}
        self.rate_limited: set[str] = set()

    def request_slot(self, host: str) -> bool:
        with self.lock:
            if host in self.rate_limited:
                return False
            now = time.monotonic()
            start = max(now, self.next_request.get(host, now))
            self.next_request[host] = start + self.host_intervals.get(host, self.interval)
        time.sleep(start - now)
        with self.lock:
            return host not in self.rate_limited

    def get(self, url: str) -> Response:
        for _ in range(4):
            try:
                addr = http_address(url)
            except ValueError:
                return Response("blocked_url")
            status, addresses = resolve_public(addr.host, addr.port)
            if status != "ok":
                return Response(status)
            host = gateway_host(url)
            if host == "dweb.link":  # The IPFS Foundation gateways share one backend.
                host = "ipfs.io"
            if not self.request_slot(host):
                return Response("rate_limit_skipped")
            response = self.request(url, addr, addresses)
            if response.http_status == 429:
                with self.lock:
                    self.rate_limited.add(host)
            if response.status != "redirect":
                return response
            url = response.final_url
        return Response("too_many_redirects")

    def request(self, url: str, addr: Address, addresses: tuple[str, ...]) -> Response:
        deadline = time.monotonic() + self.timeout
        conn = http.client.HTTPConnection(addr.host, port=addr.port, timeout=self.timeout)
        status = None
        try:
            # Connect to a checked address while retaining the HTTP Host and HTTPS TLS identity.
            for address in addresses:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return Response("timeout")
                try:
                    conn.sock = socket.create_connection((address, addr.port), min(2.0, remaining))
                    break
                except OSError:
                    continue
            if conn.sock is None:
                return Response("connect_error")
            conn.auto_open = False
            conn.sock.settimeout(max(0.01, deadline - time.monotonic()))
            if addr.scheme == "https":
                conn.sock = self.context.wrap_socket(conn.sock, server_hostname=addr.host)
            conn.request("GET", addr.path, headers={
                "Accept": "application/json, text/plain;q=0.8, */*;q=0.1",
                "Accept-Encoding": "identity",
                "User-Agent": "RugpullRadarGraph/1.0 (Web Mining metadata study)",
            })
            with conn.getresponse() as response:
                status = response.status
                if status in REDIRECTS and (location := response.getheader("Location")):
                    return Response("redirect", status, final_url=urljoin(url, location))
                if status in {404, 410}:
                    return Response("not_found", status)
                if status != 200:
                    return Response("http_error", status)
                raw = bytearray()
                while len(raw) <= MAX_BODY:
                    if time.monotonic() > deadline:
                        return Response("timeout", status)
                    block = response.read1(min(16384, MAX_BODY + 1 - len(raw)))
                    if not block:
                        break
                    raw.extend(block)
                if len(raw) > MAX_BODY:
                    return Response("too_large", status)
                body = parse_json(raw)
                return Response("json", status, body, url) if body is not None else Response("invalid_json", status)
        except TimeoutError:
            return Response("timeout", status)
        except ssl.SSLError:
            return Response("tls_error", status)
        except (OSError, http.client.HTTPException, UnicodeError, ValueError):
            return Response("transport_error", status)
        finally:
            conn.close()
