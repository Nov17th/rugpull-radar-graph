"""List the Parquet files of the Hugging Face dataset (cached) and select files by time range.

Files are named <kind>_<YYYYmmddTHHMMSS>.parquet; the timestamp is the END of the data in the file (UTC),
so file i holds the events in (ts_{i-1}, ts_i].
"""
import json
import re
from datetime import datetime, timezone

from src.config import HF_REPO, RAW

TREE_CACHE = RAW / "hf_tree.json"
_TS = re.compile(r"_(\d{8}T\d{6})\.parquet$")


def _all_paths(refresh: bool = False) -> list[str]:
    if refresh or not TREE_CACHE.exists():
        from huggingface_hub import HfApi

        RAW.mkdir(parents=True, exist_ok=True)
        items = HfApi().list_repo_tree(HF_REPO, repo_type="dataset", recursive=True)
        paths = sorted(f.path for f in items if f.path.endswith(".parquet"))
        TREE_CACHE.write_text(json.dumps(paths, indent=0))
    return json.loads(TREE_CACHE.read_text())


def list_files(kind: str) -> list[tuple[datetime, str]]:
    out = []
    for p in _all_paths():
        if f"/{kind}/" in p and (m := _TS.search(p)):
            ts = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            out.append((ts, p))
    return sorted(out)


def files_covering(kind: str, start: datetime, end: datetime) -> list[str]:
    """Files that may hold events in [start, end)."""
    sel, prev = [], None
    for ts, p in list_files(kind):
        if ts >= start and (prev is None or prev < end):
            sel.append(p)
        prev = ts
    return sel


def parse_day(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
