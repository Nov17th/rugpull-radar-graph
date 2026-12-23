"""Draw the golden-set sample from a labelled tokens table (docs/GOLDEN_SET.md, "Sample").

Frame: tokens created in the chosen split, exclude = false and quoted in SOL (the evaluation denominator).
Strata: label (0 / 1) x near-threshold (yes / no). The near-threshold rule was fixed by TV3's audit plan before
any golden-set work (tools/tv3/audit/PLAN.md in commit 3799c6c) and is repeated in NEAR_THRESHOLD.
Each stratum is a simple random sample without replacement (mints sorted, numpy default_rng(seed)); every sampled
token carries the weight N_h / n_h, so estimates for the whole frame stay unbiased.

Outputs in data/golden/<name>/ (data/ is never committed):
  key.csv       private: gid, mint, label, stratum, weight and the label fields of the table (for the fidelity check)
  strata.csv    N_h, n_h per stratum
  blind.csv     what reviewers get: gid, mint, creation time; rows shuffled, no label, no stratum
  reviewer_1.csv, reviewer_2.csv  empty sheets (gid, mint, verdict, confidence, reason), never overwritten
  protocol.json seed, sizes, input file hash, date

Example (development test set, 24-27 Aug):
    python -m src.golden.sample --tokens data/processed/dev/tokens.parquet --name dev
The final test set (21 Sep - 6 Oct) is locked until 22 Dec: --split final needs --unlock-test (src/lock.py). Its
tokens table has no label column after scripts/split_final_labels.py; labels_final.parquet is joined back:
    python -m src.golden.sample --tokens data/processed/final/tokens.parquet --split final --name final --unlock-test
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import DATA, FINAL, PROC, SOL_VIRTUAL_RESERVE_0, SPLITS
from src.data.hf_files import parse_day

GOLDEN = DATA / "golden"
SEED = 20261220
N_PER_CLASS = 100
NEAR_SHARE = 0.30  # share of each class drawn from its near-threshold stratum

# Near a threshold of the label rule (TV3 audit plan, step 2). A token is near when any line holds.
NEAR_THRESHOLD = {
    "floor": "max_real_sol_24h BETWEEN 0.08 AND 0.12",
    "late_trades": "n_late_trades BETWEEN 4 AND 6",
    "late_wallets": "n_late_wallets BETWEEN 2 AND 4",
    "drain": "peak_1h > 0 AND last_1h / peak_1h BETWEEN 0.008 AND 0.012",
    "gap": "gaplate_min BETWEEN 50 AND 70",
}
KEY_FIELDS = ["creator", "created_ts", "graduated_ts", "grad_24h", "n_trades_1h", "peak_1h", "last_1h", "drained_1h",
              "n_trades_24h", "n_late_trades", "n_late_wallets", "max_real_sol_24h", "gaplate_min",
              "is_mayhem_mode"]


def split_range(split: str) -> tuple[int, int]:
    lo, hi = FINAL["test"] if split == "final" else SPLITS[split]
    return int(parse_day(lo).timestamp()), int(parse_day(hi).timestamp())


def fetch_quote(lo: int, hi: int, out: Path) -> Path:
    """Virtual SOL reserve at creation for tokens created in [lo, hi), from the few Hugging Face create files that
    cover the window (for tokens tables built before the quote rule; the v1.0 pipeline excludes them itself)."""
    from src.data.build_tables import connect, _url_list
    from src.data.hf_files import files_covering

    paths = files_covering("create", datetime.fromtimestamp(lo, timezone.utc), datetime.fromtimestamp(hi, timezone.utc))
    con = connect()
    out.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"""COPY (SELECT mint, epoch(block_time)::BIGINT AS created_ts, virtual_sol_reserves
                          FROM read_parquet({_url_list(paths)})
                          WHERE epoch(block_time) >= {lo} AND epoch(block_time) < {hi})
                    TO '{out.as_posix()}' (FORMAT parquet)""")
    return out


def token_source(con, tokens: Path, labels: Path | None) -> str:
    """SQL source for the tokens table. After scripts/split_final_labels.py the final tokens table keeps 12 columns
    and the label columns live in labels_final.parquet: join it back (by default the file next to tokens)."""
    cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{tokens.as_posix()}'").fetchall()}
    if "label" in cols:
        return f"'{tokens.as_posix()}'"
    labels = labels or tokens.with_name("labels_final.parquet")
    if not labels.exists():
        raise ValueError(f"{tokens} has no label column and {labels} does not exist")
    return f"(SELECT * FROM '{tokens.as_posix()}' JOIN '{labels.as_posix()}' USING (mint))"


def frame(con, src: str, lo: int, hi: int, creates: Path | None) -> pd.DataFrame:
    cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
    missing = ({"mint", "label", "exclude"} | set(KEY_FIELDS) - {"is_mayhem_mode"}) - cols
    if missing:
        raise ValueError(f"the tokens table lacks {sorted(missing)}")
    near = " OR ".join(f"coalesce({c}, false)" for c in NEAR_THRESHOLD.values())
    flags = ", ".join(f"coalesce({c}, false) AS near_{k}" for k, c in NEAR_THRESHOLD.items())
    quote = ""
    if creates is not None:  # tokens built before the quote rule: drop non-SOL quotes here
        quote = (f"AND mint IN (SELECT mint FROM '{creates.as_posix()}' "
                 f"WHERE virtual_sol_reserves = {SOL_VIRTUAL_RESERVE_0})")
    keep = [c for c in KEY_FIELDS if c in cols]
    df = con.execute(f"""
        SELECT mint, label, ({near}) AS near, {flags}, {', '.join(keep)}
        FROM {src}
        WHERE created_ts >= {lo} AND created_ts < {hi} AND NOT exclude {quote}
        ORDER BY mint""").df()
    if creates is not None:
        lost, other = con.execute(f"""
            SELECT count(*) FILTER (WHERE c.mint IS NULL),
                   count(*) FILTER (WHERE c.virtual_sol_reserves <> {SOL_VIRTUAL_RESERVE_0})
            FROM {src} t LEFT JOIN '{creates.as_posix()}' c USING (mint)
            WHERE t.created_ts >= {lo} AND t.created_ts < {hi} AND NOT t.exclude""").fetchone()
        if lost:
            raise ValueError(f"{lost:,} tokens of the window are missing from {creates}")
        print(f"quote rule: {other:,} non-SOL tokens dropped")
    return df


def draw(df: pd.DataFrame, n_per_class: int = N_PER_CLASS, near_share: float = NEAR_SHARE,
         seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified SRSWOR. Strata in a fixed order (label 0 before 1, near before clear); df sorted by mint."""
    rng = np.random.default_rng(seed)
    parts, strata = [], []
    for label in (0, 1):
        n_near = int(round(n_per_class * near_share))
        for near, want in ((True, n_near), (False, n_per_class - n_near)):
            pop = df[(df.label == label) & (df.near == near)].sort_values("mint")
            n = min(want, len(pop))
            pick = pop.iloc[np.sort(rng.choice(len(pop), size=n, replace=False))] if n else pop.iloc[:0]
            name = f"L{label}_{'near' if near else 'clear'}"
            strata.append({"stratum": name, "label": label, "near": near, "N_h": len(pop), "n_h": n})
            parts.append(pick.assign(stratum=name, N_h=len(pop), n_h=n, weight=len(pop) / n if n else 0.0))
    smp = pd.concat(parts, ignore_index=True)
    # Blind IDs: assigned after a separate shuffle, so the ID says nothing about the stratum
    smp = smp.iloc[rng.permutation(len(smp))].reset_index(drop=True)
    smp.insert(0, "gid", [f"G{i + 1:03d}" for i in range(len(smp))])
    return smp, pd.DataFrame(strata)


def write_sheets(out: Path, blind: pd.DataFrame) -> None:
    """Empty reviewer sheets in gid order. An existing sheet is kept (it may already hold verdicts)."""
    for k in (1, 2):
        f = out / f"reviewer_{k}.csv"
        if not f.exists():
            sheet = blind[["gid", "mint"]].sort_values("gid").assign(verdict="", confidence="", reason="")
            sheet.to_csv(f, index=False)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=Path, default=PROC / "tokens.parquet")
    ap.add_argument("--labels", type=Path,
                    help="label columns split off the tokens table (default: labels_final.parquet next to it)")
    ap.add_argument("--split", default="test", choices=["test", "val", "train", "final"])
    ap.add_argument("--name", required=True, help="output folder under data/golden/")
    ap.add_argument("--creates", type=Path, help="creates table with virtual_sol_reserves (old tokens tables)")
    ap.add_argument("--fetch-creates", action="store_true",
                    help="read virtual_sol_reserves for the window from Hugging Face (old tokens tables)")
    ap.add_argument("--n-per-class", type=int, default=N_PER_CLASS)
    ap.add_argument("--near-share", type=float, default=NEAR_SHARE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--unlock-test", action="store_true")
    a = ap.parse_args()

    lo, hi = split_range(a.split)
    from src.lock import require_unlock
    require_unlock(lo, hi, a.unlock_test, "golden-set sampling")
    out = GOLDEN / a.name
    out.mkdir(parents=True, exist_ok=True)
    # The quote rule: v1.0 tokens tables already fold it into exclude; applying it again changes nothing, and it
    # is required for tables built before it (pilot of 14 Dec). Use the shared creates table when it has the column.
    creates = a.creates
    if a.fetch_creates:
        creates = fetch_quote(lo, hi, out / "creates_window.parquet")
    con = duckdb.connect()
    shared = PROC / "creates.parquet"
    if creates is None and shared.exists() and con.execute(
            f"SELECT count(*) FROM parquet_schema('{shared.as_posix()}') WHERE name = 'virtual_sol_reserves'"
    ).fetchone()[0]:
        creates = shared
    if creates is None:
        print("no creates table: assuming tokens.exclude already applies the quote rule (v1.0 pipeline)")
    src = token_source(con, a.tokens, a.labels)
    df = frame(con, src, lo, hi, creates)
    smp, strata = draw(df, a.n_per_class, a.near_share, a.seed)

    smp.to_csv(out / "key.csv", index=False)
    strata.to_csv(out / "strata.csv", index=False)
    blind = smp[["gid", "mint", "created_ts"]].copy()
    blind["created_utc"] = pd.to_datetime(blind.created_ts, unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
    blind.drop(columns="created_ts").to_csv(out / "blind.csv", index=False)
    write_sheets(out, blind)
    (out / "protocol.json").write_text(json.dumps({
        "split": a.split, "window_utc": [lo, hi], "seed": a.seed, "n_per_class": a.n_per_class,
        "near_share": a.near_share, "near_threshold": NEAR_THRESHOLD,
        "tokens": str(a.tokens), "tokens_sha256": sha256(a.tokens),
        "labels": None if src.startswith("'") else str(a.labels or a.tokens.with_name("labels_final.parquet")),
        "quote_rule": ("tokens.exclude" if creates is None
                       else f"{creates}: virtual_sol_reserves = {SOL_VIRTUAL_RESERVE_0}"),
        "frame_size": len(df), "drawn_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    print(strata.to_string(index=False))
    print(f"frame {len(df):,} tokens -> {len(smp)} sampled -> {out}")


if __name__ == "__main__":
    main()
