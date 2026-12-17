"""Per-token prediction files, the interface between models and src/evaluate.py.

experiments/preds/<model>_<tag>_<t>s.parquet, one row per scored token:
  mint, created_ts, label, is_new_creator, open_t, split, score_s0, score_s1, ...
split is "val", "test" (development test set) or "final" (final test set). Final rows have no label: it is
joined from labels_final.parquet by src/evaluate.py. A final file also carries the validation rows of the run
that trained the models, so the MCC threshold is chosen on the same validation scores.
Any model can write this file; src/evaluate.py averages the score_s* columns.
"""
import pandas as pd

from src.config import EXPERIMENTS

PREDS_DIR = EXPERIMENTS / "preds"
BASE_COLS = ["mint", "created_ts", "label", "is_new_creator", "open_t", "split"]


def path(name: str, t: int):
    return PREDS_DIR / f"{name}_{t}s.parquet"


def score_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("score_s")]


def write(df: pd.DataFrame, name: str, t: int) -> None:
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    cols = [c for c in BASE_COLS if c in df.columns] + score_cols(df)
    df[cols].to_parquet(path(name, t), index=False)


def read(name: str, t: int) -> pd.DataFrame | None:
    f = path(name, t)
    return pd.read_parquet(f) if f.exists() else None
