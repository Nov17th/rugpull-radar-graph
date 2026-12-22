"""Shared code for the graph baselines: nodes, features and the token-token graph."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import OUT
from src.graph.token_graph import M_PREV, m_suffix
from src.models import gbt
from src.models.gbt import DROP_FEATURES, amb_view, feature_cols, split


def load_nodes(t: int, splits: dict, restrict_k: int | None = None, m_prev: int = M_PREV):
    """Return (df in node order, feature column names, row-normalized in-edge matrix P, raw in-edge matrix A,
    train/val/test node indices).

    df holds every token (tokens outside the scored range stay as context). Scored set: tokens still open at
    checkpoint t (open_t = 1), not excluded, with a label (when the table has labels). restrict_k: also keep only tokens that have
    graph_feats_<t>s_k{restrict_k}, like `python -m src.models.gbt --restrict`.
    m_prev: read the graph built with that many earlier tokens per wallet (src.graph.token_graph --m-prev).
    """
    g = np.load(OUT / f"token_graph_{t}s{m_suffix(m_prev)}.npz", allow_pickle=True)
    mints = g["mint"]
    df = pd.read_parquet(OUT / f"features_{t}s.parquet")
    df = df.set_index("mint").reindex(mints).reset_index().rename(columns={"index": "mint"})
    # Same feature changes as the GBT baseline (src.models.gbt.prepare), without dropping rows: every token stays a node.
    df = amb_view(df.drop(columns=DROP_FEATURES, errors="ignore"), gbt.AMB)   # one version of history columns
    if {"real_sol_now", "real_sol_max"} <= set(df.columns) and "real_sol_frac" not in df:
        df["real_sol_frac"] = df.real_sol_now / df.real_sol_max.where(df.real_sol_max > 0)
    cols = feature_cols(df)
    df["in_eval"] = (df.exclude == False) & (df.open_t == 1)  # noqa: E712
    if "label" in df:  # the final test tables have no label
        df["in_eval"] &= df.label.notna()
    if restrict_k:
        keep = set(pd.read_parquet(OUT / f"graph_feats_{t}s_k{restrict_k}.parquet", columns=["mint"]).mint)
        df["in_eval"] &= df.mint.isin(keep)
    df["node"] = np.arange(len(df))
    parts = {k: v[v.in_eval].node.to_numpy() for k, v in split(df, splits).items()}
    n = len(df)
    A = sp.csr_matrix((g["w"], (g["dst"], g["src"])), shape=(n, n))  # row = receiving node
    deg = np.asarray(A.sum(axis=1)).ravel()
    P = sp.diags(1.0 / np.maximum(deg, 1e-12)) @ A
    return df, cols, P.tocsr(), A, parts


def scale_stats(X: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of sign·log1p|x| on the train rows, saved with the model for scoring."""
    X = np.sign(X[train_idx]) * np.log1p(np.abs(X[train_idx]))
    return np.nanmean(X, axis=0), np.nanstd(X, axis=0)


def transform(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """sign·log1p|x|, then standardize with the train statistics; NaN -> 0 (the train mean)."""
    X = np.sign(X) * np.log1p(np.abs(X))
    X = (X - mu) / np.where(sd > 0, sd, 1.0)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
