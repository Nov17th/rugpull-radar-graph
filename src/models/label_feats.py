"""Time-safe known labels of neighbors, shared by the label-aware graph baselines.

The graph is the directed token-token graph (src/graph/token_graph.py): an edge j -> i only goes from an
earlier token to a later one. The outcome of neighbor j counts as "known" when scoring token i if it happened
before h_i = the start of the hour in which i was created:
  bad  = drain_ts < h_i (when the drain is certain = created + 3600)
  good = graduated_ts < h_i or (label = 1, outcome_ts < h_i)
  Only outcomes of non-excluded tokens count (exclude = false).
h_i is earlier than the checkpoint, so this is stricter than the leakage rule in docs/CONVENTIONS.md.
Token i never sees its own label (there is no edge i -> i, and the outcome of i happens after h_i).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import OUT


def outcome_times(mints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(good_ts, bad_ts, created_ts) in the order of `mints`; inf when that outcome has not happened."""
    need = ["created_ts", "drain_ts", "graduated_ts", "label", "exclude", "outcome_ts"]
    tk = pd.read_parquet(OUT / "tokens.parquet")
    if not set(need) <= set(tk.columns):
        # final test tables: the outcome columns were moved to labels_final.parquet (read only when scoring
        # is unlocked; still only outcomes known before h_i are used)
        lab = pd.read_parquet(OUT / "labels_final.parquet")
        tk = tk.merge(lab[["mint", *[c for c in need if c not in tk]]], on="mint", how="left")
    tk = tk[["mint", *need]].set_index("mint").reindex(mints)
    fl = lambda s: s.astype("float64").fillna(np.inf).to_numpy()
    ok = ~tk.exclude.fillna(True).astype(bool)  # excluded tokens (incl. graduation within 5 s) never count
    grad = fl(tk.graduated_ts.where(ok))
    surv = fl(tk.outcome_ts.where((tk.label == 1) & ok))
    bad = fl(tk.drain_ts.where(ok))  # bad = when the drain is certain (drain_ts), never rug_ts
    return np.minimum(grad, surv), bad, tk.created_ts.astype("float64").to_numpy()


def known_split(A: sp.csr_matrix, mints: np.ndarray, step: int = 3600):
    """Split A (row = receiving node i, column = neighbor j) into Wg (j known good), Wb (j known bad), Wu (unknown)."""
    good_ts, bad_ts, created = outcome_times(mints)
    A = A.tocsr()
    rows = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    h = created[rows] - np.mod(created[rows], step)
    j = A.indices
    kb = bad_ts[j] < h
    kg = (good_ts[j] < h) & ~kb  # both (rare): count as bad
    def mask(m):
        # copy indices/indptr: eliminate_zeros works in place and must not corrupt A or the other matrices
        return sp.csr_matrix((A.data * m, A.indices.copy(), A.indptr.copy()), shape=A.shape)
    Wg, Wb = mask(kg), mask(kb)
    Wu = mask(~(kg | kb))
    for W in (Wg, Wb, Wu):
        W.eliminate_zeros()
    return Wg, Wb, Wu


def rowsum(W) -> np.ndarray:
    return np.asarray(W.sum(axis=1)).ravel()


def label_prop(Wg, Wb, Wu, prior: float, lam: float = 1.0, iters: int = 2) -> np.ndarray:
    """Time-safe label propagation: s_i = (Σ_good w + Σ_unknown w·s_j + λ·prior) / (Σ w + λ).

    A known neighbor contributes its true label (1 good, 0 bad); an unknown neighbor contributes its own estimate
    s_j (built from information before h_j <= h_i, so still no leakage). The graph has no cycles, so `iters`
    steps give the exact result up to depth `iters`.
    """
    g, tot = rowsum(Wg), rowsum(Wg) + rowsum(Wb) + rowsum(Wu)
    s = np.full(Wg.shape[0], prior)
    for _ in range(iters):
        s = (g + Wu @ s + lam * prior) / (tot + lam)
    return s


def label_features(A: sp.csr_matrix, mints: np.ndarray, prior: float) -> pd.DataFrame:
    """Neighbor label features (label trick), in node order."""
    Wg, Wb, Wu = known_split(A, mints)
    g, b, u = rowsum(Wg), rowsum(Wb), rowsum(Wu)
    k = g + b
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "nbl_good_w": g, "nbl_bad_w": b, "nbl_known_frac": np.where(g + b + u > 0, k / (g + b + u), np.nan),
            "nbl_good_rate": np.where(k > 0, g / k, np.nan),
            "nbl_lp1": label_prop(Wg, Wb, Wu, prior, iters=1),
            "nbl_lp3": label_prop(Wg, Wb, Wu, prior, iters=3),
        })
    return out.astype(np.float32)


def train_prior(df: pd.DataFrame, parts: dict) -> float:
    return float(df.label.iloc[parts["train"]].mean())
