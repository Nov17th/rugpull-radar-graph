"""Time-safe known outcomes of neighbors, shared by the label-aware graph baselines.

The graph is the directed token-token graph (src/graph/token_graph.py): an edge j -> i only goes from an earlier
token to a later one. When token i is scored, h_i = the start of the hour in which i was created, and the outcome of
neighbor j is known under the rule of the main model (seed_snapshot in src/graph/propagate.py):
  - j is not excluded, is more than 24 h old at h_i, and has outcome_ts < h_i; otherwise j is unknown.
  - A known j is good if graduated_ts < h_i or label = 1, bad if it was drained in its first hour, and dead if
    neither. A known j that is both good and bad is left out.
  - Drains of the last 24 h (drain_ts, when the drain is certain) are counted apart, as in the main model.
h_i is earlier than the checkpoint, so this is stricter than the leakage rule in docs/CONVENTIONS.md.
Token i never sees its own label (there is no edge i -> i, and the outcome of i happens after h_i).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import LABEL_HORIZON_S, OUT


def outcome_times(mints: np.ndarray) -> pd.DataFrame:
    """created, known, good and bad times in the order of `mints`; inf when that outcome has not happened."""
    need = ["created_ts", "drain_ts", "graduated_ts", "label", "exclude", "outcome_ts"]
    tk = pd.read_parquet(OUT / "tokens.parquet")
    if not set(need) <= set(tk.columns):
        # final test tables: the outcome columns were moved to labels_final.parquet (read only when scoring
        # is unlocked; still only outcomes known before h_i are used)
        lab = pd.read_parquet(OUT / "labels_final.parquet")
        tk = tk.merge(lab[["mint", *[c for c in need if c not in tk]]], on="mint", how="left")
    tk = tk[["mint", *need]].set_index("mint").reindex(mints)
    ok = ~tk.exclude.fillna(True).astype(bool)  # excluded tokens (incl. graduation within 5 s) never count
    survived = tk.outcome_ts.where(tk.label == 1)
    times = pd.DataFrame({
        "known": tk.outcome_ts.where(tk.label.notna()).clip(lower=tk.created_ts + LABEL_HORIZON_S),
        "good": tk.graduated_ts.fillna(np.inf).clip(upper=survived.fillna(np.inf)),
        "bad": tk.drain_ts,  # never rug_ts
    }).where(ok).astype("float64").fillna(np.inf)
    return times.assign(created=tk.created_ts.astype("float64"))


def known_split(A: sp.csr_matrix, mints: np.ndarray) -> dict[str, sp.csr_matrix]:
    """The edges of A (row = receiving node i, column = neighbor j) by what is known of j at h_i: good, bad, dead or
    unknown. "drain_24h" holds the edges from tokens drained in the 24 h before h_i, whatever their class."""
    A = A.tocsr()
    times = outcome_times(mints)
    created = times.created.to_numpy()[np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))]
    h = created - np.mod(created, 3600)
    known, good, bad = (times[c].to_numpy()[A.indices] < h for c in ("known", "good", "bad"))
    recent = bad & (times.bad.to_numpy()[A.indices] >= h - 86_400)

    def edges(mask):
        # copy indices/indptr: eliminate_zeros works in place and must not corrupt A or the other matrices
        W = sp.csr_matrix((A.data * mask, A.indices.copy(), A.indptr.copy()), shape=A.shape)
        W.eliminate_zeros()
        return W
    return {"good": edges(known & good & ~bad), "bad": edges(known & bad & ~good),
            "dead": edges(known & ~good & ~bad), "unknown": edges(~known), "drain_24h": edges(recent)}


def rowsum(W) -> np.ndarray:
    return np.asarray(W.sum(axis=1)).ravel()


def label_prop(good: np.ndarray, total: np.ndarray, unknown: sp.csr_matrix, prior: float, lam: float = 1.0,
               iters: int = 2) -> np.ndarray:
    """Time-safe label propagation: s_i = (Σ_good w + Σ_unknown w·s_j + λ·prior) / (Σ w + λ).

    A known neighbor contributes its true label (1 good, 0 bad or dead); an unknown neighbor contributes its own
    estimate s_j (built from information before h_j <= h_i, so still no leakage). The graph has no cycles, so `iters`
    steps give the exact result up to depth `iters`.
    """
    s = np.full(len(good), prior)
    for _ in range(iters):
        s = (good + unknown @ s + lam * prior) / (total + lam)
    return s


def label_features(A: sp.csr_matrix, mints: np.ndarray, prior: float) -> pd.DataFrame:
    """Neighbor label features (label trick), in node order."""
    W = known_split(A, mints)
    good, bad, dead, unknown, drained = (rowsum(W[c]) for c in ("good", "bad", "dead", "unknown", "drain_24h"))
    known = good + bad + dead
    total = known + unknown
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "nbl_good_w": good, "nbl_bad_w": bad, "nbl_drain_24h_w": drained,
            "nbl_known_frac": np.where(total > 0, known / total, np.nan),
            "nbl_good_rate": np.where(known > 0, good / known, np.nan),
            "nbl_bad_rate": np.where(known > 0, bad / known, np.nan),
            "nbl_lp1": label_prop(good, total, W["unknown"], prior, iters=1),
            "nbl_lp3": label_prop(good, total, W["unknown"], prior, iters=3),
        })
    return out.astype(np.float32)


def train_prior(df: pd.DataFrame, parts: dict) -> float:
    return float(df.label.iloc[parts["train"]].mean())
