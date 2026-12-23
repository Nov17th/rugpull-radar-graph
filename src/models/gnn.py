"""GNN baselines on the directed, time-safe token-token graph (src/graph/token_graph.py): GraphSAGE and BWGNN.

Plain torch (sparse matrix products, full graph per step); a 4 GB GPU is enough, CPU works but is slow.
- GraphSAGE (Hamilton et al., 2017), mean aggregator, 2 layers: h_i' = ReLU(W_self h_i + W_nb mean_{j->i} h_j).
- BWGNN (Tang et al., 2022): Beta wavelet filters of order 2 on L = I - P, P = row-normalized in-edge matrix.
  The original uses the symmetric Laplacian; the directed one is used here so that no token receives
  information from a token created later.

Same inputs and protocol as XGB-Graph and the GBT baseline (docs/EVALUATION.md):
- features from graph_common.load_nodes, standardized with the train statistics; neighbor labels are used only
  with --label-feats (src/models/label_feats.py), and the result name gets _lbl;
- every token is a node, but the loss, the choices and the scores use open, non-excluded tokens only;
- the number of epochs is chosen by PR-AUC on the last train day, parameters on validation with the first seed;
  each seed is then refitted on the whole train range with its number of epochs;
- the MCC threshold is chosen on validation. The final test set is locked (src/lock.py).

Examples:
    PROC_OUT=dev python -m src.models.gnn --model sage --tag dev
    PROC_OUT=dev python -m src.models.gnn --model bwgnn --tag dev --label-feats
    PROC_OUT=final python -m src.models.gnn --model sage --load sage_dev --tag final --unlock-test
"""
import argparse
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import beta as beta_fn
from sklearn.metrics import average_precision_score

from src import preds
from src.config import CHECKPOINTS, EXPERIMENTS, FINAL, SPLITS
from src.eval import DAY_S, best_threshold, report
from src.lock import require_unlock
from src.models import gbt
from src.models.graph_common import load_nodes, scale_stats, transform
from src.models.label_feats import label_features, train_prior

HIDDEN, LAYERS, ORDER, WEIGHT_DECAY = 64, 2, 2, 5e-4
GRID = {"lr": [0.003, 0.01], "dropout": [0.2, 0.5]}
MAX_EPOCHS, EVAL_EVERY, PATIENCE = 400, 5, 60


class SAGE(nn.Module):
    def __init__(self, f_in: int, dropout: float, hidden: int = HIDDEN):
        super().__init__()
        dims = [f_in] + [hidden] * LAYERS
        self.self_lin = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.nb_lin = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, P):
        for own, nb in zip(self.self_lin, self.nb_lin):
            x = self.drop(torch.relu(own(x) + nb(torch.sparse.mm(P, x))))
        return self.out(x).squeeze(-1)


def beta_thetas(d: int) -> list[list[float]]:
    """Coefficients, in powers of L, of the Beta wavelets (x/2)^i (1 - x/2)^(d-i) / B(i+1, d+1-i), i = 0..d."""
    out = []
    for i in range(d + 1):
        p = np.polynomial.Polynomial([0, 0.5]) ** i * np.polynomial.Polynomial([1, -0.5]) ** (d - i)
        c = p.coef / beta_fn(i + 1, d + 1 - i)
        out.append([float(v) for v in np.pad(c, (0, d + 1 - len(c)))])
    return out


class BWGNN(nn.Module):
    def __init__(self, f_in: int, dropout: float, hidden: int = HIDDEN):
        super().__init__()
        self.thetas = beta_thetas(ORDER)
        self.enc = nn.Sequential(nn.Linear(f_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(hidden * (ORDER + 1), hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, x, P):
        powers = [self.enc(x)]
        for _ in range(ORDER):                       # L^k h, with L h = h - P h
            powers.append(powers[-1] - torch.sparse.mm(P, powers[-1]))
        return self.dec(torch.cat([sum(c * h for c, h in zip(th, powers)) for th in self.thetas], dim=1)).squeeze(-1)


MODELS = {"sage": SAGE, "bwgnn": BWGNN}


def to_torch(P, device) -> torch.Tensor:
    P = P.tocoo()
    idx = torch.from_numpy(np.vstack([P.row, P.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(P.data.astype(np.float32)), P.shape,
                                   check_invariants=False).coalesce().to(device)


def inputs(t: int, splits: dict, use_labels: bool, device, stats: dict | None = None):
    """(node table, X, P, node indices per split, train statistics); the statistics are computed when None."""
    df, cols, P, A, parts = load_nodes(t, splits)
    X = df[cols].to_numpy(dtype=np.float64, na_value=np.nan)
    prior = None
    if use_labels:
        prior = stats["prior"] if stats else train_prior(df, parts)
        L = label_features(A, df.mint.to_numpy(), prior)
        X, cols = np.hstack([X, L.to_numpy(dtype=np.float64)]), cols + list(L.columns)
    if stats is None:
        mu, sd = scale_stats(X, parts["train"])
        stats = {"cols": cols, "mu": mu, "sd": sd, "prior": prior}
    elif stats["cols"] != cols:
        sys.exit(f"[{t}s] the feature columns differ from the ones the model was trained on")
    X = torch.from_numpy(transform(X, stats["mu"], stats["sd"])).to(device)
    return df, X, to_torch(P, device), parts, stats


def predict(model, X, P) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X, P)).cpu().numpy()


def train(kind: str, X, P, y: np.ndarray, rows: np.ndarray, params: dict, seed: int, epochs: int = MAX_EPOCHS,
          stop: np.ndarray | None = None):
    """Fit on the nodes `rows`. With `stop`, return the state at the epoch with the best PR-AUC on those nodes.

    Returns (model, number of epochs)."""
    torch.manual_seed(seed)
    model = MODELS[kind](X.shape[1], params["dropout"]).to(X.device)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=WEIGHT_DECAY)
    idx = torch.tensor(rows, device=X.device)
    target = torch.from_numpy(y[rows].astype(np.float32)).to(X.device)
    pos = float(y[rows].mean())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=X.device))
    best, state, n_best = -1.0, None, epochs
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss_fn(model(X, P)[idx], target).backward()
        opt.step()
        if stop is not None and ep % EVAL_EVERY == 0:
            ap = average_precision_score(y[stop], predict(model, X, P)[stop])
            if ap > best:
                best, n_best = ap, ep
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif ep - n_best >= PATIENCE:
                break
    if state is not None:
        model.load_state_dict(state)
    return model, n_best


def run_checkpoint(kind: str, t: int, splits: dict, seeds, name: str, device, use_labels: bool = False,
                   unlock: bool = False) -> dict:
    for k, rng in splits.items():
        require_unlock(*gbt.day_range(rng), unlock, f"the {k} split")
    t0 = time.time()
    df, X, P, parts, stats = inputs(t, splits, use_labels, device)
    y = df.label.fillna(0).astype(int).to_numpy()    # only labelled nodes are in parts
    tr = parts["train"]
    last_day = df.created_ts.to_numpy()[tr] >= gbt.day_range(splits["train"])[1] - DAY_S
    fit, stop = tr[~last_day], tr[last_day]
    if not len(fit) or len(np.unique(y[stop])) < 2:
        raise ValueError(f"cannot early-stop on the last train day: {len(fit)} fit rows, {len(stop)} stop rows")

    grid = []
    for values in itertools.product(*GRID.values()):  # parameters: validation, first seed
        pr = dict(zip(GRID, values))
        model, n_ep = train(kind, X, P, y, fit, pr, seeds[0], stop=stop)
        ap = float(average_precision_score(y[parts["val"]], predict(model, X, P)[parts["val"]]))
        grid.append({**pr, "epochs": n_ep, "val_pr_auc": ap})
        print(f"[{name} {t}s] {pr}: {n_ep} epochs, val PR-AUC {ap:.4f} ({time.time() - t0:.0f}s)", flush=True)
    top = max(grid, key=lambda g: g["val_pr_auc"])
    params = {k: top[k] for k in GRID}

    out = {k: df.iloc[parts[k]][[c for c in preds.BASE_COLS if c in df]].reset_index(drop=True) for k in ("val", "test")}
    for v in out.values():
        v["label"] = v["label"].astype(int)
    mdir = gbt.MODELS_DIR / name
    mdir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in seeds:
        n_ep = top["epochs"] if seed == seeds[0] else train(kind, X, P, y, fit, params, seed, stop=stop)[1]
        model, _ = train(kind, X, P, y, tr, params, seed, epochs=n_ep)
        score, sc = predict(model, X, P), f"score_s{seed}"
        for k in out:
            out[k][sc] = score[parts[k]]
        thr = best_threshold(out["val"].label.to_numpy(), out["val"][sc].to_numpy())
        runs.append({"seed": seed, "params": params, "epochs": n_ep, "thr": thr,
                     "val": report(out["val"], sc, thr), "test": report(out["test"], sc, thr)})
        torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "kind": kind, "params": params,
                    "seed": seed, "t": t, "stats": stats, "splits": splits}, mdir / f"{t}s_s{seed}.pt")
        print(f"[{name} {t}s] seed {seed}: {n_ep} epochs, val PR-AUC {runs[-1]['val']['all']['pr_auc']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    preds.write(pd.concat([v.assign(split=k) for k, v in out.items()], ignore_index=True), name, t)

    def agg(s, g, k):
        v = [r[s][g][k] for r in runs]
        return float(np.mean(v)), float(np.std(v))
    summary = {s: {g: {k: agg(s, g, k) for k in ("pr_auc", "roc_auc", "mcc")} for g in ("all", "new_creator")}
               for s in ("val", "test")}
    return {"checkpoint_s": t, "features": stats["cols"], "grid": grid, "summary": summary, "runs": runs}


def score_checkpoint(kind: str, t: int, load_name: str, out_name: str, score_range, unlock: bool, device,
                     use_labels: bool = False, split_name: str = "final") -> int:
    """Score the tokens created in score_range with the models saved under load_name; no retraining."""
    require_unlock(*gbt.day_range(score_range), unlock, f"scoring {score_range[0]} - {score_range[1]}")
    files = sorted((gbt.MODELS_DIR / load_name).glob(f"{t}s_s*.pt"))
    val = preds.read(load_name, t)
    if not files or val is None:
        sys.exit(f"no saved models or preds for {load_name} at {t}s: train it first")
    saved = [torch.load(f, map_location="cpu", weights_only=False) for f in files]   # files written by this module
    stats = saved[0]["stats"]
    if saved[0]["kind"] != kind or use_labels != (stats["prior"] is not None):
        sys.exit(f"{load_name} is a {saved[0]['kind']} model trained "
                 f"{'without' if stats['prior'] is None else 'with'} --label-feats")
    df, X, P, parts, _ = inputs(t, {"score": tuple(score_range)}, use_labels, device, stats)
    out = df.iloc[parts["score"]][[c for c in preds.BASE_COLS if c in df]].reset_index(drop=True)
    for s in saved:
        model = MODELS[kind](X.shape[1], s["params"]["dropout"]).to(device)
        model.load_state_dict(s["state"])
        out[f"score_s{s['seed']}"] = predict(model, X, P)[parts["score"]]
    preds.write(pd.concat([val[val.split == "val"], out.assign(split=split_name)], ignore_index=True), out_name, t)
    return len(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    for k in ("train", "val", "test"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("START", "END"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--label-feats", action="store_true", help="add known neighbor labels; result name gets _lbl")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--load", metavar="MODEL_TAG", help="score mode: use the models saved as MODEL_TAG")
    ap.add_argument("--score", nargs=2, metavar=("START", "END"), default=list(FINAL["test"]),
                    help="score mode: creation range to score (default: final test set)")
    ap.add_argument("--split-name", default="final", help="score mode: value of the split column")
    ap.add_argument("--unlock-test", action="store_true", help="allow the final test set (from 22 Dec only)")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    name = a.model + ("_lbl" if a.label_feats else "") + f"_{a.tag}"
    print(f"{name} on {device}", flush=True)

    if a.load:
        for t in a.checkpoints:
            n = score_checkpoint(a.model, t, a.load, name, tuple(a.score), a.unlock_test, device, a.label_feats,
                                 a.split_name)
            print(f"[{t}s] scored {n:,} tokens with {a.load}", flush=True)
        return

    splits = {k: tuple(getattr(a, k)) if getattr(a, k) else SPLITS[k] for k in ("train", "val", "test")}
    results = []
    EXPERIMENTS.mkdir(exist_ok=True)
    out = EXPERIMENTS / f"{name}.json"
    for t in a.checkpoints:
        results.append(run_checkpoint(a.model, t, splits, a.seeds, name, device, a.label_feats, a.unlock_test))
        out.write_text(json.dumps({"splits": splits, "results": results}, indent=2), encoding="utf-8")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for r in results:
        v, s = r["summary"]["val"], r["summary"]["test"]
        print(f"{r['checkpoint_s']:>4}s val PR-AUC {v['all']['pr_auc'][0]:.3f} "
              f"(new creator {v['new_creator']['pr_auc'][0]:.3f}) | test PR-AUC {s['all']['pr_auc'][0]:.3f} "
              f"(new creator {s['new_creator']['pr_auc'][0]:.3f})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
