"""Feature-only GBT baseline (sklearn HistGradientBoosting) and the training loop shared by the main model.

Train mode (default): fit on train, choose parameters and the MCC threshold on validation, score validation and
the development test set, write experiments/preds/ and save the models in experiments/models/<model>_<tag>/.
Score mode (--load): score another table with saved models, without retraining. This is how the final test set
is scored by models trained on the development train set.

Rules (docs/CONVENTIONS.md):
- only non-excluded tokens open at t (open_t = 1) are used to train, choose thresholds and evaluate;
- early stopping uses the last day of the train range: the number of iterations is chosen on tokens created
  after the ones the trees are fitted on, as in real use, then the model is refitted on the whole train range
  with that number (--es last_day_refit, default). --es last_day keeps the early-stopped model (one train day
  fewer), --es random the former random 10% of the train rows;
- the feature drained_now (old 0.01 SOL rule) is replaced by real_sol_frac = real_sol_now / real_sol_max
  (NaN when the curve has no trade yet);
- the final test set is locked (src/lock.py): scoring it needs --unlock-test, from 22 Dec;
- history columns come in two versions for tokens drained in hour 1 that still graduate within 24 h
  (docs/CONVENTIONS.md, "Ambiguous outcome"). --amb drop (default) uses the default columns and removes the
  *_ambgood ones; --amb good puts the *_ambgood values under the default names. A model never sees both.

Examples:
    PROC_OUT=dev python -m src.models.gbt --tag dev                     # splits from src/config.py
    PROC_OUT=dev python -m src.models.gbt --tag dev --graph 1 --graph-suffix _mature_l2_exclude \
        --name gbt_walletprop                                             # main model
    PROC_OUT=dev python -m src.models.gbt --tag dev --amb good           # -> gbt_baseline_ambgood_dev
    PROC_OUT=final python -m src.models.gbt --load gbt_baseline_dev --tag final --unlock-test
"""
import argparse
import itertools
import json
import re
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from src import preds
from src.config import CHECKPOINTS, EXPERIMENTS, FINAL, OUT, SPLITS
from src.data.hf_files import parse_day
from src.eval import DAY_S, best_threshold, report
from src.features.baseline_features import ID_COLS
from src.lock import require_unlock

# Extra feature files <name>_feats_<t>s.parquet (key mint) -> suffix of the result name.
EXTRA = {"content": "_content", "pagerank": "_pagerank", "hits": "_hits"}
GRID = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "l2_regularization": [0.0, 1.0]}
MAX_ITER, N_ITER_NO_CHANGE = 400, 30
MODELS_DIR = EXPERIMENTS / "models"
DROP_FEATURES = ["drained_now"]
# Treatment of ambiguous tokens in history columns: "drop" (default) or "good". Set by --amb; saved with the models.
AMB_MODES = ("drop", "good")
AMB = "drop"
AMB_SUFFIX = "_ambgood"


def amb_view(df: pd.DataFrame, amb: str) -> pd.DataFrame:
    """Keep one version of the history columns: the default ones (drop) or the *_ambgood ones renamed (good)."""
    if amb not in AMB_MODES:
        raise ValueError(f"amb must be one of {AMB_MODES}, not {amb!r}")
    alt = [c for c in df.columns if c.endswith(AMB_SUFFIX)]
    if amb == "drop":
        return df.drop(columns=alt)
    return df.assign(**{c.removesuffix(AMB_SUFFIX): df[c] for c in alt}).drop(columns=alt)


def day_range(rng: tuple[str, str]) -> tuple[float, float]:
    return parse_day(rng[0]).timestamp(), parse_day(rng[1]).timestamp()


def prepare(df: pd.DataFrame, amb: str | None = None) -> pd.DataFrame:
    """Keep non-excluded open tokens and apply the shared feature changes. Safe to call twice."""
    if "open_t" not in df:
        raise ValueError("features have no open_t column: rebuild them with src.features.baseline_features")
    df = df[~df.exclude.astype(bool) & (df.open_t == 1)].drop(columns=DROP_FEATURES, errors="ignore")
    df = amb_view(df, amb or AMB)
    if {"real_sol_now", "real_sol_max"} <= set(df.columns) and "real_sol_frac" not in df:
        df = df.assign(real_sol_frac=df.real_sol_now / df.real_sol_max.where(df.real_sol_max > 0))
    return df.reset_index(drop=True)


def load_table(t: int, graph_k: int | None = None, restrict_k: int | None = None, graph_suffix: str = "",
               extra=(), out=None) -> pd.DataFrame:
    out = out or OUT
    df = pd.read_parquet(out / f"features_{t}s.parquet")
    for e in extra:  # a token without a row in the extra file gets 0 for counts (NaN kept for rates)
        x = pd.read_parquet(out / f"{e}_feats_{t}s.parquet")
        df = df.merge(x, on="mint", how="left", indicator=True)
        cnt = [c for c in x.columns if c != "mint" and not c.endswith("rate2") and not c.endswith("_rate")]
        miss = df.pop("_merge") == "left_only"
        df.loc[miss, cnt] = 0
    df = prepare(df)
    # restrict_k: keep only tokens that have graph features, so the baseline and the graph model share a set
    k_rows = graph_k or restrict_k
    if k_rows:
        g = pd.read_parquet(out / f"graph_feats_{t}s_k{k_rows}{graph_suffix}.parquet")
        df = df.merge(g if graph_k else g[["mint"]], on="mint", how="inner")
    return df


def split(df: pd.DataFrame, splits: dict) -> dict:
    out = {}
    for name, rng in splits.items():
        lo, hi = day_range(rng)
        out[name] = df[(df.created_ts >= lo) & (df.created_ts < hi)].reset_index(drop=True)
    return out


def feature_cols(df: pd.DataFrame, extra_drop=()) -> list[str]:
    skip = set(ID_COLS) | set(extra_drop) | set(preds.BASE_COLS)
    return [c for c in df.columns if c not in skip and not c.startswith("score")]


def es_parts(train: pd.DataFrame, train_range: tuple[str, str], es: str):
    """(rows the trees are fitted on, rows for early stopping or None for a random 10%)."""
    if es == "random":
        return train, None
    lo = day_range(train_range)[1] - DAY_S
    fit, stop = train[train.created_ts < lo], train[train.created_ts >= lo]
    if fit.empty or stop.empty or stop.label.nunique() < 2:
        raise ValueError(f"cannot early-stop on the last train day: {len(fit)} fit rows, {len(stop)} stop rows")
    return fit, stop


def _fit(fit, stop, cols, params, seed):
    m = HistGradientBoostingClassifier(max_iter=MAX_ITER, early_stopping=True, n_iter_no_change=N_ITER_NO_CHANGE,
                                       random_state=seed, **params)
    if stop is None:
        return m.set_params(validation_fraction=0.1).fit(fit[cols], fit.label)
    return m.fit(fit[cols], fit.label, X_val=stop[cols], y_val=stop.label)


def _refit(m, fit, stop, cols, seed):
    """Same parameters and number of iterations as the early-stopped model m, fitted on fit + stop."""
    full = pd.concat([fit, stop], ignore_index=True)
    params = {k: m.get_params()[k] for k in GRID}
    r = HistGradientBoostingClassifier(max_iter=m.n_iter_, early_stopping=False, random_state=seed, **params)
    return r.fit(full[cols], full.label)


def fit_select(fit, stop, va, cols, seed=0, params=None):
    """Choose parameters on validation (once, with the first seed); later seeds reuse them."""
    grid = [params] if params else [dict(zip(GRID.keys(), v)) for v in itertools.product(*GRID.values())]
    best = None
    for pr in grid:
        m = _fit(fit, stop, cols, pr, seed)
        ap = average_precision_score(va.label, m.predict_proba(va[cols])[:, 1])
        if best is None or ap > best[0]:
            best = (ap, pr, m)
    return best


def fit_report(df: pd.DataFrame, t: int, splits: dict, seeds=(0, 1, 2), preds_name: str | None = None,
               drop_cols=(), es: str = "last_day_refit", unlock: bool = False, save: bool = True) -> dict:
    """Choose parameters on val, run the seeds, report val and test; shared by GBT and graph models."""
    for k, rng in splits.items():
        require_unlock(*day_range(rng), unlock, f"the {k} split")
    df = prepare(df)
    parts = split(df, splits)
    parts.setdefault("test", parts["val"].iloc[0:0])
    cols = feature_cols(df, drop_cols)
    fit, stop = es_parts(parts["train"], splits["train"], es)
    mdir = MODELS_DIR / preds_name if preds_name and save else None
    if mdir:
        mdir.mkdir(parents=True, exist_ok=True)
    runs, params = [], None
    for seed in seeds:
        _, params, m = fit_select(fit, stop, parts["val"], cols, seed, params)
        if es == "last_day_refit":
            m = _refit(m, fit, stop, cols, seed)
        sc = f"score_s{seed}"
        for k in ("val", "test"):
            parts[k][sc] = m.predict_proba(parts[k][cols])[:, 1] if len(parts[k]) else np.array([])
        thr = best_threshold(parts["val"].label.to_numpy(), parts["val"][sc].to_numpy())
        runs.append({"seed": seed, "params": params, "thr": thr, "n_iter": int(m.n_iter_),
                     "val": report(parts["val"], sc, thr), "test": report(parts["test"], sc, thr)})
        if mdir:
            joblib.dump({"model": m, "cols": cols, "params": params, "thr": thr, "seed": seed, "t": t, "es": es,
                         "splits": splits, "amb": AMB}, mdir / f"{t}s_s{seed}.joblib")

    def agg(split_name, grp, key):
        v = [r[split_name][grp][key] for r in runs]
        return float(np.mean(v)), float(np.std(v))
    summary = {s: {g: {k: agg(s, g, k) for k in ("pr_auc", "roc_auc", "mcc")} for g in ("all", "new_creator")}
               for s in ("val", "test")}
    sizes = {k: {"n": len(v), "pos_rate": float(v.label.mean()) if len(v) else None,
                 "new_creator_share": float(v.is_new_creator.mean()) if len(v) else None}
             for k, v in {**parts, "train_fit": fit, "train_stop": stop if stop is not None else fit.iloc[0:0]}.items()}
    if preds_name:
        preds.write(pd.concat([parts[k].assign(split=k) for k in ("val", "test")], ignore_index=True), preds_name, t)
    return {"checkpoint_s": t, "features": cols, "es": es, "amb": AMB, "sizes": sizes, "summary": summary, "runs": runs}


def score_saved(t: int, load_name: str, out_name: str, score_range: tuple[str, str], unlock: bool,
                split_name: str = "final", **table_kw) -> int:
    """Score the tokens created in score_range with the models saved under load_name; no retraining."""
    lo, hi = day_range(score_range)
    require_unlock(lo, hi, unlock, f"scoring {score_range[0]} - {score_range[1]}")
    files = sorted((MODELS_DIR / load_name).glob(f"{t}s_s*.joblib"))
    val = preds.read(load_name, t)
    if not files or val is None:
        sys.exit(f"no saved models or preds for {load_name} at {t}s: train it first")
    global AMB
    AMB = joblib.load(files[0]).get("amb", "drop")   # score with the same history columns as in training
    df = load_table(t, **table_kw)
    df = df[(df.created_ts >= lo) & (df.created_ts < hi)].reset_index(drop=True)
    for f in files:
        saved = joblib.load(f)
        missing = set(saved["cols"]) - set(df.columns)
        if missing:
            sys.exit(f"{f.name}: columns missing from the table to score: {sorted(missing)}")
        df[f"score_s{saved['seed']}"] = saved["model"].predict_proba(df[saved["cols"]])[:, 1] if len(df) else []
    out = pd.concat([val[val.split == "val"], df.assign(split=split_name)], ignore_index=True)
    preds.write(out, out_name, t)
    return len(df)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    for k in ("train", "val", "test"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("START", "END"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--graph", type=int, metavar="K", help="add the k-step propagation features")
    ap.add_argument("--restrict", type=int, metavar="K",
                    help="no graph features, but only the tokens that have graph_feats_k{K}")
    ap.add_argument("--graph-suffix", default="", help="graph feature file suffix, e.g. _mature_l2_exclude")
    ap.add_argument("--drop", help="ablation: drop the columns matching this regular expression")
    ap.add_argument("--name", help="result name (default from --graph/--extra)")
    ap.add_argument("--extra", nargs="+", default=[], choices=list(EXTRA), help="extra feature files")
    ap.add_argument("--es", choices=["last_day", "last_day_refit", "random"], default="last_day_refit",
                    help="early-stopping rows (see the module docstring)")
    ap.add_argument("--load", metavar="MODEL_TAG", help="score mode: use the models saved as MODEL_TAG")
    ap.add_argument("--score", nargs=2, metavar=("START", "END"), default=list(FINAL["test"]),
                    help="score mode: creation range to score (default: final test set)")
    ap.add_argument("--split-name", default="final", help="score mode: value of the split column")
    ap.add_argument("--unlock-test", action="store_true", help="allow the final test set (from 22 Dec only)")
    ap.add_argument("--amb", choices=AMB_MODES, default="drop",
                    help="ambiguous tokens in history columns: drop (default) or count as good (train mode)")
    a = ap.parse_args()
    global AMB
    AMB = a.amb
    name = a.name or ((f"gbt_graph_k{a.graph}{a.graph_suffix}" if a.graph else "gbt_baseline")
                      + "".join(EXTRA[e] for e in a.extra) + (AMB_SUFFIX if a.amb == "good" else ""))
    table_kw = {"graph_k": a.graph, "restrict_k": a.restrict, "graph_suffix": a.graph_suffix, "extra": a.extra}

    if a.load:
        for t in a.checkpoints:
            n = score_saved(t, a.load, f"{name}_{a.tag}", tuple(a.score), a.unlock_test, a.split_name, **table_kw)
            print(f"[{t}s] scored {n:,} tokens with {a.load} -> {preds.path(f'{name}_{a.tag}', t)}", flush=True)
        return

    splits = {k: tuple(getattr(a, k)) if getattr(a, k) else SPLITS[k] for k in ("train", "val", "test")}
    EXPERIMENTS.mkdir(exist_ok=True)
    results = []
    for t in a.checkpoints:
        df = load_table(t, **table_kw)
        drop_cols = [c for c in df.columns if a.drop and re.search(a.drop, c)]
        if a.drop:
            print(f"[{t}s] dropping {len(drop_cols)} columns: {drop_cols}", flush=True)
        results.append(fit_report(df, t, splits, a.seeds, f"{name}_{a.tag}", drop_cols, a.es, a.unlock_test))
    out = EXPERIMENTS / f"{name}_{a.tag}.json"
    out.write_text(json.dumps({"splits": splits, "results": results}, indent=2, ensure_ascii=False))
    f = lambda x: f"{x[0]:.3f} ± {x[1]:.3f}"
    print(f"\n{name} ({a.tag}), mean ± sd over {len(a.seeds)} seeds (a check, not an uncertainty: see "
          f"docs/EVALUATION.md), early stopping: {a.es}")
    print(f"{'t':>5} | {'val PR-AUC':>13} | {'test PR-AUC':>13} | {'test MCC':>13} | {'new cr. PR-AUC':>14} | base")
    for r in results:
        s = r["summary"]
        print(f"{r['checkpoint_s']:>4}s | {f(s['val']['all']['pr_auc']):>13} | {f(s['test']['all']['pr_auc']):>13} | "
              f"{f(s['test']['all']['mcc']):>13} | {f(s['test']['new_creator']['pr_auc']):>14} | "
              f"{r['sizes']['test']['pos_rate'] or float('nan'):.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
