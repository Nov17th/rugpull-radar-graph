"""Evaluation of prediction files (experiments/preds/), the single evaluation used by every model.

For each checkpoint it writes experiments/eval_<tag><suffix>.md and .json with:
1. Main table per model: PR-AUC (primary), ROC-AUC, MCC at the threshold chosen on validation, precision among
   the 100 highest scores per day, precision in the top 1% / 5%, recall at precision 0.5. For all tokens, new
   creators, non-mayhem and mayhem tokens.
2. The same per week of the evaluated range.
3. Pairs model:reference: paired bootstrap over 1-hour blocks (tokens created in the same hour are not
   independent, so whole hours are resampled) of the PR-AUC and ROC-AUC differences, 95% intervals, two-sided
   p = min(1, 2 min(#{delta <= 0} + 1, #{delta >= 0} + 1) / (B + 1)) with Holm correction over the checkpoints
   (p < 0.05 matches a 95% interval that excludes 0), the same for new and old creators, non-mayhem and
   mayhem tokens, robustness subsets, and the difference per day and per week.

Every model is evaluated on the same tokens: non-excluded and open at t (open_t from features_<t>s.parquet,
whatever the prediction file contains). Scores are averaged over the seeds (score_s* columns).

--split final evaluates the final test set: prediction files have no label there, it is joined from
labels_final.parquet (--labels), and --unlock-test is needed (src/lock.py).

Examples:
    PROC_OUT=dev python -m src.evaluate --tag dev --models rule_floor gbt_baseline
    PROC_OUT=dev python -m src.evaluate --tag dev --pairs gbt_graph_k1_v3:gbt_baseline --suffix _graph
    PROC_OUT=final python -m src.evaluate --tag final --split final --pairs gbt_graph_k1_v3:gbt_baseline \
        --unlock-test
    python -m src.evaluate --tag final --split final --pairs gbt_graph_k1_v3:gbt_baseline --check
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src import preds
from src.config import CHECKPOINTS, EXPERIMENTS, OUT
from src.data.hf_files import parse_day
from src.eval import DAY_S, SUBSETS, best_threshold, metrics
from src.lock import require_unlock

SELF_GRAD_SHARE = 0.5
INFO_COLS = ["n_trades_24h", "grad_24h", "creator_buy_share_pre_grad"]
B_DEFAULT = 1000
NAN = float("nan")


class Ranked:
    """Scores sorted once, so AP and ROC-AUC of any weighting of the rows take O(n), without sorting again.

    A block bootstrap sample is a weighting: each row weighs the number of times its hour was drawn. Tied
    scores form one threshold, as in sklearn."""

    def __init__(self, y: np.ndarray, s: np.ndarray):
        self.order = np.argsort(-np.asarray(s, dtype=float), kind="mergesort")
        self.y = np.asarray(y, dtype=float)[self.order]
        ss = np.asarray(s, dtype=float)[self.order]
        self.last = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1] if len(ss) else np.array([], dtype=int)

    def _counts(self, w):
        w = np.ones(len(self.y)) if w is None else np.asarray(w, dtype=float)[self.order]
        tp = np.cumsum(w * self.y)[self.last]
        fp = np.cumsum(w * (1 - self.y))[self.last]
        return tp, fp

    def ap(self, w=None) -> float:
        if not len(self.y):
            return NAN
        tp, fp = self._counts(w)
        if tp[-1] == 0 or fp[-1] == 0:
            return NAN
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        return float((np.diff(np.r_[0.0, tp]) / tp[-1] * prec).sum())

    def roc(self, w=None) -> float:
        if not len(self.y):
            return NAN
        tp, fp = self._counts(w)
        if tp[-1] == 0 or fp[-1] == 0:
            return NAN
        dtp, dfp = np.diff(np.r_[0.0, tp]), np.diff(np.r_[0.0, fp])
        return float((dfp * (np.r_[0.0, tp[:-1]] + dtp / 2)).sum() / (tp[-1] * fp[-1]))


def paired_bootstrap(y, s_base, s_new, block, B: int, rng, with_roc: bool = False) -> dict:
    """Paired block bootstrap: draw hours with replacement, keep every token of a drawn hour, same draw for
    both models. Samples without a positive are skipped."""
    y = np.asarray(y)
    rb, rn = Ranked(y, s_base), Ranked(y, s_new)
    blocks, inv = np.unique(block, return_inverse=True)
    out = {"ap_base": rb.ap(), "ap_new": rn.ap(), "roc_base": rb.roc(), "roc_new": rn.roc()}
    out["delta"] = out["ap_new"] - out["ap_base"]
    out["roc_delta"] = out["roc_new"] - out["roc_base"]
    deltas, rdeltas = [], []
    for _ in range(B):
        pick = rng.choice(len(blocks), size=len(blocks), replace=True)
        w = np.bincount(pick, minlength=len(blocks))[inv]
        if (w * y).sum() == 0:
            continue
        deltas.append(rn.ap(w) - rb.ap(w))
        if with_roc:
            rdeltas.append(rn.roc(w) - rb.roc(w))
    d = np.array(deltas)
    if not len(d):
        return {**out, "ci_low": NAN, "ci_high": NAN, "share_le_0": NAN, "p_two": NAN, "B": 0}
    out.update(ci_low=float(np.nanpercentile(d, 2.5)), ci_high=float(np.nanpercentile(d, 97.5)),
               share_le_0=float((d <= 0).mean()), p_two=two_sided_p(d), B=int(len(d)))
    if with_roc:
        r = np.array(rdeltas)
        out.update(roc_ci_low=float(np.nanpercentile(r, 2.5)), roc_ci_high=float(np.nanpercentile(r, 97.5)))
    return out


def two_sided_p(d: np.ndarray) -> float:
    """Two-sided bootstrap p for "no difference": twice the smaller tail, +1 in each count (never 0).

    It agrees with the percentile 95% interval: p < 0.05 when fewer than 2.5% of the samples fall on one side
    of 0, which is when the interval excludes 0."""
    lo, hi = (d <= 0).sum() + 1, (d >= 0).sum() + 1
    return float(min(1.0, 2 * min(lo, hi) / (len(d) + 1)))


def holm(p: list[float]) -> list[float]:
    """Holm-Bonferroni adjustment for one family of comparisons."""
    m, order = len(p), np.argsort(p)
    adj, run = np.empty(m), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj.tolist()


class Context:
    """Labels, evaluation set and side information shared by every model at one checkpoint."""

    def __init__(self, split: str, labels: Path | None, unlock: bool, out: Path | None = None):
        self.split, self.unlock, self.out = split, unlock, out or OUT
        self.labels_path = labels or (self.out / "labels_final.parquet" if split == "final" else None)
        self._labels, self._info, self._feat = None, None, {}

    def labels(self) -> pd.DataFrame:
        if self._labels is None:
            if not self.labels_path or not Path(self.labels_path).exists():
                raise SystemExit(f"the {self.split} rows have no label and no labels file was found "
                                 f"({self.labels_path}); pass --labels")
            self._labels = pd.read_parquet(self.labels_path)
        return self._labels

    def info(self) -> pd.DataFrame:
        """Columns for the robustness subsets, from tokens.parquet or, for the final set, the labels file."""
        if self._info is None:
            tok = pd.read_parquet(self.out / "tokens.parquet")
            have = [c for c in INFO_COLS if c in tok]
            if len(have) < len(INFO_COLS) and self.labels_path and Path(self.labels_path).exists():
                lab = self.labels()
                tok = tok[["mint", *have]].merge(lab[["mint", *[c for c in INFO_COLS if c in lab and c not in have]]],
                                                 on="mint", how="left")
            info = tok[["mint", *[c for c in INFO_COLS if c in tok]]].copy()
            if {"grad_24h", "creator_buy_share_pre_grad"} <= set(info.columns):
                info["self_grad"] = info.grad_24h.fillna(False).astype(bool) & (
                    info.creator_buy_share_pre_grad.fillna(0) >= SELF_GRAD_SHARE)
            self._info = info
        return self._info

    def eval_set(self, t: int) -> pd.DataFrame:
        if t not in self._feat:
            f = pd.read_parquet(self.out / f"features_{t}s.parquet")
            cols = ["mint", "open_t", "exclude"] + (["mayhem"] if "mayhem" in f else [])
            f = f[cols]
            self._feat[t] = f[(f.open_t == 1) & ~f.exclude.astype(bool)].drop(columns=["open_t", "exclude"])
        return self._feat[t]

    def attach(self, rows: pd.DataFrame, t: int) -> pd.DataFrame:
        if rows.empty:
            return rows
        require_unlock(rows.created_ts.min(), rows.created_ts.max() + 1, self.unlock, f"evaluating {self.split}")
        if "label" not in rows or rows.label.isna().all():
            rows = rows.drop(columns=["label"], errors="ignore").merge(self.labels()[["mint", "label"]],
                                                                       on="mint", how="left")
            if rows.label.isna().any():
                raise SystemExit(f"{int(rows.label.isna().sum())} rows have no label in {self.labels_path}")
        rows = rows.drop(columns=["open_t", "mayhem"], errors="ignore").merge(self.eval_set(t), on="mint")
        rows = rows.merge(self.info(), on="mint", how="left")
        rows["label"] = rows.label.astype(int)
        return rows.reset_index(drop=True)


def load(name: str, tag: str, t: int, ctx: Context):
    """(evaluated rows with the mean score, MCC threshold chosen on validation) or None."""
    df = preds.read(f"{name}_{tag}", t)
    if df is None:
        return None
    df = df.assign(score=df[preds.score_cols(df)].mean(axis=1))
    val = df[df.split == "val"]
    thr = best_threshold(val.label.to_numpy().astype(int), val.score.to_numpy()) \
        if len(val) and val.label.nunique() == 2 else NAN
    return ctx.attach(df[df.split == ctx.split].copy(), t), thr


def week_of(created_ts: pd.Series) -> pd.Series:
    """Weeks of 7 days from the first evaluated day, labelled 'dd/mm-dd/mm'."""
    d0 = (created_ts.min() // DAY_S) * DAY_S
    k = (created_ts - d0) // (7 * DAY_S)
    lo = pd.to_datetime(d0 + k * 7 * DAY_S, unit="s")
    hi = lo + pd.Timedelta(days=6)
    return lo.dt.strftime("%d/%m") + "-" + hi.dt.strftime("%d/%m")


def fmt(x, nd=3) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def main_tables(models: list[str], tag: str, checkpoints: list[int], ctx: Context):
    res, main, weekly = {}, [], []
    for t in checkpoints:
        for name in models:
            got = load(name, tag, t, ctx)
            if got is None:
                print(f"[{t}s] no predictions for {name}_{tag}, skipped", flush=True)
                continue
            df, thr = got
            for sub, pick in SUBSETS.items():
                d = pick(df)
                m = metrics(d.label.to_numpy(), d.score.to_numpy(), thr, d.created_ts.to_numpy())
                res[f"{name}|{t}|{sub}"] = {**m, "thr": thr}
                main.append(f"| {t} s | {name} | {sub} | {m['n']:,} | {fmt(m['base_rate'])} | {fmt(m['pr_auc'])} | "
                            f"{fmt(m['roc_auc'])} | {fmt(m['mcc'])} | {fmt(m['p_top100_day'])} | "
                            f"{fmt(m['p_at_1pct'])} | {fmt(m['p_at_5pct'])} | {fmt(m['r_at_p50'])} |")
            for wk, d in df.assign(week=week_of(df.created_ts)).groupby("week", sort=False):
                m = metrics(d.label.to_numpy(), d.score.to_numpy(), thr, d.created_ts.to_numpy())
                res[f"{name}|{t}|week {wk}"] = {**m, "thr": thr}
                weekly.append(f"| {t} s | {name} | {wk} | {m['n']:,} | {fmt(m['base_rate'])} | {fmt(m['pr_auc'])} | "
                              f"{fmt(m['mcc'])} | {fmt(m['p_top100_day'])} |")
    lines = ["## Main results", "",
             "| t | model | subset | n | positive rate | PR-AUC | ROC-AUC | MCC | P@100/day | P@1% | P@5% | R@P50 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|", *main, "",
             "## By week", "", "| t | model | week | n | positive rate | PR-AUC | MCC | P@100/day |",
             "|---|---|---|---|---|---|---|---|", *weekly, ""]
    return res, lines


PAIR_SUBSETS = {
    "all": lambda d: d,
    "new_creator": lambda d: d[d.is_new_creator == 1],
    "old_creator": lambda d: d[d.is_new_creator == 0],
    "non_mayhem": lambda d: d[d.mayhem == 0] if "mayhem" in d else d.iloc[0:0],
    "mayhem": lambda d: d[d.mayhem == 1] if "mayhem" in d else d.iloc[0:0],
    "no 0-trade tokens": lambda d: d[d.n_trades_24h > 0] if "n_trades_24h" in d else d.iloc[0:0],
    "without 21-24 Sep": lambda d: d[d.created_ts >= parse_day("2026-09-25").timestamp()],
    "no suspected self-graduation": lambda d: d[~d.self_grad.fillna(False).astype(bool)] if "self_grad" in d
    else d.iloc[0:0],
}
CI_ROC = ("all", "new_creator")


def pair_tables(pairs: list[tuple[str, str]], tag: str, checkpoints: list[int], ctx: Context, B: int):
    rng = np.random.default_rng(0)
    res, lines = {}, []
    for new_name, base_name in pairs:
        k = f"{new_name}~{base_name}"
        lines += [f"## {new_name} vs {base_name}", "",
                  "| t | subset | n | positive rate | PR-AUC ref. | PR-AUC model | Δ | 95% CI | p (two-sided) "
                  "| ROC ref. | ROC model | Δ ROC | 95% CI ROC |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        per_day, per_week = [], []
        for t in checkpoints:
            base, new = load(base_name, tag, t, ctx), load(new_name, tag, t, ctx)
            if base is None or new is None:
                print(f"[{t}s] missing predictions for {k}, skipped", flush=True)
                continue
            df = base[0].merge(new[0][["mint", "score"]], on="mint", suffixes=("_base", "_new"))
            df["block"] = df.created_ts // 3600
            for name, pick in PAIR_SUBSETS.items():
                d = pick(df)
                if d.empty:
                    continue
                y = d.label.to_numpy()
                bs = paired_bootstrap(y, d.score_base.to_numpy(), d.score_new.to_numpy(), d.block.to_numpy(), B, rng,
                                      with_roc=name in CI_ROC)
                row = {"n": len(d), "pos_rate": float(y.mean()), **bs}
                res[f"{k}|{t}|{name}"] = row
                roc_ci = f"[{row['roc_ci_low']:+.4f}, {row['roc_ci_high']:+.4f}]" if "roc_ci_low" in row else "–"
                lines.append(f"| {t} s | {name} | {row['n']:,} | {row['pos_rate']:.3f} | {fmt(row['ap_base'])} | "
                             f"{fmt(row['ap_new'])} | {row['delta']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] "
                             f"| {fmt(row['p_two'], 4)} | {fmt(row['roc_base'], 4)} | {fmt(row['roc_new'], 4)} | "
                             f"{row['roc_delta']:+.4f} | {roc_ci} |")
            for unit, key, store in (("day", pd.to_datetime(df.created_ts, unit="s").dt.strftime("%d/%m"), per_day),
                                     ("week", week_of(df.created_ts), per_week)):
                for g, d in df.groupby(key, sort=False):
                    y = d.label.to_numpy()
                    a0, a1 = Ranked(y, d.score_base.to_numpy()).ap(), Ranked(y, d.score_new.to_numpy()).ap()
                    store.append((t, g, len(d), a0, a1))
                    res[f"{k}|{t}|{unit} {g}"] = {"n": len(d), "ap_base": a0, "ap_new": a1}
        lines += ["", f"Holm adjustment (two-sided p of Δ PR-AUC, over {len(checkpoints)} checkpoints):", "",
                  "| subset | t | p (two-sided) | Holm p |", "|---|---|---|---|"]
        for grp in CI_ROC:
            keys = [f"{k}|{t}|{grp}" for t in checkpoints if f"{k}|{t}|{grp}" in res]
            for key, padj in zip(keys, holm([res[x]["p_two"] for x in keys])):
                res[key]["p_holm"] = padj
                lines.append(f"| {grp} | {key.split('|')[1]} s | {res[key]['p_two']:.4f} | {padj:.4f} |")
        for unit, rows in (("week", per_week), ("day", per_day)):
            lines += ["", f"PR-AUC per {unit} ({new_name} vs {base_name}):", "",
                      f"| t | {unit} | n | reference | model | Δ |", "|---|---|---|---|---|---|"]
            lines += [f"| {t} s | {g} | {n:,} | {fmt(a0)} | {fmt(a1)} | {a1 - a0:+.4f} |" for t, g, n, a0, a1 in rows]
        lines.append("")
    return res, lines


def evaluate(tag: str, models: list[str], pairs: list[tuple[str, str]], B: int, checkpoints: list[int],
             split: str = "test", labels: Path | None = None, unlock: bool = False, suffix: str = "") -> dict:
    ctx = Context(split, labels, unlock)
    models = models or list(dict.fromkeys(m for p in pairs for m in p))
    head = [f"# Evaluation ({tag}, split {split})", "",
            "Open, non-excluded tokens at each checkpoint; score = mean over seeds; MCC threshold chosen on "
            "validation. P@100/day = precision among the 100 highest survival scores of each day (mean over days); "
            "R@P50 = recall at precision ≥ 0.5.",
            f"Pairs: paired bootstrap over 1-hour blocks, B = {B}. Δ = metric(model) − metric(reference). "
            "Two-sided p = min(1, 2·min(#{Δ ≤ 0} + 1, #{Δ ≥ 0} + 1)/(B + 1)), consistent with the 95% interval "
            "(p < 0.05 exactly when the interval excludes 0, up to the +1), Holm-adjusted over the checkpoints, "
            "separately for all tokens "
            "(main comparison) and new creators.", ""]
    res_m, lines_m = main_tables(models, tag, checkpoints, ctx)
    res_p, lines_p = pair_tables(pairs, tag, checkpoints, ctx, B)
    res = {"split": split, "B": B, "models": res_m, "pairs": res_p}
    EXPERIMENTS.mkdir(exist_ok=True)
    (EXPERIMENTS / f"eval_{tag}{suffix}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                                         encoding="utf-8")
    out = EXPERIMENTS / f"eval_{tag}{suffix}.md"
    out.write_text("\n".join(head + lines_m + lines_p) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    return res


def check_files(models: list[str], tag: str, checkpoints: list[int], split: str) -> bool:
    """Whether every prediction file is there, with validation rows, rows of the split and score columns."""
    ok, lines = True, ["| model | t | file | val rows | split rows | seeds |", "|---|---|---|---|---|---|"]
    for name in models:
        for t in checkpoints:
            f = preds.path(f"{name}_{tag}", t)
            if not f.exists():
                ok = False
                lines.append(f"| {name} | {t} s | missing | – | – | – |")
                continue
            df = pd.read_parquet(f)
            n_val, n_split, n_seed = int((df.split == "val").sum()), int((df.split == split).sum()), \
                len(preds.score_cols(df))
            ok &= n_val > 0 and n_split > 0 and n_seed > 0
            lines.append(f"| {name} | {t} s | {f.name} | {n_val:,} | {n_split:,} | {n_seed} |")
    print("\n".join(lines))
    print("all prediction files ready" if ok else "some prediction files are missing or incomplete")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--models", nargs="+", default=[], help="models for the main table (default: those in --pairs)")
    ap.add_argument("--pairs", nargs="+", default=[], help="model:reference pairs, names as in experiments/preds/")
    ap.add_argument("--split", default="test", help="rows to evaluate: test (development) or final")
    ap.add_argument("--labels", type=Path, help="labels file for rows without label (default <OUT>/labels_final)")
    ap.add_argument("--suffix", default="", help="suffix of the result file names, e.g. _graph")
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--unlock-test", action="store_true", help="allow the final test set (from 22 Dec only)")
    ap.add_argument("--check", action="store_true", help="only check that every prediction file is ready")
    a = ap.parse_args()
    if not a.models and not a.pairs:
        ap.error("give --models and/or --pairs")
    if a.check:
        names = list(dict.fromkeys([*a.models, *(m for p in a.pairs for m in p.split(":"))]))
        raise SystemExit(0 if check_files(names, a.tag, a.checkpoints, a.split) else 1)
    evaluate(a.tag, a.models, [tuple(p.split(":")) for p in a.pairs], a.B, a.checkpoints, a.split, a.labels,
             a.unlock_test, a.suffix)


if __name__ == "__main__":
    main()
