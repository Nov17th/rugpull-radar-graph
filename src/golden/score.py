"""Score the golden set: label fidelity against the chain, reviewer agreement, label error, and models on it.

Inputs in data/golden/<name>/: key.csv (sample.py), chain.csv (evidence.py), and once reviewers are done
reviewer_1.csv, reviewer_2.csv, adjudication.csv (columns gid, verdict; verdict in survived / dead / unclear).
adjudication.csv also shows both reviewers' verdicts, confidences and reasons (verdict_1, reason_1, ...).

Every rate is a weighted estimate over the frame (weight N_h / n_h per stratum). Upper bounds are conservative:
Clopper-Pearson upper bound per stratum at alpha / (number of strata) (Bonferroni), counting unclear and partial
cases as errors, then weighted by N_h / N. With 0 errors in 70 draws the per-stratum bound is about 6.1%.

Steps (each runs when its inputs exist):
  python -m src.golden.score --name dev                  # fidelity (+ reviewers, + models when given)
  python -m src.golden.score --name dev --adjudication   # write adjudication.csv with the disagreements
  python -m src.golden.score --name dev --preds gbt_baseline_dev rule_floor_dev
Writes experiments/golden_<name>.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from src.config import CHECKPOINTS, EXPERIMENTS
from src.golden.sample import GOLDEN

VERDICT = {"survived": 1, "dead": 0, "unclear": None}
FIELDS = ["grad_24h", "drained_1h", "last_1h", "n_trades_1h", "n_late_trades", "n_late_wallets"]


def cp_upper(k: int, n: int, alpha: float) -> float:
    """One-sided Clopper-Pearson upper bound for k events in n draws."""
    return 1.0 if k >= n else float(beta.ppf(1 - alpha, k + 1, n - k))


def weighted_rate(df: pd.DataFrame, bad: pd.Series, unsure: pd.Series | None = None, alpha: float = 0.05) -> dict:
    """Weighted point estimate (unsure cases left out) and conservative upper bound (unsure counted as errors)."""
    unsure = pd.Series(False, index=df.index) if unsure is None else unsure.fillna(False)
    strata = df.groupby("stratum").agg(N=("N_h", "first"), n=("gid", "size"))
    N = strata.N.sum()
    point, upper, parts = 0.0, 0.0, {}
    for s, row in strata.iterrows():
        m = df.stratum == s
        e, u = int((bad & m & ~unsure).sum()), int((unsure & m).sum())
        known = row.n - u
        p = e / known if known else np.nan
        ub = cp_upper(e + u, row.n, alpha / len(strata))
        point += row.N / N * (0 if np.isnan(p) else p)
        upper += row.N / N * ub
        parts[s] = {"N_h": int(row.N), "n_h": int(row.n), "errors": e, "unclear": u, "rate": p, "upper": ub}
    return {"rate": point, "upper": upper, "strata": parts}


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    cats = sorted(set(a) | set(b))
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def by_class(df: pd.DataFrame, bad: pd.Series, unsure: pd.Series | None = None) -> list[str]:
    out = []
    for label, part in (("all", df), ("label 0", df[df.label == 0]), ("label 1", df[df.label == 1])):
        r = weighted_rate(part, bad[part.index], None if unsure is None else unsure[part.index])
        out.append(f"| {label} | {len(part)} | {int(bad[part.index].sum())} | "
                   f"{0 if unsure is None else int(unsure[part.index].fillna(False).sum())} | "
                   f"{r['rate']:.2%} | {r['upper']:.2%} |")
    return out


def strata_table(r: dict) -> list[str]:
    L = ["| Stratum | N_h | n_h | Disagree | Unclear / partial | Rate | Upper 95% (Bonferroni) |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for s, p in r["strata"].items():
        L.append(f"| {s} | {p['N_h']:,} | {p['n_h']} | {p['errors']} | {p['unclear']} | {p['rate']:.2%} | "
                 f"{p['upper']:.2%} |")
    return L


def fidelity(key: pd.DataFrame, chain: pd.DataFrame) -> list[str]:
    df = key.merge(chain, on="gid", suffixes=("", "_chain"))
    partial = df.status == "partial"
    bad = df.label != df.label_chain
    r = weighted_rate(df, bad, partial)
    L = ["## 1. Fidelity: dataset label vs label re-derived from the chain", "",
         f"{len(df)} tokens; chain scan exact {int((df.status == 'exact').sum())}, partial {int(partial.sum())} "
         "(counted as unclear).", "",
         f"Weighted disagreement: **{r['rate']:.2%}**, conservative upper bound **{r['upper']:.2%}**.", ""]
    L += strata_table(r) + [""]
    # Each field is compared only where the chain scan measured it exactly (evidence.py decodes lazily)
    # (evidence.measured blanks the rest)
    known = {f: df[f + "_chain"].notna() for f in FIELDS} | {"grad_24h": df.status != "partial"}
    L += ["| Field | Tokens measured on chain | Differ |", "|---|---:|---:|"]
    for f, m in known.items():
        a, b = df.loc[m, f], df.loc[m, f + "_chain"]
        if f == "last_1h":
            differ = int(((a.fillna(0) - b).abs() > 1e-6).sum())
        else:
            differ = int((a.astype(float) != b.astype(float)).sum())
        L.append(f"| {f} | {int(m.sum())} | {differ} |")
    if "vsol0" in df:
        L.append(f"| SOL quote (virtual reserve 30 SOL at creation) | {int(df.vsol0.notna().sum())} | "
                 f"{int((df.vsol0.notna() & ((df.vsol0 - 30).abs() > 1e-6)).sum())} |")
    diff = df[bad & ~partial]
    if len(diff):
        L += ["", "Disagreements (fix the pipeline or explain each):", "",
              "| gid | Stratum | Dataset label | Chain label | Dataset (1h trades, drained, grad, late trades/wallets) "
              "| Chain |", "|---|---|---:|---:|---|---|"]
        for r_ in diff.itertuples():
            ds = ", ".join(str(getattr(r_, f)) for f in FIELDS)
            ch = ", ".join(str(getattr(r_, f + "_chain")) for f in FIELDS)
            L.append(f"| {r_.gid} | {r_.stratum} | {r_.label} | {r_.label_chain} | {ds} | {ch} |")
    return L + [""]


def read_sheet(path: Path) -> pd.Series:
    s = pd.read_csv(path, dtype=str).set_index("gid")["verdict"].str.strip().str.lower()
    bad = set(s.dropna()) - set(VERDICT)
    if bad:
        raise ValueError(f"{path.name}: unknown verdicts {sorted(bad)}")
    return s


def sheet_notes(path: Path, k: int) -> pd.DataFrame:
    """Verdict, confidence and reason of one reviewer, for the adjudicator."""
    df = pd.read_csv(path, dtype=str).set_index("gid")
    cols = [c for c in ("verdict", "confidence", "reason") if c in df]
    return df[cols].rename(columns=lambda c: f"{c}_{k}")


def reviewers(out: Path, key: pd.DataFrame, write_adjudication: bool) -> tuple[list[str], pd.Series | None]:
    f1, f2 = out / "reviewer_1.csv", out / "reviewer_2.csv"
    if not (f1.exists() and f2.exists()):
        return ["## 2. Reviewers", "", "No reviewer sheets yet.", ""], None
    r1, r2 = read_sheet(f1), read_sheet(f2)
    if r1.notna().sum() == 0 and r2.notna().sum() == 0:
        return ["## 2. Reviewers", "", "Sheets not filled yet.", ""], None
    both = r1.notna() & r2.notna()
    both = both[both].index
    agree = r1[both] == r2[both]
    L = ["## 2. Reviewers", "",
         f"Both filled: {len(both)} of {len(key)}. Raw agreement {agree.mean():.1%}, Cohen's kappa "
         f"{cohen_kappa(r1[both], r2[both]):.3f}.", ""]
    ref = r1.where(r1 == r2)  # agreed verdicts
    fa = out / "adjudication.csv"
    if write_adjudication:
        todo = pd.concat([sheet_notes(f1, 1), sheet_notes(f2, 2)], axis=1).loc[agree[~agree].index]
        todo = todo.reset_index().assign(verdict="", reason="")
        if fa.exists():
            print(f"{fa} exists: not overwritten")
        else:
            todo.to_csv(fa, index=False)
            print(f"{len(todo)} disagreements -> {fa}")
    if fa.exists():
        adj = read_sheet(fa)
        ref = ref.fillna(adj.reindex(ref.index))
    ref = ref.reindex(key.gid)
    missing = int(ref.isna().sum())
    L.append(f"Reference verdict available for {len(key) - missing} tokens; {missing} unclear or not adjudicated "
             "(counted as unclear).")
    return L + [""], ref


def label_error(key: pd.DataFrame, ref: pd.Series) -> list[str]:
    df = key.set_index("gid", drop=False)
    y = ref.map(lambda v: VERDICT.get(v) if isinstance(v, str) else None)
    unsure = y.isna()
    bad = (~unsure) & (y != df.label)
    r = weighted_rate(df, bad.astype(bool), unsure)
    L = ["## 3. Label error against the reviewers' reference", "",
         f"Weighted error: **{r['rate']:.2%}** (unclear left out); conservative upper bound **{r['upper']:.2%}** "
         "(unclear counted as errors).", ""]
    L += strata_table(r) + ["", "| Class | n | Errors | Unclear | Weighted rate | Upper |",
                            "|---|---:|---:|---:|---:|---:|"]
    L += by_class(df, bad.astype(bool), unsure)
    return L + [""]


def models(key: pd.DataFrame, ref: pd.Series | None, names: list[str]) -> list[str]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    from src import preds

    L = ["## 4. Models on the golden set", "",
         "Weighted by N_h / n_h. Indicative only: 200 tokens are too few to rank models whose PR-AUC differs by a "
         "few points; the main comparison stays the block bootstrap on the full test set.", "",
         "| Model | Checkpoint | Open tokens | ROC-AUC (dataset label) | PR-AUC (dataset label) "
         "| ROC-AUC (reference) | PR-AUC (reference) |", "|---|---:|---:|---:|---:|---:|---:|"]
    y_ref = None if ref is None else ref.map(lambda v: VERDICT.get(v) if isinstance(v, str) else None)
    for name in names:
        for t in CHECKPOINTS:
            p = preds.read(name, t)
            if p is None:
                continue
            d = key.merge(p[["mint", "open_t"] + preds.score_cols(p)], on="mint")
            d = d[d.open_t == 1]
            if d.label.nunique() < 2:
                continue
            s = d[preds.score_cols(p)].mean(axis=1)
            row = [roc_auc_score(d.label, s, sample_weight=d.weight),
                   average_precision_score(d.label, s, sample_weight=d.weight)]
            if y_ref is not None:
                yr = d.gid.map(y_ref)
                k = yr.notna()
                row += ([roc_auc_score(yr[k].astype(int), s[k], sample_weight=d.weight[k]),
                         average_precision_score(yr[k].astype(int), s[k], sample_weight=d.weight[k])]
                        if yr[k].nunique() == 2 else [np.nan, np.nan])
            else:
                row += [np.nan, np.nan]
            L.append(f"| {name} | {t} | {len(d)} | " + " | ".join("-" if np.isnan(v) else f"{v:.3f}" for v in row)
                     + " |")
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--adjudication", action="store_true", help="write adjudication.csv with the disagreements")
    ap.add_argument("--preds", nargs="*", default=[], help="prediction file names, e.g. gbt_baseline_dev")
    a = ap.parse_args()
    out = GOLDEN / a.name
    key = pd.read_csv(out / "key.csv")
    L = [f"# Golden set `{a.name}`", "",
         f"{len(key)} tokens in {key.stratum.nunique()} strata, frame {key.groupby('stratum').N_h.first().sum():,} "
         "tokens. See docs/GOLDEN_SET.md.", ""]
    if (out / "chain.csv").exists():
        L += fidelity(key, pd.read_csv(out / "chain.csv"))
    rv, ref = reviewers(out, key, a.adjudication)
    L += rv
    if ref is not None:
        L += label_error(key, ref)
    if a.preds:
        L += models(key, ref, a.preds)
    EXPERIMENTS.mkdir(exist_ok=True)
    f = EXPERIMENTS / f"golden_{a.name}.md"
    f.write_text("\n".join(L))
    print("\n".join(L))
    print(f"-> {f}")


if __name__ == "__main__":
    main()
