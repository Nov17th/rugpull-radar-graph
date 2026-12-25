"""Compare the two TV5 GBT variants on identical metadata-covered validation tokens.

The train split is shared and uses every open, non-excluded token with graph features.
Only metadata-covered validation rows are used. Missing content features in training
are missing values. The recovery indicator selects the cohort and is not a predictor.

    PROC_OUT=pilot_l2_s01/train_validation_metadata_tv5 python -m scripts.run_tv5_pilot_ablation
"""

import argparse
import json

import numpy as np
import pandas as pd

from src import preds
from src.config import CHECKPOINTS, EXPERIMENTS, OUT, SPLITS
from src.evaluate import B_DEFAULT, evaluate
from src.models.gbt import fit_report, load_table, split

BASE = "gbt_graph_k1_v3"
METADATA = "gbt_graph_k1_v3_content"
AVAILABILITY = "content_metadata_available"
DEVELOPMENT = {name: SPLITS[name] for name in ("train", "val")}


def load_comparison(checkpoint: int) -> tuple[pd.DataFrame, list[str], int]:
    table = load_table(checkpoint, graph_k=1, graph_suffix="_v3", extra=("content",))
    parts = split(table, DEVELOPMENT)
    train = parts["train"]
    validation = parts["val"].loc[parts["val"][AVAILABILITY].eq(1)]
    cohort = pd.concat([train, validation], ignore_index=True)
    if not cohort.mint.is_unique or any(rows.label.nunique() != 2 for rows in (train, validation)):
        raise ValueError(f"{checkpoint}s comparison requires unique mints and both labels in train and validation")
    content = [c for c in cohort if c.startswith("content_") and c != AVAILABILITY]
    if not content:
        raise ValueError(f"{checkpoint}s has no TV5 content features")
    covered = cohort[AVAILABILITY].eq(1)
    cohort[content] = cohort[content].astype(float).where(covered, np.nan, axis=0)
    return cohort.drop(columns=AVAILABILITY), content, int(train[AVAILABILITY].eq(1).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="tv5_b3_pilot")
    args = ap.parse_args()
    training = {}
    for checkpoint in CHECKPOINTS:
        cohort, content, covered_train = load_comparison(checkpoint)
        groups = split(cohort, DEVELOPMENT)
        expected = groups["val"]
        models = {}
        for model, drop in ((BASE, content), (METADATA, ())):
            print(f"[{checkpoint}s] fitting {model}: {len(groups['train']):,} train, "
                  f"{covered_train:,} with metadata, {len(expected):,} matched validation", flush=True)
            models[model] = fit_report(cohort, checkpoint, DEVELOPMENT, preds_name=f"{model}_{args.tag}",
                                       drop_cols=drop)
            prediction = preds.read(f"{model}_{args.tag}", checkpoint)
            if not prediction.split.eq("val").all() or not prediction.mint.is_unique:
                raise ValueError(f"{model} produced rows outside the matched validation split or duplicated mints")
            pd.testing.assert_frame_equal(prediction[["mint", "label", "created_ts"]],
                                          expected[["mint", "label", "created_ts"]], check_dtype=False)
        training[str(checkpoint)] = {"train_metadata_rows": covered_train, "models": models}

    pair = [(METADATA, BASE)]
    result = evaluate(args.tag, [BASE, METADATA], pair, B_DEFAULT, CHECKPOINTS, split="val")
    records = []
    for t in CHECKPOINTS:
        key = f"{METADATA}~{BASE}|{t}|all"
        row = result["pairs"][key]
        base = result["models"][f"{BASE}|{t}|all"]
        if row["n"] != training[str(t)]["models"][BASE]["sizes"]["val"]["n"]:
            raise ValueError(f"{t}s evaluator changed the matched cohort")
        records.append({
            "checkpoint_s": t, "val_tokens": row["n"], "val_positive": base["n_pos"],
            "gbt_graph_pr_auc": row["ap_base"], "gbt_graph_metadata_pr_auc": row["ap_new"],
            "difference": row["delta"], "ci_95_low": row["ci_low"], "ci_95_high": row["ci_high"],
        })
    summary = pd.DataFrame(records)
    summary.to_csv(EXPERIMENTS / f"{args.tag}_pr_auc.csv", index=False)
    (EXPERIMENTS / f"{args.tag}_training.json").write_text(
        json.dumps({"input": str(OUT), "splits": DEVELOPMENT, "checkpoints": training}, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
