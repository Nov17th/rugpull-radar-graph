"""Validation-only graph comparisons using the shared GBT, never a second learner.

The three activity-vs-outcome controls are activity/trust/both. Seed support and
recent drains are additional outcome-derived features, included only in all.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
import sklearn

from src import preds
from src.config import CHECKPOINTS, SPLITS
from src.graph.propagate import feature_groups, file_sha256
from src.models import gbt

GROUPS = {"baseline": (), "activity": ("activity",), "trust": ("trust",),
          "both": ("activity", "trust"),
          "good": ("activity", "trust", "seed_support"),
          "bad": ("activity", "trust", "seed_support"),
          "all": ("activity", "trust", "seed_support", "recent_drain")}


def join_graph(base: pd.DataFrame, graph: pd.DataFrame) -> pd.DataFrame:
    """Require full one-to-one coverage; an inner join could change the evaluation set."""
    if graph.mint.isna().any() or graph.mint.duplicated().any():
        raise ValueError("Graph features must have one non-null row per mint.")
    if set(base.columns) & (set(graph.columns) - {"mint"}):
        raise ValueError("Baseline and graph feature names overlap.")
    result = base.merge(graph, on="mint", how="left", validate="one_to_one", indicator=True)
    missing = result["_merge"] != "both"
    if missing.any():
        raise ValueError(f"{int(missing.sum())} open train/validation tokens have no graph features.")
    return result.drop(columns="_merge")


def group_drop(columns, group: str) -> list[str]:
    families = feature_groups(c for c in columns if c.startswith("g_"))
    keep = {c for family in GROUPS[group] for c in families[family]}
    if group in ("good", "bad"):
        channel, opposite = f"_{group}", "_bad" if group == "good" else "_good"
        keep -= {c for c in families["trust"]
                 if channel not in c or c.replace(channel, opposite) not in families["trust"]}
    return [c for c in columns if c.startswith("g_") and c not in keep]


def run(features_dir: Path, reports: list[Path], out_dir: Path, tag: str, data_tag: str,
        checkpoints=CHECKPOINTS, seeds=(0, 1, 2), groups=("baseline", "all"),
        confirmed: bool = False, baseline_drop: str | None = None, ks=None,
        save_models: bool = True) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", tag):
        raise ValueError("Use a filename-safe experiment tag.")
    if not seeds or not set(groups) <= set(GROUPS):
        raise ValueError("Provide seeds and supported feature groups.")
    output = out_dir / "tuning.json"
    if output.exists():
        raise FileExistsError(f"Preserving existing report: {output}")
    splits = {k: SPLITS[k] for k in ("train", "val")}
    specs = [(p, json.loads(p.read_text())) for p in reports]
    for path, spec in specs:
        if spec.get("schema_version") != "tv4_mature_v1" or spec.get("data_tag") != data_tag:
            raise ValueError(f"{path}: incompatible schema/data tag.")
    baseline_tokens = features_dir / "tokens.parquet"
    tokens_hash = file_sha256(baseline_tokens)
    if any(spec["tokens_sha256"] != tokens_hash for _, spec in specs):
        raise ValueError("Graph seed tokens differ from the baseline token release.")
    result = {"data_tag": data_tag, "provisional": not confirmed, "tag": tag,
              "created_at": datetime.now(timezone.utc).isoformat(), "splits": splits,
              "sklearn_version": sklearn.__version__, "tokens_sha256": tokens_hash,
              "baseline_drop": baseline_drop, "depths_requested": ks, "models_saved": save_models,
              "feature_controls": GROUPS, "amb": gbt.AMB,
              "selection_status": "validation_candidate_not_frozen", "results": []}
    seen_names = set()
    for t in sorted(set(checkpoints)):
        base = gbt.load_table(t, out=features_dir)
        if confirmed and "cr_prev_resolved" not in base:
            raise ValueError("Confirmed standard inputs must include the updated cr_prev_resolved baseline.")
        base = pd.concat(gbt.split(base, splits).values(), ignore_index=True)
        if baseline_drop:
            base = base.drop(columns=[c for c in gbt.feature_cols(base) if re.search(baseline_drop, c)])
        for name, part in gbt.split(base, splits).items():
            if part.empty or part.label.nunique() != 2:
                raise ValueError(f"The {name} split needs both classes for validation comparison.")
        candidates = []
        if "baseline" in groups:
            candidates.append(("gbt_baseline", "baseline", base, None))
        for path, spec in specs:
            identity = {k: spec[k] for k in ("alpha", "window_days", "step_hours", "hub_max",
                                           "smoothing", "overlap_policy", "shuffle_seed")}
            identity["no_creator"] = spec.get("no_creator", False)
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:10]
            for item in spec["outputs"]:
                if item["checkpoint_s"] != t or (ks is not None and item["k"] not in ks):
                    continue
                filename = item["file"]
                if Path(filename).name != filename:
                    raise ValueError("Graph reports must refer to local output basenames.")
                graph = pd.read_parquet(path.parent / filename)
                joined = join_graph(base, graph)
                candidate = {**identity, "k": item["k"], "report": str(path.resolve())}
                for group in groups:
                    if group != "baseline":
                        name = f"gbt_graph_{group}_k{item['k']}_{digest}"
                        candidates.append((name, group, joined, candidate))
        if not candidates or (any(g != "baseline" for g in groups)
                              and not any(c[1] != "baseline" for c in candidates)):
            raise ValueError(f"No graph candidate for checkpoint {t}.")
        for name, group, table, candidate in candidates:
            if gbt.AMB == "good":
                name += gbt.AMB_SUFFIX
            pred_name = f"{name}_{tag}"
            key = (pred_name, t)
            if key in seen_names:
                raise ValueError("Repeated graph configuration; compare each candidate once.")
            seen_names.add(key)
            if (preds.path(pred_name, t).exists()
                    or any((gbt.MODELS_DIR / pred_name).glob(f"{t}s_s*.joblib"))):
                raise FileExistsError(f"Preserving existing predictions/models for {pred_name}.")
            dropped = group_drop(table.columns, group)
            print(f"[{t}s] {name}: {len(table):,} train/val rows", flush=True)
            fitted = gbt.fit_report(table, t, splits, seeds, pred_name, dropped,
                                    es="last_day_refit", save=save_models)
            assert fitted["sizes"]["test"]["n"] == 0
            result["results"].append({"model": name, "group": group, "candidate": candidate,
                                      "prediction_file": str(preds.path(pred_name, t).resolve()), **fitted})
        # Save completed checkpoints so a later failure does not erase successful comparisons.
        out_dir.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    rankings = {}
    for t in sorted(set(checkpoints)):
        rows = [r for r in result["results"] if r["checkpoint_s"] == t and r["group"] == "all"]
        rankings[str(t)] = [{"model": r["model"], "candidate": r["candidate"],
                             "val_pr_auc": r["summary"]["val"]["all"]["pr_auc"][0]}
                            for r in sorted(rows, key=lambda r: -r["summary"]["val"]["all"]["pr_auc"][0])]
    result["rankings_all_features"] = rankings
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--reports", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data-tag", required=True)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--k", type=int, nargs="+", help="Restrict depths; default is every depth in the reports")
    ap.add_argument("--groups", nargs="+", choices=list(GROUPS), default=["baseline", "all"])
    ap.add_argument("--confirmed-inputs", action="store_true",
                    help="Mark standardized inputs as confirmed and check the baseline contract")
    ap.add_argument("--amb", choices=gbt.AMB_MODES, default="drop",
                    help="Select default or good-only creator history, as in the shared GBT")
    ap.add_argument("--no-save-models", action="store_true", help="Keep predictions/reports only for a probe")
    ap.add_argument("--baseline-drop", help="Drop unselected creator-policy columns by regex")
    a = ap.parse_args()
    gbt.AMB = a.amb
    try:
        run(a.features_dir, a.reports, a.out_dir, a.tag, a.data_tag, a.checkpoints,
            a.seeds, a.groups, a.confirmed_inputs, a.baseline_drop, a.k, not a.no_save_models)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        ap.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
