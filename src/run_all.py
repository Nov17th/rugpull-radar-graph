"""Run the pipeline step by step and resume after an interruption.

Each step runs in its own process so memory is released when it ends. A finished step
writes a marker in data/run_state/; delete it (or use --from) to run the step again.
Add your own steps to steps() in the pull request that adds the module.

Presets (see docs/CONVENTIONS.md):
    dev    history 10-14 Aug, train 15-20 Aug, validation 22-23 Aug, development test 24-27 Aug
    final  history 14-20 Sep, final test 21 Sep - 6 Oct: tables only; scored once on 22 Dec
Outputs go to data/processed/<preset>/, or data/processed/$PROC_OUT/ when PROC_OUT is set.

Examples:
    python -m src.run_all                       # dev preset
    python -m src.run_all --preset final        # final test tables (no model, no metric)
    python -m src.run_all --only labels features
    python -m src.run_all --from features
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

from src.config import DATA, DATA_START, FINAL, ROOT, SPLITS

PRESETS = {
    "dev": {"data_start": DATA_START, "splits": SPLITS},
    "final": {"data_start": FINAL["data_start"], "splits": {"test": FINAL["test"]}},
}
STATE = DATA / "run_state"


def steps(preset: str, tag: str, seeds: list[str]) -> list[tuple[str, list[str]]]:
    cfg = PRESETS[preset]
    sp = cfg["splits"]
    data_start, data_end = cfg["data_start"], sp["test"][1]
    py = [sys.executable, "-u", "-m"]
    plan = [
        ("data", py + ["src.data.build_tables", "--start", data_start, "--end", data_end]),
        # Gaps over every trade file built so far -> data/processed/data_gaps.csv (read by labels)
        ("gaps", [sys.executable, "-u", "scripts/check_data_gaps.py"]),
        ("labels", py + ["src.data.labels", "--start", data_start, "--end", data_end]),
        ("features", py + ["src.features.baseline_features", "--bundle"]),
    ]
    if preset == "final":
        # Separation is an explicit step after all feature tables exist.
        return plan
    s = ["--seeds", *seeds, "--tag", tag,
         "--train", *sp["train"], "--val", *sp["val"], "--test", *sp["test"]]
    if importlib.util.find_spec("src.models.gbt") is not None:
        plan += [
            ("rule", py + ["src.models.rule", "--tag", tag]),
            ("gbt_base", py + ["src.models.gbt", *s]),
            ("evaluate_base", py + ["src.evaluate", "--tag", tag, "--models", "rule_floor", "gbt_baseline"]),
        ]
        # XGB-Graph: token-token graph, then GBT on own + neighbor-aggregated features
        plan += [
            ("token_graph", py + ["src.graph.token_graph"]),
            ("xgb_graph", py + ["src.models.xgb_graph", *s]),
            ("xgb_graph_lbl", py + ["src.models.xgb_graph", "--label-feats", *s]),
            ("evaluate_xgb_graph", py + ["src.evaluate", "--tag", tag, "--suffix", "_xgb_graph",
                                        "--pairs", "xgb_graph:gbt_baseline", "xgb_graph_lbl:gbt_baseline"]),
        ]
    # More steps are added by each module's pull request.
    return plan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="dev")
    ap.add_argument("--tag", help="result name, defaults to the preset name")
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--from", dest="start_from", help="rerun from this step onward")
    ap.add_argument("--only", nargs="+", help="run only these steps, in the given order")
    ap.add_argument("--retries", type=int, default=3)
    a = ap.parse_args()
    a.tag = a.tag or a.preset

    if a.retries < 1:
        ap.error("--retries must be at least 1")
    output = os.environ.get("PROC_OUT") or a.preset
    plan = steps(a.preset, a.tag, a.seeds)
    names = [n for n, _ in plan]
    if a.start_from and a.start_from not in names:
        ap.error(f"unknown step: {a.start_from}")
    if a.only and set(a.only) - set(names):
        ap.error(f"unknown steps: {sorted(set(a.only) - set(names))}")
    identity = json.dumps([a.preset, output, a.tag, a.seeds], ensure_ascii=False)
    state = STATE / hashlib.sha256(identity.encode()).hexdigest()
    state.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "PROC_OUT": output, "PIPELINE_PRESET": a.preset}
    if a.start_from:
        for n in names[names.index(a.start_from):]:
            (state / f"{n}.done").unlink(missing_ok=True)
    if a.only:
        plan = [next(p for p in plan if p[0] == n) for n in a.only]

    t_all = time.time()
    for name, cmd in plan:
        done = state / f"{name}.done"
        if done.exists() and not a.only:
            print(f"[{name}] already done, skipping", flush=True)
            continue
        done.unlink(missing_ok=True)
        print(f"\n===== [{name}] start {time.strftime('%H:%M:%S')} =====", flush=True)
        t0 = time.time()
        for attempt in range(1, a.retries + 1):
            try:
                subprocess.run(cmd, cwd=ROOT, check=True, env=environment)
                break
            except subprocess.CalledProcessError as err:
                print(f"[{name}] failed (attempt {attempt}/{a.retries}): {err}", flush=True)
                if attempt == a.retries:
                    sys.exit(f"[{name}] stopped. Fix the error and run the same command to resume.")
                time.sleep(30 * attempt)
        temporary_marker = done.with_suffix(".tmp")
        temporary_marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        temporary_marker.replace(done)
        print(f"===== [{name}] done in {(time.time() - t0) / 60:.1f} min =====", flush=True)
    print(f"\nAll steps done in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
