"""Test keeping creation-time URI and name signals when JSON is missing, using dev only."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from scripts import run_tv5_official as tv5

REPORT = tv5.EXPERIMENTS / "tv5_official_results.md"
RESULT = tv5.EXPERIMENTS / "tv5_missing_metadata_validation.csv"
START = "<!-- TV5 missing metadata check start -->"
END = "<!-- TV5 missing metadata check end -->"


def verify_delivery() -> None:
    manifest = json.loads((tv5.WORK / "complete.json").read_text())
    assert len(manifest["files"]) == 8
    for row in manifest["files"]:
        path = Path(row["path"])
        if tv5.digest(path) != row["sha256"]:
            raise ValueError(f"Unexpected change to the official predictions: {path}")


def compare_checkpoint(config: dict, dev: Path) -> list[dict]:
    from src.config import SPLITS
    from src.evaluate import B_DEFAULT, paired_bootstrap
    from src.models import gbt

    t = config["checkpoint_s"]
    data, content, covered = tv5.load_features(gbt, t, dev, keep_uri_when_missing=True)
    on_chain = [name for name in content if name.startswith("content_host_") or name == "content_name_template_matches_24h"]
    json_flags = [name for name in content if name.startswith("content_has_")]
    if not on_chain or not json_flags:
        raise ValueError(f"Missing TV5 feature groups at {t}s")
    if data.loc[~covered, on_chain].isna().any().any() or data.loc[~covered, json_flags].notna().any().any():
        raise ValueError(f"Incorrect missing-value treatment at {t}s")
    parts = gbt.split(data.assign(has_json=covered), {key: SPLITS[key] for key in ("train", "val")})
    train, val = parts["train"], parts["val"]
    delivered = pd.read_parquet(tv5.EXPERIMENTS / "preds" / f"{tv5.MODEL}_dev_{t}s.parquet")
    delivered = delivered.loc[delivered.split.eq("val")].set_index("mint").loc[val.mint]
    np.testing.assert_array_equal(delivered.label.to_numpy(), val.label.to_numpy())
    old = delivered[tv5.SCORE_COLUMNS].mean(axis=1).to_numpy()
    predictions = []
    stage = tv5.WORK / f"trained_{t}s/models/{tv5.MODEL}"
    print(f"[{t}s] using fixed parameters and iteration counts on {len(train):,} train tokens", flush=True)
    for seed in tv5.SEEDS:
        path = stage / f"{t}s_s{seed}.joblib"
        if tv5.digest(path) != config["selected_model_sha256"][str(seed)]:
            raise ValueError(f"Frozen model changed at {t}s, seed {seed}")
        saved = joblib.load(path)
        columns = saved["cols"]
        refit = clone(saved["model"])
        if refit.get_params()["early_stopping"] or refit.get_params()["max_iter"] != saved["model"].n_iter_:
            raise ValueError(f"The frozen estimator does not carry a fixed iteration count at {t}s, seed {seed}")
        refit.fit(train[columns], train.label)
        predictions.append(refit.predict_proba(val[columns])[:, 1])
    new = np.asarray(predictions).mean(axis=0)
    valid = val.has_json.to_numpy()
    rows = []
    for name, take in (("all", np.ones(len(val), dtype=bool)), ("without_json", ~valid), ("with_json", valid)):
        truth = val.label.to_numpy()[take]
        stats = paired_bootstrap(truth, old[take], new[take], val.created_ts.to_numpy()[take] // 3600,
                                 B_DEFAULT, np.random.default_rng(t + 5000))
        rows.append({"checkpoint_s": t, "subset": name, "n": int(take.sum()),
                     **{key: stats[key] for key in ("ap_base", "ap_new", "delta", "ci_low", "ci_high", "p_two")}})
    return rows


def update_report(results: pd.DataFrame) -> None:
    previous = REPORT.read_text(encoding="utf-8")
    after = ""
    if START in previous:
        previous, old_section = previous.split(START, maxsplit=1)
        _, after = old_section.split(END, maxsplit=1)
    names = {"all": "Toàn bộ val", "without_json": "Thiếu JSON", "with_json": "Có JSON"}
    rows = [START, "## Giữ tín hiệu có sẵn khi thiếu JSON", "",
            "Host của URI và mẫu tên 24 giờ đều lấy được từ dữ liệu khi tạo token. Bản thử giữ các cột này khi crawler "
            "thiếu JSON, còn bốn cờ mô tả và liên kết tiếp tục là giá trị khuyết. Dùng lại tham số, số vòng và ba seed "
            "của mô hình TV5 đã chốt, rồi fit lại trên cùng tập train để kiểm tra đúng thay đổi trong cách xử lý dữ liệu.", "",
            "| Mốc | Tập con | Token | PR-AUC bản đã chốt | PR-AUC bản giữ URI/tên | Δ | KTC 95% |",
            "|---|---|---:|---:|---:|---:|---|"]
    for row in results.itertuples(index=False):
        rows.append(f"| {row.checkpoint_s}s | {names[row.subset]} | {row.n:,} | {row.ap_base:.4f} | {row.ap_new:.4f} | "
                    f"{row.delta:+.4f} | [{row.ci_low:+.4f}, {row.ci_high:+.4f}] |")
    overall = results[results.subset.eq("all")]
    wins = overall.loc[(overall.delta > 0) & (overall.p_holm < .05), "checkpoint_s"].tolist()
    losses = overall.loc[(overall.delta < 0) & (overall.p_holm < .05), "checkpoint_s"].tolist()
    rows += [""]
    if wins:
        rows.append("Trên toàn bộ validation, bản thử tăng PR-AUC với p hiệu chỉnh Holm dưới 0,05 ở mốc "
                    + ", ".join(f"{t}s" for t in wins) + ".")
    if losses:
        rows.append("Trên toàn bộ validation, bản thử giảm PR-AUC với p hiệu chỉnh Holm dưới 0,05 ở mốc "
                    + ", ".join(f"{t}s" for t in losses) + ".")
    if not wins and not losses:
        rows.append("Mức chênh trên toàn bộ validation ở cả bốn mốc có p hiệu chỉnh Holm từ 0,05 trở lên.")
    rows += ["", "Bảng là đối chứng trên dev. Bộ điểm đã bàn giao dùng cấu hình TV5 được chốt trước lượt thử này.", END, ""]
    temporary = REPORT.with_suffix(".tmp")
    temporary.write_text(previous.rstrip() + "\n\n" + "\n".join(rows) + after.lstrip("\n"), encoding="utf-8")
    temporary.replace(REPORT)


def main() -> None:
    revision = tv5.upstream_code()
    from src.evaluate import holm

    frozen = json.loads((tv5.WORK / "frozen_model.json").read_text())
    if revision != frozen["code_revision"]:
        raise ValueError("The dev comparison requires the same checkout as the official TV5 fit")
    verify_delivery()
    dev = tv5.WORK / "snapshot/dev"
    rows = [row for config in frozen["checkpoints"] for row in compare_checkpoint(config, dev)]
    results = pd.DataFrame(rows)
    for _, group in results.groupby("subset"):
        results.loc[group.index, "p_holm"] = holm(group.p_two.tolist())
    verify_delivery()
    results.to_csv(RESULT, index=False)
    update_report(results)
    print(results.to_string(index=False), flush=True)
    print("Updated the report; all eight official prediction files match their original hashes.", flush=True)


if __name__ == "__main__":
    main()
