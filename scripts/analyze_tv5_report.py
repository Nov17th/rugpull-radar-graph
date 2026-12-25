"""Add dev-only robustness checks and local replay measurements to the official TV5 report."""

import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import pandas as pd

from scripts import run_tv5_official as run

REPORT = run.EXPERIMENTS / "tv5_official_results.md"
REPORT_SECTION = "## Kiểm tra bổ sung trên validation"
SECTION_START = "<!-- TV5 report checks start -->"
SECTION_END = "<!-- TV5 report checks end -->"


def origin_coverage(snapshot: Path) -> pd.DataFrame:
    rows = []
    with duckdb.connect() as con:
        for bundle in ("dev", "final"):
            paths = [run.CRAWL / f"{bundle}_cohorts.parquet", run.CRAWL / f"{bundle}_tokens.parquet",
                     snapshot / bundle / "content_feats_0s.parquet"]
            rows.append(con.execute("""
                SELECT c.split,
                       CASE WHEN t.cid_path <> '' THEN 'IPFS theo CID'
                            WHEN t.host_group = 'inline' THEN 'JSON nhúng trong URI'
                            WHEN t.host_group = 'unknown' THEN 'URI thiếu hoặc không nhận dạng được'
                            ELSE 'URI HTTP không có CID' END AS source,
                       count(*) AS eligible, sum(f.content_metadata_available) AS usable
                FROM read_parquet(?) c JOIN read_parquet(?) t USING (mint)
                JOIN read_parquet(?) f USING (mint)
                WHERE c.checkpoint_s = 0
                GROUP BY c.split, source ORDER BY c.split, eligible DESC
            """, list(map(str, paths))).df())
    audit = pd.concat(rows, ignore_index=True)
    found = audit.groupby("split")[["eligible", "usable"]].sum()
    coverage = pd.read_csv(snapshot / "coverage.csv").query("checkpoint_s == 0").set_index("split")
    pd.testing.assert_series_equal(found.eligible, coverage.loc[found.index, "eligible_tokens"],
                                  check_names=False, check_dtype=False)
    pd.testing.assert_series_equal(found.usable, coverage.loc[found.index, "metadata_tokens"],
                                  check_names=False, check_dtype=False)
    return audit


def compare_unseen_cids(checkpoints) -> list[dict]:
    from src.evaluate import B_DEFAULT, holm, paired_bootstrap

    rows = []
    cohort = str(run.CRAWL / "dev_cohorts.parquet")
    tokens = str(run.CRAWL / "dev_tokens.parquet")
    with duckdb.connect() as con:
        for t in checkpoints:
            stage = run.WORK / f"trained_{t}s/preds"
            base = str(stage / f"{run.BASE}_{t}s.parquet")
            model = str(stage / f"{run.MODEL}_{t}s.parquet")
            frame = con.execute("""
                WITH train_cids AS (
                    SELECT DISTINCT t.cid_path FROM read_parquet(?) c JOIN read_parquet(?) t USING (mint)
                    WHERE c.checkpoint_s = ? AND c.split = 'train' AND t.cid_path <> ''
                )
                SELECT b.label, b.created_ts, t.cid_path,
                       (b.score_s0 + b.score_s1 + b.score_s2) / 3 AS baseline,
                       (m.score_s0 + m.score_s1 + m.score_s2) / 3 AS with_metadata,
                       h.cid_path IS NOT NULL AS in_train
                FROM read_parquet(?) b JOIN read_parquet(?) m USING (mint)
                JOIN read_parquet(?) t USING (mint) LEFT JOIN train_cids h ON h.cid_path = t.cid_path
                WHERE b.split = 'val' AND m.split = 'val' AND t.cid_path <> ''
            """, [cohort, tokens, t, base, model, tokens]).df()
            unseen = frame[~frame.in_train]
            statistics = paired_bootstrap(unseen.label.to_numpy(), unseen.baseline.to_numpy(),
                                          unseen.with_metadata.to_numpy(), unseen.created_ts.to_numpy() // 3600,
                                          B_DEFAULT, np.random.default_rng(t + 3000))
            rows.append({"t": t, "n": len(unseen), "distinct_cid_paths": int(unseen.cid_path.nunique()),
                         "seen_tokens": int(frame.in_train.sum()),
                         **{key: statistics[key] for key in ("ap_base", "ap_new", "delta", "ci_low", "ci_high", "p_two")}})
    for row, p in zip(rows, holm([row["p_two"] for row in rows])):
        row["p_holm"] = p
    return rows


def validation_tables(t, config, snapshot, api):
    gbt, paired_bootstrap, bootstrap_size = api
    from src.config import SPLITS
    from sklearn.metrics import average_precision_score

    table, content, covered = run.load_features(gbt, t, snapshot / "dev")
    parts = gbt.split(table.assign(metadata=covered), SPLITS)
    val = parts["val"]
    stage = run.WORK / f"trained_{t}s"
    delivered = pd.read_parquet(run.EXPERIMENTS / "preds" / f"{run.MODEL}_dev_{t}s.parquet")
    delivered = delivered[delivered.split.eq("val")].set_index("mint")
    pd.testing.assert_series_equal(val.set_index("mint").label, delivered.loc[val.mint].label, check_dtype=False)
    augmented = delivered.loc[val.mint, run.SCORE_COLUMNS].mean(axis=1).to_numpy()
    baseline = []
    for seed in run.SEEDS:
        saved = joblib.load(stage / "models" / run.BASE / f"{t}s_s{seed}.joblib")
        baseline.append(saved["model"].predict_proba(val[saved["cols"]])[:, 1])
    baseline = np.asarray(baseline).mean(axis=0)
    mask = val.metadata.to_numpy()
    old = config["comparison"]
    assert np.isclose(average_precision_score(val.label[mask], baseline[mask]), old["ap_base"], atol=1e-10)
    assert np.isclose(average_precision_score(val.label[mask], augmented[mask]), old["ap_new"], atol=1e-10)
    stats = paired_bootstrap(val.label.to_numpy(), baseline, augmented, val.created_ts.to_numpy() // 3600,
                             bootstrap_size, np.random.default_rng(t + 1000))
    overall = {"t": t, "n": len(val), "metadata_n": int(mask.sum()), "positive_rate_with": float(val.label[mask].mean()),
               "positive_rate_without": float(val.label[~mask].mean()),
               **{k: stats[k] for k in ("ap_base", "ap_new", "delta", "ci_low", "ci_high", "p_two")}}
    cohort = pd.concat([parts["train"], val.loc[val.metadata]], ignore_index=True).drop(columns="metadata")
    return overall, cohort, content, val, delivered


def group_ablation(t, config, cohort, content):
    from sklearn.metrics import average_precision_score
    from src import preds
    from src.config import SPLITS
    from src.models import gbt

    development = {name: SPLITS[name] for name in ("train", "val")}
    groups = gbt.split(cohort, development)
    json_fields = [column for column in content if column.startswith("content_has_")]
    uri_fields = [column for column in content if column not in json_fields]
    assert json_fields and uri_fields
    result = {"t": t, "n": len(groups["val"]), "base": config["comparison"]["ap_base"],
              "combined": config["comparison"]["ap_new"]}
    for variant, drop in (("uri_and_name", json_fields), ("json_only", uri_fields)):
        print(f"[{t}s] fitting dev-only ablation: {variant}", flush=True)
        gbt.fit_report(cohort, t, development, seeds=run.SEEDS, preds_name=variant, drop_cols=drop, save=False)
        data = preds.read(variant, t)
        pd.testing.assert_frame_equal(data[["mint", "label", "created_ts"]],
                                      groups["val"][["mint", "label", "created_ts"]], check_dtype=False)
        result[variant] = float(average_precision_score(data.label, data[run.SCORE_COLUMNS].mean(axis=1)))
    return result


def replay(t, config, val, delivered):
    from src.config import SPLITS

    stage = run.WORK / f"trained_{t}s" / "models" / run.MODEL
    fields = config["models"][run.MODEL]["features"]
    models = []
    for seed in run.SEEDS:
        path = stage / f"{t}s_s{seed}.joblib"
        assert run.digest(path) == config["selected_model_sha256"][str(seed)]
        model = joblib.load(path)
        assert model["cols"] == fields
        models.append(model["model"])
    start = int(pd.Timestamp(SPLITS["val"][0], tz="UTC").timestamp())
    day = val[val.created_ts.between(start, start + 86400, inclusive="left")].sort_values(["created_ts", "mint"])
    sample = day.iloc[np.linspace(0, len(day) - 1, min(400, len(day)), dtype=int)].mint.tolist()
    assert len(sample) > 32 and len(set(sample)) == len(sample)
    lookup = day.set_index("mint")[fields]

    def score(mint):
        row = lookup.loc[[mint]]
        return [model.predict_proba(row)[0, 1] for model in models]

    for mint in sample[:32]:
        score(mint)
    latency, predictions = [], []
    for mint in sample:
        first = time.perf_counter_ns()
        predictions.append(score(mint))
        latency.append((time.perf_counter_ns() - first) / 1_000_000)
    difference = np.abs(np.asarray(predictions) - delivered.loc[sample, run.SCORE_COLUMNS].to_numpy())
    assert difference.max() <= 1e-12
    return {"t": t, "count": len(sample), "p50_ms": float(np.percentile(latency, 50)),
            "p95_ms": float(np.percentile(latency, 95)), "max_score_difference": float(difference.max())}


def update_report(coverage, overall, ablation, timing, unseen_cids=()):
    previous = REPORT.read_text()
    after = ""
    if SECTION_START in previous:
        previous, old_section = previous.split(SECTION_START, maxsplit=1)
        _, after = old_section.split(SECTION_END, maxsplit=1)
    else:
        previous = previous.split("\n" + REPORT_SECTION, maxsplit=1)[0]
    rows = [REPORT_SECTION, "", "### Độ phủ theo loại URI ở 0s", "",
            "Crawler tái sử dụng metadata khi trùng CID và đường dẫn. Nội dung từ HTTP có thể thay đổi chỉ được "
            "dùng khi có bản lưu đúng thời điểm. Bảng dưới tính trên token còn mở, hợp lệ và có graph features.", "",
            "| Tập | Loại URI | Số token | Metadata dùng được |", "|---|---|---:|---:|"]
    for row in coverage.itertuples(index=False):
        rows.append(f"| {row.split} | {row.source} | {row.eligible:,} | {int(row.usable):,} |")
    rows += ["", "Kiểm tra pilot cho thấy `metadata.j7tracker.io` gặp lỗi phân giải DNS ở 298 lượt kiểm tra. "
             "Đây là quan sát tại lúc crawl pilot. Với các URI IPFS, gateway khác hoặc nút IPFS cục bộ có thể "
             "phục hồi nội dung theo cùng CID.", "", "### Kết quả trên toàn bộ validation", "",
             "Dùng mô hình đã chọn trong thí nghiệm chính và giữ cả token thiếu metadata ở từng mốc. "
             "Kết quả phản ánh hiệu năng trên toàn bộ token validation đủ điều kiện trong tập dev. "
             "Cấu hình đã được lựa chọn trên val, nên cả hai bảng val phục vụ phân tích phát triển.", "",
             "| Mốc | Số token | PR-AUC đồ thị | PR-AUC đồ thị + metadata | Δ | KTC 95% |",
             "|---|---:|---:|---:|---:|---|"]
    for r in overall:
        rows.append(f"| {r['t']}s | {r['n']:,} | {r['ap_base']:.4f} | {r['ap_new']:.4f} | {r['delta']:+.4f} | "
                    f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] |")
    significant = [f"{r['t']}s" for r in overall if r["p_holm"] < 0.05 and r["delta"] > 0]
    if significant:
        rows += ["", f"Trên toàn bộ validation, mức tăng còn có ý nghĩa sau hiệu chỉnh Holm ở {', '.join(significant)}."]
    first = next(r for r in overall if r['t'] == 0)
    rows += ["", f"Ở 0s, tỷ lệ sống sót của nhóm có metadata là {100 * first['positive_rate_with']:.2f}%, "
             f"so với {100 * first['positive_rate_without']:.2f}% ở nhóm thiếu metadata. Bảng tập con đo tín hiệu bổ sung khi "
             "có metadata. Bảng còn lại đo hiệu năng trên toàn bộ validation."]
    if unseen_cids:
        rows += ["", "### Validation trên CID và đường dẫn chưa gặp trong train", "",
                 "Lọc các token validation có IPFS theo CID và loại các cặp CID cùng đường dẫn đã xuất hiện trong "
                 "tập train tại cùng mốc. Hai mô hình và điểm dự đoán giữ nguyên từ phép so sánh chính. "
                 "Phép đối chứng kiểm tra mức tăng khi nội dung được tham chiếu bằng một cặp CID và đường dẫn mới với train.", "",
                 "| Mốc | Token có cặp mới | Cặp mới riêng biệt | PR-AUC đồ thị | PR-AUC đồ thị + metadata | Δ | KTC 95% |",
                 "|---|---:|---:|---:|---:|---:|---|"]
        for r in unseen_cids:
            rows.append(f"| {r['t']}s | {r['n']:,} | {r['distinct_cid_paths']:,} | {r['ap_base']:.4f} | "
                        f"{r['ap_new']:.4f} | {r['delta']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] |")
        improved = [f"{r['t']}s" for r in unseen_cids if r['delta'] > 0 and r['p_holm'] < .05]
        if improved:
            rows += ["", "Sau hiệu chỉnh Holm, mức tăng trên các cặp CID và đường dẫn mới có ý nghĩa ở "
                     + ", ".join(improved) + "."]
    rows += ["", "### Đóng góp của hai nhóm đặc trưng", "",
             "Hai bản bổ sung chỉ chạy trên dev. Nhóm URI/tên gồm host và mẫu tên lặp trong 24 giờ trước đó. "
             "Nhóm JSON gồm cờ có mô tả và liên kết X, website, Telegram. Các bản chọn tham số bằng cùng lưới GBT "
             "và đều được so trên cùng tập con validation có metadata. Quy tắc xử lý giá trị khuyết giống phép so sánh "
             "chính. Bảng này trình bày PR-AUC khám phá.", "",
             "| Mốc | Đồ thị | + URI/tên | + JSON | + Cả hai nhóm |", "|---|---:|---:|---:|---:|"]
    for r in ablation:
        rows.append(f"| {r['t']}s | {r['base']:.4f} | {r['uri_and_name']:.4f} | {r['json_only']:.4f} | {r['combined']:.4f} |")
    groups = {"base": "đồ thị", "uri_and_name": "URI/tên", "json_only": "JSON", "combined": "cả hai nhóm"}
    leaders = [f"{groups[max(groups, key=r.get)]} ở {r['t']}s" for r in ablation]
    rows += ["", "Các bản có PR-AUC cao nhất trong kiểm tra này là " + ", ".join(leaders) + "."]
    rows += ["", "### Độ trễ replay cục bộ", "",
             "Phát lại tuần tự các token của ngày 22/8 UTC theo thời gian tạo, trên máy đã nạp sẵn mô hình. "
             "Đo từ lúc tra cứu một dòng đặc trưng đã tính theo mint đến lúc thu đủ điểm của ba seed. "
             "Đối chiếu từng điểm với file batch dev đã xuất.", "",
             "| Mốc | Lượt chấm | p50 (ms) | p95 (ms) | Sai lệch tối đa so với batch |", "|---|---:|---:|---:|---:|"]
    for r in timing:
        rows.append(f"| {r['t']}s | {r['count']:,} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['max_score_difference']:.2g} |")
    rows += ["", "Phép đo dành cho tầng chấm điểm tại máy cục bộ với các bảng đặc trưng đã có. "
             "Độ trễ đầu cuối của hệ thống nhóm cần mốc thời gian từ lúc nhận sự kiện đến lúc điểm được ghi ra.", ""]
    staged = REPORT.with_suffix(".tmp")
    staged.write_text(previous.rstrip() + "\n\n" + SECTION_START + "\n" + "\n".join(rows)
                      + SECTION_END + "\n" + after.lstrip("\n"), encoding="utf-8")
    staged.replace(REPORT)


def main():
    run.upstream_code()
    from src import preds
    from src.evaluate import B_DEFAULT, holm, paired_bootstrap
    from src.models import gbt

    snapshot = run.WORK / "snapshot"
    config = json.loads((run.WORK / "frozen_model.json").read_text())
    manifest = json.loads((run.WORK / "complete.json").read_text())
    for artifact in manifest["files"]:
        assert run.digest(Path(artifact["path"])) == artifact["sha256"]
    coverage = origin_coverage(snapshot)
    print(coverage.to_string(index=False), flush=True)
    overall, ablation, timing = [], [], []
    with TemporaryDirectory(prefix="tv5-report-", dir=run.WORK) as temp:
        original_preds_dir = preds.PREDS_DIR
        preds.PREDS_DIR = Path(temp)
        try:
            for row in config["checkpoints"]:
                t = row["checkpoint_s"]
                stats, matched_training, fields, val, delivered = validation_tables(
                    t, row, snapshot, (gbt, paired_bootstrap, B_DEFAULT))
                overall.append(stats)
                print(f"[{t}s] full validation PR-AUC delta {stats['delta']:+.5f}", flush=True)
                replay_stats = replay(t, row, val, delivered)
                timing.append(replay_stats)
                print(f"[{t}s] replay p95 {replay_stats['p95_ms']:.3f}ms", flush=True)
                ablation.append(group_ablation(t, row, matched_training, fields))
        finally:
            preds.PREDS_DIR = original_preds_dir
    for row, adjusted in zip(overall, holm([r["p_two"] for r in overall])):
        row["p_holm"] = adjusted
    for artifact in manifest["files"]:
        assert run.digest(Path(artifact["path"])) == artifact["sha256"]
    unseen_cids = compare_unseen_cids([row["checkpoint_s"] for row in config["checkpoints"]])
    run.write_json(run.WORK / "report_checks.json", {"origin_coverage": coverage.to_dict("records"),
                   "full_validation": overall, "feature_groups": ablation, "local_replay": timing,
                   "unseen_cid_validation": unseen_cids})
    update_report(coverage, overall, ablation, timing, unseen_cids)
    for output in (overall, ablation, timing):
        print(pd.DataFrame(output).to_string(index=False), flush=True)
    print(f"Updated {REPORT} and verified all eight original prediction file hashes", flush=True)


if __name__ == "__main__":
    main()
