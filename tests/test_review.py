"""F7 人工复核的测试：统计口径、阈值变化、CSV 保存与恢复。"""
from pathlib import Path

import pytest

from evaluator import data_io, judge, metrics, report, review, rules, scenario

ROOT = Path(__file__).resolve().parent.parent
SC = scenario.load(ROOT / "scenarios/debt_collection.yaml")
LOGS, _ = data_io.load_logs(ROOT / "data/debt_collection_50.csv", SC)
RESULTS, META = judge.load_results(ROOT / "data/debt_collection_50.results.json")


def df_at(threshold=0.6):
    return rules.apply_rules(LOGS, RESULTS, SC, threshold)


def test_summary_counts_and_fp_rate():
    reviews = {
        "C001": {"verdict": "确认", "note": ""},
        "C025": {"verdict": "确认", "note": ""},
        "C006": {"verdict": "误报", "note": "按话术规范可以先核实"},
        "C050": {"verdict": "未复核", "note": "再看看"},
    }
    s = review.summarize(df_at(), reviews)
    assert (s["badcase"], s["reviewed"], s["pending"]) == (15, 3, 12)
    assert (s["confirmed"], s["false_positive"]) == (2, 1)
    assert s["fp_rate"] == pytest.approx(1 / 3)       # 未复核不进分母
    assert s["false_positive_ids"] == ["C006"] and s["inactive"] == []


def test_review_kept_but_not_counted_after_threshold_change():
    reviews = {"C020": {"verdict": "误报", "note": ""}}  # C020 置信度 0.38
    assert review.summarize(df_at(0.6), reviews)["false_positive"] == 1
    s = review.summarize(df_at(0.3), reviews)          # 阈值调低，C020 不再是 badcase
    assert s["false_positive"] == 0 and s["reviewed"] == 0 and s["inactive"] == ["C020"]
    assert s["fp_rate"] is None


def test_csv_roundtrip_and_validation():
    reviews = {"C001": {"verdict": "确认", "note": "ASR 错字"}, "C006": {"verdict": "误报", "note": ""},
               "C050": {"verdict": "未复核", "note": ""}}  # 未复核且无备注的不导出
    raw = review.to_csv(reviews)
    loaded, warns = review.from_csv(raw, set(LOGS["id"]))
    assert loaded == {k: v for k, v in reviews.items() if k != "C050"} and warns == []

    _, warns = review.from_csv("id,复核结论,复核备注\nX999,确认,\n".encode(), set(LOGS["id"]))
    assert "X999" in warns[0]
    with pytest.raises(review.ReviewError, match="缺少列"):
        review.from_csv("id,结论\nC001,确认\n".encode(), set(LOGS["id"]))
    with pytest.raises(review.ReviewError, match="C001"):
        review.from_csv("id,复核结论,复核备注\nC001,对的,\n".encode(), set(LOGS["id"]))


def test_report_includes_review():
    df = df_at()
    patrol = metrics.compute(rules.apply_rules(LOGS, RESULTS, SC, 0.6, use_true_intent=False))
    kw = dict(mode="演示结果", meta=META, threshold=0.6, hide_truth=False)
    md = report.build_markdown(SC, df, metrics.compute(df), patrol, **kw)
    assert "## 5 人工复核" in md and "尚未复核" in md

    reviews = {"C006": {"verdict": "误报", "note": "可以先核实"}, "C001": {"verdict": "确认", "note": ""}}
    md = report.build_markdown(SC, df, metrics.compute(df), patrol, reviews=reviews, **kw)
    assert "| 工具误报率（误报 ÷ 已复核） | 50% |" in md
    assert "误报：可以先核实" in md.split("## 6 Badcase 明细")[1]
