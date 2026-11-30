"""Markdown 报告导出的测试：用预存的演示结果，不调 API。"""
from datetime import date, datetime
from pathlib import Path

from evaluator import data_io, judge, metrics, report, rules, scenario

ROOT = Path(__file__).resolve().parent.parent
SC = scenario.load(ROOT / "scenarios/debt_collection.yaml")
LOGS, _ = data_io.load_logs(ROOT / "data/debt_collection_50.csv", SC)
RESULTS, META = judge.load_results(ROOT / "data/debt_collection_50.results.json")


def build(results=RESULTS, hide_truth=False):
    df = rules.apply_rules(LOGS, results, SC, 0.6, use_true_intent=not hide_truth)
    patrol = metrics.compute(rules.apply_rules(LOGS, results, SC, 0.6, use_true_intent=False))
    return report.build_markdown(SC, df, metrics.compute(df), patrol, mode="演示结果", meta=META,
                                 threshold=0.6, hide_truth=hide_truth, generated_at=datetime(2026, 11, 30, 20, 0))


def test_markdown_sections_and_numbers():
    md = build()
    for h in ["# 对话评测报告 · 贷款催收外呼", "## 1 总览", "## 2 Badcase 分布", "## 3 裁判校准",
              "## 4 自检（示例数据，巡检模式）", "## 5 人工复核", "## 6 Badcase 明细", "## 7 风险提示：负面情绪"]:
        assert h in md
    assert "2026-11-30 20:00" in md
    assert "| Badcase | 15 条（30%） |" in md
    assert "| NLP理解 | 8 | 53% |" in md          # 3 条意图误判 + 5 条低置信度（规则补充）
    assert "（规则补充）" in md
    # 高优先级置顶
    detail = md.split("## 6 Badcase 明细")[1]
    assert detail.index("C025") < detail.index("C001") and detail.index("C048") < detail.index("C001")


def test_table_cells_are_escaped():
    assert report._cell("a|b\nc") == "a\\|b c"


def test_failed_rows_and_low_agreement_warning():
    results = {k: dict(v) for k, v in RESULTS.items()}
    results["C050"] = {"status": "failed", "error": "timeout"}
    for i in ["C001", "C002", "C003", "C005", "C007", "C008", "C009", "C010"]:
        results[i]["judge_intent"] = "其他无效" if results[i]["judge_intent"] != "其他无效" else "承诺还款"
    md = build(results)
    assert "评测失败（1 条" in md and "C050" in md.split("评测失败")[1]
    assert "裁判结论仅供参考" in md


def test_filename_has_date():
    assert report.filename(SC, date(2026, 11, 30)) == "report_debt_collection_2026-11-30.md"
