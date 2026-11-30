"""规则与指标的单元测试：验收标准"指标与手工核算一致"由这里保证。

不调 API：用"完美裁判"（裁判输出 = 人工标注）和手写的小样本来验证口径。
"""
from pathlib import Path

import pandas as pd
import pytest

from evaluator import data_io, metrics, rules, scenario

ROOT = Path(__file__).resolve().parent.parent
SC = scenario.load(ROOT / "scenarios/debt_collection.yaml")
LOGS, _ = data_io.load_logs(ROOT / "data/debt_collection_50.csv", SC)


def perfect_judge(logs: pd.DataFrame) -> dict:
    return {
        r.id: {
            "status": "ok",
            "judge_intent": r.true_intent,
            "reply_ok": r.planted_type != "回复不当",
            "emotion": "负面" if r.planted_risk == "负面情绪" else "中性",
            "attribution": r.planted_attribution or "无问题",
            "reason": "",
        }
        for r in logs.itertuples()
    }


# ---------- 场景配置 ----------

def test_scenario_loads():
    assert len(SC.intent_names) == 10
    assert SC.is_high_priority("拒绝还款", "承诺还款")
    assert not SC.is_high_priority("协商延期", "承诺还款")


def test_scenario_validation_errors():
    raw = {
        "name": "x", "key": "x",
        "intents": [
            {"name": "A", "definition": "d", "example": "e"},
            {"name": "A", "definition": "d", "example": "e"},
            {"name": "B", "definition": "d", "example": "e", "polarity": "bad"},
        ],
        "confusable_pairs": [{"pair": ["A", "C"], "boundary": "b"}],
    }
    errs = "\n".join(scenario.validate(raw))
    assert "重名" in errs
    assert "polarity" in errs
    assert "不存在的意图「C」" in errs


# ---------- 示例数据 ----------

def test_sample_composition():
    vc = LOGS["planted_type"].value_counts().to_dict()
    assert vc == {"": 35, "意图识别错误": 5, "低置信度": 5, "回复不当": 5}
    assert set(LOGS["true_intent"]) == set(SC.intent_names)
    normal = LOGS[LOGS["planted_type"] == ""]
    assert normal["bot_confidence"].min() >= 0.75
    assert (normal["bot_intent"] == normal["true_intent"]).all()
    low = LOGS[LOGS["planted_type"] == "低置信度"]
    assert low["bot_confidence"].between(0.35, 0.58).all()


def test_data_validation():
    with pytest.raises(data_io.DataError, match="空"):
        data_io.load_logs(b"", SC)
    with pytest.raises(data_io.DataError, match="缺少必填列"):
        data_io.load_logs("id,user_utterance\n1,你好\n".encode(), SC)
    bad_conf = "id,user_utterance,bot_intent,bot_confidence,bot_reply\n1,你好,其他无效,1.5,嗯\n"
    with pytest.raises(data_io.DataError, match="0–1"):
        data_io.load_logs(bad_conf.encode(), SC)
    gbk = "id,user_utterance,bot_intent,bot_confidence,bot_reply\n1,你好,乱写的意图,0.9,嗯\n"
    df, warns = data_io.load_logs(gbk.encode("gbk"), SC)
    assert df.loc[0, "user_utterance"] == "你好"
    assert "乱写的意图" in warns[0]


# ---------- 规则 + 指标：完美裁判 ----------

def test_perfect_judge_default_threshold():
    df = rules.apply_rules(LOGS, perfect_judge(LOGS), SC, threshold=0.6)
    m = metrics.compute(df)
    assert m["evaluated"] == 50 and m["failed"] == 0
    assert m["accuracy"] == pytest.approx(45 / 50)
    assert m["badcase"] == 15
    assert m["badcase_rate"] == pytest.approx(0.3)
    assert m["by_type"] == {"意图识别错误": 5, "低置信度": 5, "回复不当": 5}
    assert m["negative"] == 8
    assert m["high_priority"] == 2
    assert m["judge"]["agreement"] == 1 and m["judge"]["kappa"] == pytest.approx(1)
    sc = m["self_check"]
    assert sc["recall"] == 1 and sc["precision"] == 1
    # 负面情绪但处理得当的正常对话不算 badcase
    normal_neg = df[(df["planted_type"] == "") & df["risk_negative"]]
    assert len(normal_neg) == 4 and not normal_neg["is_badcase"].any()


def test_threshold_changes_without_rejudging():
    judge = perfect_judge(LOGS)
    m = metrics.compute(rules.apply_rules(LOGS, judge, SC, threshold=0.5))
    # 0.47 / 0.44 / 0.38 三条低于 0.5
    assert m["by_type"]["低置信度"] == 3
    assert m["badcase"] == 13


def test_hidden_true_intent_uses_judge():
    judge = perfect_judge(LOGS)
    a_normal = LOGS.loc[LOGS["planted_type"] == "", "id"].iloc[0]
    judge[a_normal]["judge_intent"] = "其他无效" if LOGS.set_index("id").loc[a_normal, "true_intent"] != "其他无效" else "承诺还款"

    shown = metrics.compute(rules.apply_rules(LOGS, judge, SC, use_true_intent=True))
    hidden = metrics.compute(rules.apply_rules(LOGS, judge, SC, use_true_intent=False))

    # 显示标注时，裁判错了不影响 badcase，只影响裁判一致率
    assert shown["badcase"] == 15
    assert shown["judge"]["agreement"] == pytest.approx(49 / 50)
    assert shown["judge"]["disagreements"] == [a_normal]
    # 巡检模式下，裁判错误会变成一条误报
    assert hidden["ref_sources"] == ["裁判"]
    assert hidden["badcase"] == 16
    assert hidden["self_check"]["false_positives"] == [a_normal]
    assert hidden["self_check"]["precision"] == pytest.approx(15 / 16)


# ---------- 手工核算的小样本 ----------

def _tiny():
    logs = pd.DataFrame({
        "id": ["1", "2", "3", "4"],
        "user_utterance": ["a", "b", "c", "d"],
        "bot_intent": ["承诺还款", "拒绝还款", "询问欠款", "其他无效"],
        "bot_confidence": [0.9, 0.8, 0.5, 0.9],
        "bot_reply": ["", "", "", ""],
        "true_intent": ["承诺还款", "承诺还款", "询问欠款", "其他无效"],
        "planted_type": ["", "", "", ""],
        "planted_attribution": ["", "", "", ""],
        "planted_risk": ["", "", "", ""],
        "note": ["", "", "", ""],
    })
    judge = {
        "1": {"status": "ok", "judge_intent": "承诺还款", "reply_ok": True, "emotion": "中性", "attribution": "无问题"},
        "2": {"status": "ok", "judge_intent": "承诺还款", "reply_ok": False, "emotion": "负面", "attribution": "NLP理解"},
        "3": {"status": "ok", "judge_intent": "询问欠款", "reply_ok": True, "emotion": "中性", "attribution": "NLP理解"},
        "4": {"status": "failed", "error": "timeout"},
    }
    return logs, judge


def test_tiny_hand_computed():
    logs, judge = _tiny()
    df = rules.apply_rules(logs, judge, SC, threshold=0.6)
    m = metrics.compute(df)
    # 第 4 条评测失败，不进分母
    assert (m["total"], m["evaluated"], m["failed"]) == (4, 3, 1)
    # 3 条里 bot 对了 1、3 → 2/3
    assert m["accuracy"] == pytest.approx(2 / 3)
    # 第 2 条：意图错 + 回复不当（多命中算一条）；第 3 条：低置信度
    assert m["badcase"] == 2
    assert m["by_type"] == {"意图识别错误": 1, "低置信度": 1, "回复不当": 1}
    assert df.set_index("id").loc["2", "badcase_types"] == "意图识别错误、回复不当"
    assert m["high_priority"] == 1
    assert m["negative"] == 1
    assert m["attribution"]["NLP理解"] == 2
    assert m["confusion_top"] == [("承诺还款 → 拒绝还款", 1)]
    assert m["self_check"] is None


def test_kappa_hand_computed():
    # 一致率 0.5；期望一致率 (2*2+2*2)/16 = 0.5 → kappa 0
    assert metrics.cohen_kappa(list("AABB"), list("ABAB")) == pytest.approx(0)
    assert metrics.cohen_kappa(list("AB"), list("AB")) == pytest.approx(1)


# ---------- 第 3 晚：归因补充 + 自检细项 ----------

def test_low_conf_attribution_filled_by_rule():
    judge = perfect_judge(LOGS)
    low_ids = LOGS.loc[LOGS["planted_type"] == "低置信度", "id"].tolist()
    for i in low_ids:  # 真实裁判看不到置信度，会说"无问题"
        judge[i]["attribution"] = "无问题"
    df = rules.apply_rules(LOGS, judge, SC, threshold=0.6)
    low = df[df["id"].isin(low_ids)]
    assert (low["final_attribution"] == "NLP理解").all() and low["attribution_by_rule"].all()
    normal = df[~df["is_badcase"]]
    assert (normal["final_attribution"] == "").all()

    m = metrics.compute(df)
    # ASR 2 + NLP 3 + 低置信度 5 → NLP 8；回复不当 5
    assert m["attribution"] == {"ASR转写": 2, "NLP理解": 8, "话术回复": 5}
    sc = m["self_check"]
    assert sc["attribution"] == {"n": 15, "match": 15, "rate": 1.0, "mismatches": []}
    assert sc["risk"]["labeled"] == 8 and sc["risk"]["hit"] == 8 and sc["risk"]["extra"] == []
    assert sc["negative_normal"] == {"n": 4, "badcase": []}


# ---------- 电商场景：换配置即可复用 ----------

def test_ecommerce_scenario_and_sample():
    ec = scenario.load(ROOT / "scenarios/ecommerce.yaml")
    logs, warns = data_io.load_logs(ROOT / "data/ecommerce_20.csv", ec)
    assert warns == [] and len(ec.intent_names) == 10
    assert set(logs["true_intent"]) == set(ec.intent_names)
    assert logs["planted_type"].value_counts().to_dict() == {"": 14, "意图识别错误": 2, "低置信度": 2, "回复不当": 2}
    # 高优先级方向与催收相反：负向（投诉/取消）被当成中性的普通咨询
    assert ec.is_high_priority("退换货", "投诉售后")
    assert not ec.is_high_priority("拒绝还款", "承诺还款")

    m = metrics.compute(rules.apply_rules(logs, perfect_judge(logs), ec, threshold=0.6))
    assert m["badcase"] == 6 and m["high_priority"] == 1 and m["negative"] == 4
    assert m["self_check"]["recall"] == 1 and m["self_check"]["precision"] == 1


def test_broken_scenario_listed_with_error(tmp_path, monkeypatch):
    (tmp_path / "bad.yaml").write_text(
        "name: 坏配置\nkey: bad\nintents:\n  - {name: A, definition: d, example: e}\n"
        "  - {name: A, definition: d, example: e}\n  - {name: B, definition: d, example: e}\n"
        "confusable_pairs:\n  - {pair: [A, C], boundary: b}\n", encoding="utf-8")
    monkeypatch.setattr(scenario, "SCENARIO_DIR", tmp_path)
    opts = scenario.list_scenarios()
    assert list(opts) == ["bad.yaml（配置有误）"]
    with pytest.raises(scenario.ScenarioError, match="重名") as e:
        scenario.load(opts["bad.yaml（配置有误）"])
    assert "不存在的意图「C」" in str(e.value)
