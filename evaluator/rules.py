"""Badcase 与风险标记规则。

裁判（大模型）只输出判断字段；是不是 badcase 由这里的规则决定，
保证口径透明、可复算，调阈值时不需要重新调 API。
"""
from __future__ import annotations

import pandas as pd

from .scenario import Scenario

INTENT_ERROR = "意图识别错误"
LOW_CONF = "低置信度"
BAD_REPLY = "回复不当"
BADCASE_TYPES = [INTENT_ERROR, LOW_CONF, BAD_REPLY]
NEGATIVE = "负面情绪"
ATTRIBUTIONS = ["ASR转写", "NLP理解", "话术回复", "无问题"]

# 裁判结果中每条对话的字段
JUDGE_FIELDS = ["judge_intent", "reply_ok", "emotion", "attribution", "reason"]


def apply_rules(
    logs: pd.DataFrame,
    judge: dict[str, dict],
    scenario: Scenario,
    threshold: float = 0.6,
    use_true_intent: bool = True,
) -> pd.DataFrame:
    """把裁判结果合并进日志并打标。

    judge: {id: {"status": "ok" | "failed", "judge_intent": ..., "reply_ok": bool,
                 "emotion": ..., "attribution": ..., "reason": ..., "error": ...}}
    use_true_intent: False 时模拟"巡检模式"，即使有人工标注也只用裁判意图作参考。
    """
    df = logs.copy()
    for f in JUDGE_FIELDS:
        df[f] = df["id"].map(lambda i, f=f: (judge.get(i) or {}).get(f))
    df["eval_status"] = df["id"].map(
        lambda i: "ok" if (judge.get(i) or {}).get("status") == "ok" else "failed"
    )
    ok = df["eval_status"] == "ok"

    has_true = df["true_intent"] != ""
    use_true = has_true & use_true_intent
    df["ref_intent"] = df["true_intent"].where(use_true, df["judge_intent"])
    df["ref_source"] = use_true.map({True: "人工标注", False: "裁判"})

    df["hit_intent_error"] = ok & (df["bot_intent"] != df["ref_intent"])
    df["hit_low_conf"] = ok & (df["bot_confidence"] < threshold)
    df["hit_bad_reply"] = ok & (df["reply_ok"] == False)  # noqa: E712  (None 不算命中)
    df["risk_negative"] = ok & (df["emotion"] == "负面")

    hits = df[["hit_intent_error", "hit_low_conf", "hit_bad_reply"]]
    df["is_badcase"] = hits.any(axis=1)
    df["badcase_types"] = hits.apply(
        lambda r: "、".join(t for t, h in zip(BADCASE_TYPES, r) if h), axis=1
    )
    df["high_priority"] = ok & df.apply(
        lambda r: scenario.is_high_priority(r["bot_intent"], r["ref_intent"]), axis=1
    )
    return df
