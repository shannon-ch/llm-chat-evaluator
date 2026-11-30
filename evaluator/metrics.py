"""评测指标。口径见 PRD 第 8 节，所有分母都只算成功评测的条数。"""
from __future__ import annotations

from collections import Counter

import pandas as pd

from .rules import ATTRIBUTIONS, BADCASE_TYPES

TYPE_COL = {"意图识别错误": "hit_intent_error", "低置信度": "hit_low_conf", "回复不当": "hit_bad_reply"}


def _ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """两组标签的 Cohen's Kappa。样本为空或期望一致率为 1 时返回 None。"""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if pe == 1:
        return None
    return (po - pe) / (1 - pe)


def compute(df: pd.DataFrame) -> dict:
    """df 为 rules.apply_rules 的输出。"""
    total = len(df)
    ev = df[df["eval_status"] == "ok"]
    n = len(ev)
    bad = ev[ev["is_badcase"]]

    m: dict = {
        "total": total,
        "evaluated": n,
        "failed": total - n,
        "accuracy": _ratio(int((ev["bot_intent"] == ev["ref_intent"]).sum()), n),
        "ref_sources": sorted(ev["ref_source"].unique().tolist()),
        "badcase": len(bad),
        "badcase_rate": _ratio(len(bad), n),
        "by_type": {t: int(ev[c].sum()) for t, c in TYPE_COL.items()},
        "negative": int(ev["risk_negative"].sum()),
        "high_priority": int(ev["high_priority"].sum()),
        "attribution": {a: int((bad["attribution"] == a).sum()) for a in ATTRIBUTIONS},
    }

    wrong = ev[ev["bot_intent"] != ev["ref_intent"]]
    pairs = Counter(f"{r} → {b}" for r, b in zip(wrong["ref_intent"], wrong["bot_intent"]))
    m["confusion_top"] = pairs.most_common(5)

    # 裁判校准：只在有人工标注的条目上算，和是否"隐藏真实标注"无关
    cal = ev[ev["true_intent"] != ""]
    if len(cal):
        agree = int((cal["judge_intent"] == cal["true_intent"]).sum())
        m["judge"] = {
            "n": len(cal),
            "agreement": agree / len(cal),
            "kappa": cohen_kappa(cal["true_intent"].tolist(), cal["judge_intent"].tolist()),
            "disagreements": cal.loc[cal["judge_intent"] != cal["true_intent"], "id"].tolist(),
        }
    else:
        m["judge"] = None

    # 自检：只有示例数据（带植入标记）才能算
    if (df["planted_type"] != "").any():
        planted = ev["planted_type"] != ""
        flagged = ev["is_badcase"]
        tp = int((planted & flagged).sum())
        m["self_check"] = {
            "planted": int((df["planted_type"] != "").sum()),
            "detected": tp,
            "flagged": int(flagged.sum()),
            "recall": _ratio(tp, int((df["planted_type"] != "").sum())),
            "precision": _ratio(tp, int(flagged.sum())),
            "missed": ev.loc[planted & ~flagged, "id"].tolist(),
            "false_positives": ev.loc[~planted & flagged, "id"].tolist(),
        }
    else:
        m["self_check"] = None
    return m


__all__ = ["compute", "cohen_kappa", "BADCASE_TYPES"]
