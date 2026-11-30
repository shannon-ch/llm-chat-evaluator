"""评测指标。口径见 PRD 第 8 节，所有分母都只算成功评测的条数。"""
from __future__ import annotations

from collections import Counter

import pandas as pd

from .rules import BADCASE_TYPES, PROBLEM_ATTRIBUTIONS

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
        "attribution": {a: int((bad["final_attribution"] == a).sum()) for a in PROBLEM_ATTRIBUTIONS},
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
        # 归因：检出的植入条目里，最终归因与预期一致的比例
        hit = ev[planted & flagged & (ev["planted_attribution"] != "")]
        attr_ok = hit["final_attribution"] == hit["planted_attribution"]
        m["self_check"]["attribution"] = {
            "n": len(hit), "match": int(attr_ok.sum()), "rate": _ratio(int(attr_ok.sum()), len(hit)),
            "mismatches": hit.loc[~attr_ok, "id"].tolist(),
        }
        # 风险提示：负面情绪与标注对照；"负面但处理得当"的正常对话不应算 badcase
        labeled = ev["planted_risk"] == "负面情绪"
        risk = ev["risk_negative"]
        m["self_check"]["risk"] = {
            "labeled": int(labeled.sum()), "flagged": int(risk.sum()), "hit": int((labeled & risk).sum()),
            "missed": ev.loc[labeled & ~risk, "id"].tolist(), "extra": ev.loc[~labeled & risk, "id"].tolist(),
        }
        calm_ok = ev[~planted & labeled]
        m["self_check"]["negative_normal"] = {
            "n": len(calm_ok), "badcase": calm_ok.loc[calm_ok["is_badcase"], "id"].tolist(),
        }
    else:
        m["self_check"] = None
    return m


__all__ = ["compute", "cohen_kappa", "BADCASE_TYPES"]
