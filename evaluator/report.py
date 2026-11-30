"""Markdown 评测报告导出（纯函数，不依赖 Streamlit 和 API）。"""
from __future__ import annotations

from datetime import date, datetime

import pandas as pd

from . import review
from .scenario import Scenario

AGREEMENT_TARGET = 0.85


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.0%}"


def _cell(v) -> str:
    """表格单元格：转义竖线、去掉换行。"""
    return str(v).replace("|", "\\|").replace("\n", " ").strip() or "—"


def _table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _ids(df: pd.DataFrame, ids: list[str]) -> str:
    if not ids:
        return "无"
    by_id = df.set_index("id")
    return "；".join(f"{i}「{by_id.loc[i, 'user_utterance']}」" for i in ids)


def filename(scenario: Scenario, today: date | None = None) -> str:
    return f"report_{scenario.key}_{(today or date.today()).isoformat()}.md"


def sort_for_review(df: pd.DataFrame) -> pd.DataFrame:
    """高优先级置顶，其次 badcase，再按 id。"""
    return df.sort_values(["high_priority", "is_badcase", "id"], ascending=[False, False, True])


def build_markdown(
    scenario: Scenario,
    df: pd.DataFrame,
    m: dict,
    patrol: dict,
    *,
    mode: str,
    meta: dict,
    threshold: float,
    hide_truth: bool,
    generated_at: datetime | None = None,
    reviews: dict | None = None,
) -> str:
    """df / m 为当前模式的打标结果与指标；patrol 为巡检模式（隐藏标注）的指标，用于自检。"""
    ts = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M")
    out: list[str] = [
        f"# 对话评测报告 · {scenario.name}",
        "",
        f"- 生成时间：{ts}",
        f"- 结果来源：{mode} · 提示词版本 `{meta.get('prompt_version', '—')}` · 模型 `{meta.get('model', '—')}`",
        f"- 参考意图：{'、'.join(m['ref_sources']) or '—'}"
        + ("（已隐藏人工标注，模拟巡检）" if hide_truth else ""),
        f"- 低置信度阈值：{threshold:.2f}",
        "",
        "> 判定口径：大模型只当裁判，提供意图、回复是否恰当、情绪、归因等判断；是否 badcase 由规则决定。"
        "Badcase = 意图识别错误 / 低置信度 / 回复不当（多命中算一条）；负面情绪只做风险提示，不计入 badcase 率。",
        "",
        "## 1 总览",
        "",
        _table(["指标", "数值"], [
            ["对话总数", m["total"]],
            ["成功评测", f"{m['evaluated']}（失败 {m['failed']}）"],
            [f"机器人意图准确率（参考：{'、'.join(m['ref_sources'])}）", pct(m["accuracy"])],
            ["Badcase", f"{m['badcase']} 条（{pct(m['badcase_rate'])}）"],
            ["其中高优先级（正向意图被误判为负向）", f"{m['high_priority']} 条"],
            ["负面情绪（风险提示，不计入 badcase）", f"{m['negative']} 条"],
        ]),
        "",
        "## 2 Badcase 分布",
        "",
        "**按类型**（可多命中，合计可能大于 badcase 数）",
        "",
        _table(["类型", "条数"], [[t, n] for t, n in m["by_type"].items()]),
        "",
        "**按归因**（三步排查法：输入 ASR → 理解 NLP → 输出话术）",
        "",
        _table(["归因", "条数", "占 badcase"],
               [[a, n, pct(n / m["badcase"] if m["badcase"] else None)] for a, n in m["attribution"].items()]),
        "",
        "**意图混淆 Top 5**（参考意图 → 机器人意图）",
        "",
        _table(["混淆", "条数"], [[p, n] for p, n in m["confusion_top"]]) if m["confusion_top"] else "无",
        "",
    ]

    j = m["judge"]
    if j:
        kappa = "—" if j["kappa"] is None else f"{j['kappa']:.2f}"
        out += [
            "## 3 裁判校准",
            "",
            f"在 {j['n']} 条带人工标注的对话上：裁判一致率 **{pct(j['agreement'])}**，Cohen's Kappa **{kappa}**。",
            "",
        ]
        if j["agreement"] < AGREEMENT_TARGET:
            out += [f"> ⚠️ 裁判一致率低于 {AGREEMENT_TARGET:.0%}，裁判结论仅供参考。", ""]
        if j["disagreements"]:
            by_id = df.set_index("id")
            out += [_table(["id", "用户话术", "人工标注", "裁判意图", "裁判依据"], [
                [i, by_id.loc[i, "user_utterance"], by_id.loc[i, "true_intent"],
                 by_id.loc[i, "judge_intent"], by_id.loc[i, "reason"]] for i in j["disagreements"]]), ""]

    s = patrol.get("self_check")
    if s:
        a, r, nn = s["attribution"], s["risk"], s["negative_normal"]
        out += [
            "## 4 自检（示例数据，巡检模式）",
            "",
            "隐藏人工标注、只用裁判意图作参考时，对植入 badcase 的识别情况：",
            "",
            _table(["指标", "结果"], [
                ["检出率", f"{pct(s['recall'])}（{s['detected']}/{s['planted']}）"],
                ["精确率", f"{pct(s['precision'])}（{s['detected']}/{s['flagged']}）"],
                ["归因与预期一致", f"{pct(a['rate'])}（{a['match']}/{a['n']}）"],
                ["负面情绪识别", f"{r['hit']}/{r['labeled']}，多标 {len(r['extra'])} 条"],
                ["负面但处理得当的正常对话被标为 badcase", f"{len(nn['badcase'])}/{nn['n']}"],
            ]),
            "",
            f"- 漏检：{_ids(df, s['missed'])}",
            f"- 误报：{_ids(df, s['false_positives'])}",
            f"- 归因不一致：{_ids(df, a['mismatches'])}",
            "",
        ]

    reviews = reviews or {}
    rs = review.summarize(df, reviews)
    out += ["## 5 人工复核", ""]
    if rs["reviewed"]:
        out += [
            _table(["指标", "数值"], [
                ["已复核", f"{rs['reviewed']}/{rs['badcase']}（未复核 {rs['pending']}）"],
                ["人工确认的真实 badcase", f"{rs['confirmed']} 条"],
                ["误报", f"{rs['false_positive']} 条"],
                ["工具误报率（误报 ÷ 已复核）", pct(rs["fp_rate"])],
            ]),
            "",
            f"- 误报：{_ids(df, rs['false_positive_ids'])}",
        ]
        if rs["pending"]:
            out.append(f"- 还有 {rs['pending']} 条未复核，误报率只反映已复核部分")
        if rs["inactive"]:
            out.append(f"- 另有 {len(rs['inactive'])} 条复核过、但在当前阈值 / 模式下已不是 badcase，未计入：{'、'.join(rs['inactive'])}")
    else:
        out.append("尚未复核。可在页面「人工复核」区逐条确认或标为误报。")
    out.append("")

    bad = sort_for_review(df[df["is_badcase"]])
    out += [f"## 6 Badcase 明细（{len(bad)} 条，高优先级置顶）", ""]
    if len(bad):
        def verdict_cell(i: str) -> str:
            note = (reviews.get(i) or {}).get("note", "")
            return review.verdict_of(reviews, i) + (f"：{note}" if note else "")

        out.append(_table(
            ["id", "优先级", "用户话术", "机器人意图 → 参考意图", "置信度", "类型", "归因", "裁判依据", "人工复核"],
            [[r.id, "高" if r.high_priority else "", r.user_utterance,
              r.bot_intent if r.bot_intent == r.ref_intent else f"{r.bot_intent} → {r.ref_intent}",
              f"{r.bot_confidence:.2f}", r.badcase_types,
              r.final_attribution + ("（规则补充）" if r.attribution_by_rule else ""), r.reason,
              verdict_cell(r.id)]
             for r in bad.itertuples()]))
    else:
        out.append("无")
    out.append("")

    neg = df[df["risk_negative"]]
    out += [f"## 7 风险提示：负面情绪（{len(neg)} 条，建议运营跟进）", ""]
    if len(neg):
        out.append(_table(["id", "用户话术", "机器人回复", "是否 badcase"],
                          [[r.id, r.user_utterance, r.bot_reply, r.badcase_types or "否（处理得当）"]
                           for r in neg.itertuples()]))
    else:
        out.append("无")

    failed = df[df["eval_status"] != "ok"]
    if len(failed):
        out += ["", f"## 附：评测失败（{len(failed)} 条，未计入指标）", "", "、".join(failed["id"])]

    return "\n".join(out) + "\n"
