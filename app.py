"""llm-chat-evaluator · Streamlit 入口。

数据预览 → 大模型裁判（实时评测 / 演示结果）→ 报告区（总览、分布、明细、校准、自检）→ Markdown 导出。
运行：streamlit run app.py
"""
from __future__ import annotations

import hashlib
from datetime import date
import os

import streamlit as st
from dotenv import load_dotenv

import altair as alt
import pandas as pd

from evaluator import data_io, judge, metrics, report, review, rules, scenario

load_dotenv()
st.set_page_config(page_title="llm-chat-evaluator 对话评测工具", page_icon="🔎", layout="wide")


def default_api_key() -> str:
    try:
        if "DEEPSEEK_API_KEY" in st.secrets:
            return st.secrets["DEEPSEEK_API_KEY"]
    except Exception:  # 没有 secrets.toml 时会抛异常
        pass
    return os.getenv("DEEPSEEK_API_KEY", "")


def data_signature(df) -> str:
    cols = df[["id", "user_utterance", "bot_intent", "bot_reply"]]
    return hashlib.sha256(cols.to_csv(index=False).encode("utf-8")).hexdigest()[:16]


st.title("llm-chat-evaluator 对话评测工具")
st.caption("导入机器人对话日志 → 大模型裁判 + 规则自动筛出 badcase 并归因 → 生成评测报告")

# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.header("评测设置")

    options = scenario.list_scenarios()
    if not options:
        st.error("scenarios/ 目录下没有可用的场景配置")
        st.stop()
    sc_name = st.selectbox("场景", list(options))
    try:
        sc = scenario.load(options[sc_name])
    except scenario.ScenarioError as e:
        st.error(f"场景配置有误：\n\n{e}")
        st.stop()

    source = st.radio("数据来源", ["示例数据", "上传 CSV"], horizontal=True)
    uploaded = None
    if source == "上传 CSV":
        uploaded = st.file_uploader("上传对话日志", type=["csv"])

    hide_truth = st.toggle("隐藏真实标注（模拟巡检模式）", value=False,
                           help="打开后即使数据带 true_intent，也只用裁判意图作为参考，模拟真实日常巡检")
    threshold = st.slider("低置信度阈值", 0.0, 1.0, 0.6, 0.05,
                          help="bot_confidence 低于该值记为低置信度 badcase；调整只重算规则，不重新调用 API")

    st.divider()
    key_input = st.text_input("DeepSeek API Key", type="password",
                              help="只保存在当前会话中，不会写入磁盘。也可以在 .env 中设置 DEEPSEEK_API_KEY")
    api_key = key_input or default_api_key()
    run_clicked = st.button("运行评测", type="primary", disabled=not api_key,
                            help=None if api_key else "填写 API Key 后可实时评测；未填写时展示预存的演示结果")

# ---------------- 载入数据 ----------------
logs, warnings = None, []
try:
    if source == "示例数据":
        path = sc.resolve(sc.sample_data)
        if not path or not path.exists():
            st.info(f"场景「{sc.name}」没有配置示例数据，请上传 CSV。")
        else:
            logs, warnings = data_io.load_logs(path, sc)
    elif uploaded is not None:
        logs, warnings = data_io.load_logs(uploaded.getvalue(), sc)
except data_io.DataError as e:
    st.error(f"数据校验未通过：{e}")

with st.expander(f"场景：{sc.name}（{len(sc.intents)} 类意图）", expanded=False):
    st.write(sc.description)
    st.dataframe(
        [{"意图": i.name, "定义": i.definition, "示例": i.example, "极性": i.polarity} for i in sc.intents],
        hide_index=True, width="stretch",
    )

if logs is None:
    st.stop()

for w in warnings:
    st.warning(w)

# ---------------- 裁判结果：实时评测 > 演示结果 ----------------
sig = data_signature(logs)
state_key = f"judge::{sc.key}::{sig}"

if run_clicked:
    bar = st.progress(0.0, text="裁判评测中…")

    def on_progress(done: int, total: int) -> None:
        bar.progress(done / total if total else 1.0, text=f"裁判评测中… {done}/{total}")

    try:
        results, meta = judge.run(logs, sc, api_key, progress=on_progress)
    except Exception as e:  # noqa: BLE001
        bar.empty()
        st.error(f"评测没有完成：{e}")
    else:
        bar.empty()
        st.session_state[state_key] = {"results": results, "meta": meta, "mode": "实时评测"}
        msg = f"评测完成：成功 {meta['ok']} 条，失败 {meta['failed']} 条，其中 {meta['cached']} 条来自缓存"
        (st.warning if meta["failed"] else st.success)(msg + ("。失败的条目再次点击「运行评测」会重试。" if meta["failed"] else ""))

judged = st.session_state.get(state_key)
if judged is None and source == "示例数据":
    demo = sc.resolve(sc.sample_results)
    if demo and demo.exists():
        results, meta = judge.load_results(demo)
        judged = {"results": results, "meta": meta, "mode": "演示结果"}

if judged:
    st.caption(f"当前模式：**{judged['mode']}** · 提示词版本 {judged['meta'].get('prompt_version', '—')}"
               f" · 模型 {judged['meta'].get('model', '—')}")

# ---------------- 区 1 数据预览 ----------------
st.subheader("1 · 数据预览")
c1, c2, c3 = st.columns(3)
c1.metric("对话总数", len(logs))
c2.metric("带人工标注", f"{(logs['true_intent'] != '').sum()} 条")
c3.metric("数据类型", "示例数据" if data_io.is_sample(logs) else "业务数据")

preview_cols = ["id", "user_utterance", "bot_intent", "bot_confidence", "bot_reply", "true_intent"]
st.dataframe(logs[preview_cols].head(5), hide_index=True, width="stretch")

if not judged:
    st.info("填写 DeepSeek API Key 后点击「运行评测」，调用大模型裁判。")
    st.stop()

# ---------------- 打标与指标：调阈值、切换隐藏标注只重算这里，不调 API ----------------
df = rules.apply_rules(logs, judged["results"], sc, threshold, use_true_intent=not hide_truth)
m = metrics.compute(df)
# 自检以巡检模式为准（PRD 第 8 节），与当前是否隐藏标注无关
patrol = metrics.compute(rules.apply_rules(logs, judged["results"], sc, threshold, use_true_intent=False))
pct = report.pct

theme = getattr(getattr(st.context, "theme", None), "type", None) or "light"
BAR = "#3987e5" if theme == "dark" else "#2a78d6"     # 单系列：分类色板第 1 位
INK = "#c3c2b7" if theme == "dark" else "#52514e"     # 数值标签用文字色，不用系列色


def bar_chart(counts: dict[str, int], label: str) -> None:
    """单系列横向条形图：一种颜色、末端直接标数值、悬停提示，不需要图例。"""
    data = pd.DataFrame({label: list(counts), "条数": list(counts.values())})
    if data["条数"].sum() == 0:
        st.caption("无")
        return
    base = alt.Chart(data).encode(
        y=alt.Y(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
        x=alt.X("条数:Q", title=None, axis=alt.Axis(tickMinStep=1, format="d", gridOpacity=0.35, domain=False)),
        tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip("条数:Q")],
    )
    bars = base.mark_bar(color=BAR, cornerRadiusEnd=4, size=16)
    text = base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(text="条数:Q")
    st.altair_chart((bars + text).properties(height=32 * len(data) + 16), width="stretch")


# ---------------- 区 2 总览 ----------------
st.subheader("2 · 总览")
ref = "、".join(m["ref_sources"])
r1 = st.columns(3)
r1[0].metric("对话总数", m["total"])
r1[1].metric(f"机器人意图准确率（参考：{ref}）", pct(m["accuracy"]))
r1[2].metric(f"Badcase（占 {pct(m['badcase_rate'])}）", f"{m['badcase']} 条")
r2 = st.columns(3)
r2[0].metric("高优先级 badcase", f"{m['high_priority']} 条",
             help="正向意图（如承诺还款）被误判为负向意图，会直接造成损失，明细中置顶")
r2[1].metric("负面情绪（风险提示）", f"{m['negative']} 条",
             help="用户有针对来电方的不满，建议运营跟进；不计入 badcase 率")
r2[2].metric("评测失败", f"{m['failed']} 条", help="未计入任何指标的分母；再次点击「运行评测」会重试")
if hide_truth:
    st.caption("当前为巡检模式：参考意图来自裁判，人工标注只用于下方的裁判校准和自检。")

# ---------------- 区 3 分布 ----------------
st.subheader("3 · 分布")
d1, d2, d3 = st.columns(3)
with d1:
    st.markdown("**Badcase 类型**")
    st.caption("可多命中，合计可能大于 badcase 数")
    bar_chart(m["by_type"], "类型")
with d2:
    st.markdown("**归因维度**")
    st.caption("三步排查法：ASR 转写 → NLP 理解 → 话术回复")
    bar_chart(m["attribution"], "归因")
with d3:
    st.markdown("**意图混淆 Top 5**")
    st.caption("参考意图 → 机器人意图")
    bar_chart(dict(m["confusion_top"]), "混淆")

# ---------------- 区 4 明细 ----------------
st.subheader("4 · 明细")
f1, f2, f3 = st.columns([2, 2, 3])
types = f1.multiselect("Badcase 类型", rules.BADCASE_TYPES, placeholder="全部")
attrs = f2.multiselect("归因", rules.PROBLEM_ATTRIBUTIONS, placeholder="全部")
with f3:
    st.write("")
    o1, o2, o3 = st.columns(3)
    only_bad = o1.checkbox("只看 badcase", value=True)
    only_hp = o2.checkbox("只看高优先级")
    only_neg = o3.checkbox("只看负面情绪")

view = report.sort_for_review(df)
if only_bad:
    view = view[view["is_badcase"]]
if only_hp:
    view = view[view["high_priority"]]
if only_neg:
    view = view[view["risk_negative"]]
if types:
    cols = [metrics.TYPE_COL[t] for t in types]
    view = view[view[cols].any(axis=1)]
if attrs:
    view = view[view["final_attribution"].isin(attrs)]

table = pd.DataFrame({
    "id": view["id"],
    "优先级": view["high_priority"].map({True: "▲ 高", False: ""}),
    "用户话术": view["user_utterance"],
    "机器人意图": view["bot_intent"],
    "参考意图": view["ref_intent"],
    "置信度": view["bot_confidence"],
    "badcase 类型": view["badcase_types"],
    "归因": view["final_attribution"] + view["attribution_by_rule"].map({True: "（规则补充）", False: ""}),
    "情绪": view["emotion"],
    "裁判依据": view["reason"],
    "机器人回复": view["bot_reply"],
    "状态": view["eval_status"].map({"ok": "", "failed": "评测失败"}),
})
is_bad = view["is_badcase"].tolist()


def highlight(row):
    # 半透明底色，浅色和深色主题下都能看清文字
    return ["background-color: rgba(235, 104, 52, 0.14)" if is_bad[row.name] else ""] * len(row)


st.caption(f"共 {len(table)} 条 · 高优先级置顶 · badcase 行高亮")
st.dataframe(table.reset_index(drop=True).style.apply(highlight, axis=1), hide_index=True, width="stretch",
             column_config={"置信度": st.column_config.NumberColumn(format="%.2f")})

# ---------------- 区 5 人工复核（F7） ----------------
st.subheader("5 · 人工复核")
review_key = f"review::{sc.key}::{sig}"
reviews: dict = st.session_state.setdefault(review_key, {})
ver_key = review_key + "::ver"
st.session_state.setdefault(ver_key, 0)
if msg := st.session_state.pop(review_key + "::msg", None):
    st.success(msg)

bad_view = report.sort_for_review(df[df["is_badcase"]])
if bad_view.empty:
    st.caption("当前没有 badcase 需要复核。")
else:
    st.caption("逐条确认工具标出的 badcase 是否真的有问题，统计人工确认后的真实 badcase 数和工具误报率。"
               "复核记录只保存在当前会话中，刷新页面会丢失，请用下方的「保存 / 恢复」下载备份。")
    ids = bad_view["id"].tolist()
    base = pd.DataFrame({
        "id": ids,
        "优先级": bad_view["high_priority"].map({True: "▲ 高", False: ""}).tolist(),
        "用户话术": bad_view["user_utterance"].tolist(),
        "机器人意图 → 参考意图": [b if b == r else f"{b} → {r}"
                            for b, r in zip(bad_view["bot_intent"], bad_view["ref_intent"])],
        "类型": bad_view["badcase_types"].tolist(),
        "归因": bad_view["final_attribution"].tolist(),
        "裁判依据": bad_view["reason"].tolist(),
        "复核结论": [review.verdict_of(reviews, i) for i in ids],
        "复核备注": [(reviews.get(i) or {}).get("note", "") for i in ids],
    })
    # badcase 集合或恢复的记录变了，就换一个 key，避免编辑器沿用旧的行级修改
    editor_key = "editor::{}::{}::{}".format(
        review_key, st.session_state[ver_key], hashlib.md5(",".join(ids).encode()).hexdigest()[:8])
    edited = st.data_editor(
        base, key=editor_key, hide_index=True, width="stretch",
        # 可编辑的两列放在前面，不被长文本挤出屏幕
        column_order=["id", "优先级", "复核结论", "复核备注", "用户话术", "机器人意图 → 参考意图", "类型", "归因", "裁判依据"],
        disabled=[c for c in base.columns if c not in ("复核结论", "复核备注")],
        column_config={
            "复核结论": st.column_config.SelectboxColumn(options=review.VERDICTS, required=True, width="small"),
            "复核备注": st.column_config.TextColumn(width="medium", help="例如误报原因"),
        },
    )
    for i, v, note in edited[["id", "复核结论", "复核备注"]].itertuples(index=False):
        note = (note or "").strip()
        if v == review.PENDING and not note:
            reviews.pop(i, None)
        else:
            reviews[i] = {"verdict": v, "note": note}

    rs = review.summarize(df, reviews)
    c = st.columns(4)
    c[0].metric(f"已复核（共 {rs['badcase']} 条）", f"{rs['reviewed']} 条")
    c[1].metric("人工确认的真实 badcase", f"{rs['confirmed']} 条")
    c[2].metric("误报", f"{rs['false_positive']} 条")
    c[3].metric("工具误报率", pct(rs["fp_rate"]), help="误报 ÷ 已复核；未复核的条目不进分母")
    if rs["inactive"]:
        st.caption(f"另有 {len(rs['inactive'])} 条复核过、但在当前阈值 / 模式下已不是 badcase，未计入统计："
                   + "、".join(rs["inactive"]))

with st.expander("保存 / 恢复复核记录"):
    st.download_button("下载复核记录（CSV）", review.to_csv(reviews),
                       file_name=f"review_{sc.key}_{date.today().isoformat()}.csv", mime="text/csv",
                       disabled=not reviews)
    up = st.file_uploader("上传之前下载的复核记录", type=["csv"], key=f"upload::{review_key}")
    if up is not None and st.session_state.get(review_key + "::applied") != up.file_id:
        try:
            loaded, warns = review.from_csv(up.getvalue(), set(logs["id"]))
        except review.ReviewError as e:
            st.error(f"复核记录未恢复：{e}")
        else:
            reviews.update(loaded)
            st.session_state[review_key + "::applied"] = up.file_id
            st.session_state[ver_key] += 1
            st.session_state[review_key + "::msg"] = (
                f"已恢复 {len(loaded)} 条复核记录（同一 id 以上传的为准）" + ("。" + "；".join(warns) if warns else ""))
            st.rerun()

# ---------------- 区 6 裁判校准 & 自检 ----------------
j, s = m["judge"], patrol["self_check"]
if j or s:
    st.subheader("6 · 裁判校准 & 自检")
if j:
    st.markdown("**裁判校准**：先用人工标注检验裁判，裁判可信了才信它的结论")
    c = st.columns(3)
    c[0].metric("裁判一致率", pct(j["agreement"]), help="裁判意图与人工标注一致的比例，目标 ≥ 85%")
    c[1].metric("Cohen's Kappa", "—" if j["kappa"] is None else f"{j['kappa']:.2f}", help="扣除偶然一致后的一致程度")
    c[2].metric("不一致", f"{len(j['disagreements'])} 条")
    if j["agreement"] < report.AGREEMENT_TARGET:
        st.warning(f"裁判一致率低于 {report.AGREEMENT_TARGET:.0%}，裁判结论仅供参考。")
    if j["disagreements"]:
        dis = df[df["id"].isin(j["disagreements"])]
        st.dataframe(dis[["id", "user_utterance", "true_intent", "judge_intent", "reason"]].rename(columns={
            "user_utterance": "用户话术", "true_intent": "人工标注", "judge_intent": "裁判意图", "reason": "裁判依据"}),
            hide_index=True, width="stretch")
if s:
    a, rk, nn = s["attribution"], s["risk"], s["negative_normal"]
    st.markdown("**自检**（示例数据带植入标记；按巡检模式计算，即隐藏人工标注、只用裁判意图作参考）")
    c = st.columns(4)
    c[0].metric(f"检出率（{s['detected']}/{s['planted']}）", pct(s["recall"]))
    c[1].metric(f"精确率（{s['detected']}/{s['flagged']}）", pct(s["precision"]))
    c[2].metric(f"归因与预期一致（{a['match']}/{a['n']}）", pct(a["rate"]))
    c[3].metric("负面情绪识别" + (f"（多标 {len(rk['extra'])}）" if rk["extra"] else ""), f"{rk['hit']}/{rk['labeled']}")
    by_id = df.set_index("id")["user_utterance"]
    for title, ids in [("漏检", s["missed"]), ("误报", s["false_positives"]), ("归因不一致", a["mismatches"])]:
        if ids:
            st.markdown(f"- {title}：" + "；".join(f"{i}「{by_id[i]}」" for i in ids))
    ok_txt = "均未" if not nn["badcase"] else f"有 {len(nn['badcase'])} 条"
    st.caption(f"{nn['n']} 条「用户负面但机器人处理得当」的正常对话{ok_txt}被标为 badcase。")

# ---------------- 区 7 导出 ----------------
st.subheader("7 · 导出")
md = report.build_markdown(sc, df, m, patrol, mode=judged["mode"], meta=judged["meta"],
                           threshold=threshold, hide_truth=hide_truth, reviews=reviews)
st.download_button("下载 Markdown 报告", md.encode("utf-8"), file_name=report.filename(sc),
                   mime="text/markdown", type="primary")
st.caption("报告按当前的阈值、模式和复核结果生成：总览、分布、裁判校准、自检、人工复核、badcase 明细、风险提示。")
with st.expander("预览报告"):
    st.markdown(md)
