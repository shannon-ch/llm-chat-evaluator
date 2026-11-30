"""llm-chat-evaluator · Streamlit 入口。

第 2 晚：接入大模型裁判（实时评测 + 演示模式）。完整报告区在第 3 晚接入。
运行：streamlit run app.py
"""
from __future__ import annotations

import hashlib
import os

import streamlit as st
from dotenv import load_dotenv

from evaluator import data_io, judge, metrics, rules, scenario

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

# ---------------- 区 2 评测结果（初版，第 3 晚扩展为完整报告） ----------------
df = rules.apply_rules(logs, judged["results"], sc, threshold, use_true_intent=not hide_truth)
m = metrics.compute(df)


def pct(x):
    return "—" if x is None else f"{x:.0%}"


st.subheader("2 · 评测结果")
k = st.columns(5)
k[0].metric("成功评测", f"{m['evaluated']} / {m['total']}")
k[1].metric(f"机器人意图准确率（参考：{'、'.join(m['ref_sources'])}）", pct(m["accuracy"]))
k[2].metric("Badcase", f"{m['badcase']} 条", pct(m["badcase_rate"]), delta_color="off")
k[3].metric("负面情绪（风险提示）", f"{m['negative']} 条")
if m["judge"]:
    k[4].metric("裁判一致率", pct(m["judge"]["agreement"]))
if m["self_check"]:
    s = m["self_check"]
    st.caption(f"自检：植入 badcase 检出率 {pct(s['recall'])}（{s['detected']}/{s['planted']}），"
               f"精确率 {pct(s['precision'])}（{s['detected']}/{s['flagged']}）")

show = df[["id", "user_utterance", "bot_intent", "ref_intent", "bot_confidence", "badcase_types",
           "attribution", "emotion", "reason", "eval_status"]].rename(columns={
    "user_utterance": "用户话术", "bot_intent": "机器人意图", "ref_intent": "参考意图", "bot_confidence": "置信度",
    "badcase_types": "badcase 类型", "attribution": "归因", "emotion": "情绪", "reason": "裁判依据",
    "eval_status": "状态"})
st.dataframe(show, hide_index=True, width="stretch")
