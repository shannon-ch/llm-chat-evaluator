"""llm-chat-evaluator · Streamlit 入口。

第 1 晚：场景选择 + 数据载入 / 校验 / 预览。评测、报告、导出在后续几晚接入。
运行：streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from evaluator import data_io, scenario

st.set_page_config(page_title="llm-chat-evaluator 对话评测工具", page_icon="🔎", layout="wide")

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

    st.button("运行评测", type="primary", disabled=True, help="第 2 晚接入 DeepSeek 裁判")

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

# ---------------- 区 1 数据预览 ----------------
st.subheader("1 · 数据预览")
c1, c2, c3 = st.columns(3)
c1.metric("对话总数", len(logs))
c2.metric("带人工标注", f"{(logs['true_intent'] != '').sum()} 条")
c3.metric("数据类型", "示例数据（可自检）" if data_io.is_sample(logs) else "业务数据")

preview_cols = ["id", "user_utterance", "bot_intent", "bot_confidence", "bot_reply", "true_intent"]
st.dataframe(logs[preview_cols].head(5), hide_index=True, width="stretch")

st.info("下一步：点击「运行评测」调用大模型裁判（第 2 晚接入）。")
