# llm-chat-evaluator 对话评测工具

> 导入对话机器人日志，大模型当裁判、规则做判定，几分钟拿到带归因的 badcase 评测报告。

🚧 开发中（第 1 晚 / 共 4 晚）。在线演示、截图和评测结果会在完成后补上。

## 它解决什么问题

对话机器人上线后，团队通常靠人工逐条看对话来找 badcase、做归因：慢、靠经验、口径不统一。本工具把这套流程产品化：

1. **大模型只当裁判**：被评测的是线上机器人（它识别的意图、置信度、回复），不是大模型自己
2. **规则做判定**：是不是 badcase 由透明的代码规则决定，可复算、可调阈值
3. **裁判先校准**：用人工标注的金标准测裁判一致率，达标了才信它的结论
4. **场景可配置**：意图体系和易混淆边界写在 YAML 里，换配置即可评测其他业务

## 快速开始

```bash
git clone https://github.com/shannon-ch/llm-chat-evaluator.git
cd llm-chat-evaluator
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

运行测试：`pytest`

## 数据格式

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | 是 | 对话编号 |
| `user_utterance` | 是 | 用户话术（ASR 转写文本） |
| `bot_intent` | 是 | 机器人识别出的意图 |
| `bot_confidence` | 是 | 机器人 NLU 置信度（0–1） |
| `bot_reply` | 是 | 机器人回复 |
| `true_intent` | 否 | 人工标注意图，有则可校准裁判 |

示例数据：`data/debt_collection_50.csv`（贷款催收外呼，50 条，含 15 条植入 badcase）。

## 项目结构

```
app.py                 Streamlit 页面
evaluator/
  scenario.py          场景配置加载与校验
  data_io.py           CSV 读取与校验
  rules.py             badcase / 风险标记规则
  metrics.py           指标计算
scenarios/             场景配置（YAML）
data/                  示例数据
tests/                 单元测试
```
