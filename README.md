# llm-chat-evaluator 对话评测工具

> 导入对话机器人日志，大模型当裁判、规则做判定，几分钟拿到带归因的 badcase 评测报告。

**在线演示**：<https://llm-chat-evaluator.streamlit.app/> · 打开即是演示模式，无需 API Key

![总览与分布](docs/images/overview.png)

## 它解决什么问题

对话机器人（外呼、客服）上线后，效果靠 badcase 分析驱动迭代。常见做法是人工抽检：逐条看转写、核对意图标签、再归因。问题是**慢**（每条 1–2 分钟）、**筛选靠经验**、**归因口径不统一**（同一条失败对话，有人说是 ASR，有人说是模型）。

这个工具把这套人工流程产品化：

```mermaid
flowchart LR
    A[机器人对话日志<br/>用户话术 + 机器人意图<br/>+ 置信度 + 回复] --> B[大模型裁判<br/>只输出判断：真实意图、<br/>回复是否恰当、情绪、归因]
    B --> C[代码规则<br/>判定 badcase<br/>阈值可调]
    A --> C
    C --> D[评测报告<br/>总览 · 分布 · 明细<br/>裁判校准 · 自检 · 导出]
```

## 关键设计

1. **大模型只当裁判，不当被测对象**。被评测的是线上机器人日志里的意图、置信度和回复；DeepSeek 只判断"用户真实意图是什么、机器人回复得对不对"
2. **badcase 由透明的代码规则判定**。裁判只提供判断字段，是不是 badcase 由 [`rules.py`](evaluator/rules.py) 决定：意图识别错误 / 低置信度 / 回复不当。调阈值、切换模式只重算规则，**不重新调 API**
3. **badcase 与风险分开**。用户生气不等于机器人有错：负面情绪只做风险提示（口径：针对来电方的不满，即投诉 / 升级风险），不计入 badcase 率
4. **裁判先校准，再信它的结论**。用人工标注的金标准算裁判一致率和 Cohen's Kappa；检出率 / 精确率在**巡检模式**（隐藏人工标注、只用裁判意图作参考）下计算，因为那才是真实使用场景
5. **场景可配置**。意图体系、易混淆边界、话术合规要求、高优先级方向都写在 YAML 里，代码和提示词模板不写任何具体意图。内置催收外呼（主）和电商客服（副）两套

**人工复核**：工具标出的 badcase 可以逐条标「确认 / 误报」并写备注，报告统计人工确认后的真实 badcase 数和工具误报率（误报 ÷ 已复核）。不用数据库：复核记录可下载为 CSV，之后上传恢复。

更多截图：[明细（高优先级置顶、badcase 高亮）](docs/images/detail.png) · [裁判校准与自检](docs/images/calibration.png)

## 结果与提示词迭代

主示例是 50 条贷款催收外呼日志（正常 35 + 植入 badcase 15），模型 `deepseek-chat`、temperature 0。

| 版本 | 条数 | 改了什么 | 裁判一致率 | 检出率 | 精确率 |
|---|---|---|---|---|---|
| 模板 v1 · 场景 v1 | 10 | 基线 | 100% | 100% | 100% |
| 模板 v2 · 场景 v1 | 50 | ASR 归因改为站在**被测机器人**的视角（裁判自己能猜出错字原意，也算 ASR） | 96% | 100% | 94% |
| 模板 v2 · 场景 v2 | 50 | 补 2 条易混淆意图边界；定下情绪口径 | 98% | 100% | 94% |
| 模板 v3 · 场景 v2 | 50 | 情绪定义写明用途；去掉与评测集重合的例句（考题泄露） | 100% | 100% | 94% |
| **模板 v3 · 场景 v3** | 50 | 话术要求补例外：质疑身份时可提供有限信息核实 | **100%** | **100%** | **100%** |
| 模板 v3 · 电商 v1 | 20 | 换场景，模板和代码不改 | 100% | 100% | 100% |

验收目标：裁判一致率 ≥ 85%，巡检模式检出率、精确率 ≥ 80%。50 条全量评测约 10 秒。

几条经验（详见 [提示词迭代记录](docs/prompt_iterations.md)）：
- **裁判比被测机器人"聪明"**，会替它把 ASR 错字读对，所以归因定义要站在被测机器人的视角写
- 口径不清时，裁判和标注会在两个方向同时不一致，这时该先定口径，而不是改提示词去凑标注
- 每次只改一处（模板或配置），分开跑，才知道是哪处改动起了作用

**局限**：调提示词和评测用的是同一份 50 条数据，没有留出集，100% 有过拟合成分；示例数据是自己构造的，比真实日志干净；电商场景的数据和边界也由同一人编写，不算严格的外部检验。

## 快速开始

```bash
git clone https://github.com/shannon-ch/llm-chat-evaluator.git
cd llm-chat-evaluator
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

- **不填 API Key**：加载预存的评测结果（演示模式），报告、调阈值、切换巡检模式、导出都能用
- **实时评测**：在侧边栏填 DeepSeek API Key（只保存在当前会话），或复制 `.env.example` 为 `.env` 并填入 `DEEPSEEK_API_KEY`，然后点「运行评测」。结果按条缓存在 `.cache/`，重复运行不重复花钱
- **命令行调提示词**：`python scripts/run_judge.py --sample10`（10 条）/ `python scripts/run_judge.py`（全量），打印一致率、检出率、精确率和逐条出错原因
- **运行测试**：`pytest`（28 个，不调 API）

## 如何新增一个场景

不用改代码，三步：

1. **复制一份场景配置**：`cp scenarios/ecommerce.yaml scenarios/my_scene.yaml`，修改：
   - `name` / `key` / `description`：场景名称、英文标识、一句话说明
   - `intents`：意图列表（3–20 类），每类写 `definition`（定义）、`example`（例句）、`polarity`（positive / negative / neutral）。例句不要照搬评测数据，否则指标会虚高
   - `confusable_pairs`：容易混淆的意图对和判定边界。**这是裁判准不准的关键**，跑出不一致时优先补这里
   - `reply_guidelines`（可选）：场景的话术和合规要求，裁判判断"回复是否恰当"时参考
   - `high_priority`（可选）：哪种误判算高优先级，例如催收是"正向被判成负向"，电商是"负向被当成中性"
   - `version`：每次修改配置都加 1，缓存会自动失效
2. **准备日志 CSV**（格式见下），可以在页面上直接上传，或在 YAML 的 `sample_data` 里指定为示例数据
3. **运行**：刷新页面，在侧边栏选择新场景。配置写错时，下拉框里会显示"文件名（配置有误）"，选中后列出具体错误（如意图重名、边界引用了不存在的意图）

## 数据格式

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | 是 | 对话编号 |
| `user_utterance` | 是 | 用户话术（ASR 转写文本，可能有转写错误） |
| `bot_intent` | 是 | 机器人识别出的意图 |
| `bot_confidence` | 是 | 机器人 NLU 置信度（0–1） |
| `bot_reply` | 是 | 机器人回复 |
| `true_intent` | 否 | 人工标注意图；有则可做裁判校准 |
| `planted_type` / `planted_attribution` / `planted_risk` | 否 | 仅示例数据：植入的 badcase 类型、预期归因、预期风险，用于自检 |

编码支持 UTF-8 和 GBK。缺必填列、置信度不在 0–1、意图不在场景配置里时会给出提示。

## 项目结构

```
app.py                      Streamlit 页面（侧边栏 + 7 个报告区）
evaluator/
  scenario.py               场景配置加载与校验
  data_io.py                CSV 读取与校验
  judge.py                  裁判：拼提示词、调 DeepSeek（并发 5、JSON 模式、失败重试、按条缓存）
  rules.py                  badcase / 风险 / 归因规则（纯函数）
  metrics.py                指标：准确率、badcase 率、一致率、Kappa、检出率、精确率（纯函数）
  review.py                 人工复核：统计确认数与误报率、复核记录 CSV 保存 / 恢复（纯函数）
  report.py                 Markdown 报告导出（纯函数）
prompts/judge_template_v*.md 裁判提示词模板（通用，场景内容由 YAML 填入）
scenarios/                  场景配置：debt_collection.yaml、ecommerce.yaml
data/                       示例数据与预存的评测结果
scripts/run_judge.py        命令行评测与逐条分析
docs/                       PRD、提示词迭代记录、截图
tests/                      单元测试
```

## 不做什么

为了四晚交付一个完整闭环，明确不做：多轮对话（以一问一答为评测单位）、语音（只看 ASR 转写文本）、标注平台、登录和数据库、场景配置的可视化编辑器。

## 背景

问题和方法来自作者的真实工作：外呼机器人每周按规则筛 badcase、用"输入—理解—输出"三步排查法归因到 ASR / NLP / 话术；标注员先过金标准测试再上岗。这个工具把这两套人工流程做成了一个可以跑起来的产品。完整需求见 [PRD](docs/PRD.md)。
