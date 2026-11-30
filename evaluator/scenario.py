"""场景配置的加载与校验。

一个场景 = 一个 YAML 文件，定义意图体系、易混淆边界和示例数据路径。
裁判提示词和 badcase 规则都从这里读取意图，不在代码里写死。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SCENARIO_DIR = ROOT / "scenarios"
POLARITIES = {"positive", "negative", "neutral"}


class ScenarioError(ValueError):
    """场景配置不合法。错误信息直接展示给用户，要写清楚哪里错了。"""


@dataclass
class Intent:
    name: str
    definition: str
    example: str
    polarity: str = "neutral"


@dataclass
class Scenario:
    name: str
    key: str
    version: int
    description: str
    intents: list[Intent]
    confusable_pairs: list[dict]
    high_priority: dict | None = None
    reply_guidelines: list[str] = field(default_factory=list)
    sample_data: str | None = None
    sample_results: str | None = None
    path: Path | None = field(default=None, repr=False)

    @property
    def intent_names(self) -> list[str]:
        return [i.name for i in self.intents]

    def polarity_of(self, intent: str) -> str | None:
        for i in self.intents:
            if i.name == intent:
                return i.polarity
        return None

    def is_high_priority(self, bot_intent: str, ref_intent: str) -> bool:
        """真实意图是正向、却被机器人识别成负向 → 高优先级。"""
        if not self.high_priority or bot_intent == ref_intent:
            return False
        return (
            self.polarity_of(ref_intent) == self.high_priority.get("from_polarity")
            and self.polarity_of(bot_intent) == self.high_priority.get("to_polarity")
        )

    def resolve(self, rel: str | None) -> Path | None:
        return ROOT / rel if rel else None


def validate(raw: dict, source: str = "配置") -> list[str]:
    """返回错误列表；空列表表示合法。"""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return [f"{source}：文件内容不是一个 YAML 映射"]

    for key in ("name", "key", "intents"):
        if not raw.get(key):
            errors.append(f"{source}：缺少必填字段 `{key}`")

    intents = raw.get("intents") or []
    if not isinstance(intents, list):
        return errors + [f"{source}：`intents` 必须是列表"]

    if intents and not 3 <= len(intents) <= 20:
        errors.append(f"{source}：意图数量为 {len(intents)}，应在 3–20 类之间")

    seen: set[str] = set()
    for idx, it in enumerate(intents, 1):
        if not isinstance(it, dict) or not it.get("name"):
            errors.append(f"{source}：第 {idx} 个意图缺少 `name`")
            continue
        name = it["name"]
        if name in seen:
            errors.append(f"{source}：意图「{name}」重名")
        seen.add(name)
        for key in ("definition", "example"):
            if not it.get(key):
                errors.append(f"{source}：意图「{name}」缺少 `{key}`")
        pol = it.get("polarity", "neutral")
        if pol not in POLARITIES:
            errors.append(f"{source}：意图「{name}」的 polarity「{pol}」不合法，应为 positive / negative / neutral")

    for idx, cp in enumerate(raw.get("confusable_pairs") or [], 1):
        pair = cp.get("pair") if isinstance(cp, dict) else None
        if not isinstance(pair, list) or len(pair) != 2:
            errors.append(f"{source}：第 {idx} 个易混淆对的 `pair` 必须是两个意图")
            continue
        for name in pair:
            if name not in seen:
                errors.append(f"{source}：易混淆对 {pair} 引用了不存在的意图「{name}」")
        if not cp.get("boundary"):
            errors.append(f"{source}：易混淆对 {pair} 缺少 `boundary`")

    rg = raw.get("reply_guidelines")
    if rg is not None and (not isinstance(rg, list) or not all(isinstance(x, str) and x.strip() for x in rg)):
        errors.append(f"{source}：`reply_guidelines` 必须是非空字符串组成的列表")

    hp = raw.get("high_priority")
    if hp:
        for key in ("from_polarity", "to_polarity"):
            if hp.get(key) not in POLARITIES:
                errors.append(f"{source}：high_priority.{key} 不合法")

    return errors


def load(path: str | Path) -> Scenario:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ScenarioError(f"{path.name}：YAML 格式错误：{e}") from e

    errors = validate(raw, path.name)
    if errors:
        raise ScenarioError("\n".join(errors))

    return Scenario(
        name=raw["name"],
        key=raw["key"],
        version=int(raw.get("version", 1)),
        description=raw.get("description", ""),
        intents=[Intent(**{k: it[k] for k in ("name", "definition", "example")},
                        polarity=it.get("polarity", "neutral")) for it in raw["intents"]],
        confusable_pairs=raw.get("confusable_pairs") or [],
        high_priority=raw.get("high_priority"),
        reply_guidelines=[x.strip() for x in raw.get("reply_guidelines") or []],
        sample_data=raw.get("sample_data"),
        sample_results=raw.get("sample_results"),
        path=path,
    )


def list_scenarios() -> dict[str, Path]:
    """{场景名: 文件路径}，用于侧边栏下拉框。

    配置有误的场景也列出来（显示为"文件名（配置有误）"），选中后页面展示具体错误，
    而不是悄悄消失、让用户不知道哪里错了。
    """
    out: dict[str, Path] = {}
    for p in sorted(SCENARIO_DIR.glob("*.yaml")):
        try:
            out[load(p).name] = p
        except ScenarioError:
            out[f"{p.name}（配置有误）"] = p
    return out
