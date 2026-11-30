"""读取并校验对话日志 CSV。"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .scenario import Scenario

REQUIRED = ["id", "user_utterance", "bot_intent", "bot_confidence", "bot_reply"]
OPTIONAL = ["true_intent", "planted_type", "planted_attribution", "planted_risk", "note"]


class DataError(ValueError):
    """数据不合法，错误信息直接展示给用户。"""


def _read_bytes(raw: bytes) -> pd.DataFrame:
    if not raw.strip():
        raise DataError("文件是空的")
    for enc in ("utf-8-sig", "gbk"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise DataError("无法识别文件编码，请另存为 UTF-8 编码的 CSV")
    try:
        return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except pd.errors.ParserError as e:
        raise DataError(f"CSV 格式错误：{e}") from e


def load_logs(source: str | Path | bytes, scenario: Scenario) -> tuple[pd.DataFrame, list[str]]:
    """返回 (数据, 警告列表)。不合法时抛 DataError。"""
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    df = _read_bytes(raw)
    df.columns = [c.strip() for c in df.columns]

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataError(f"缺少必填列：{', '.join(missing)}（必填列为 {', '.join(REQUIRED)}）")
    if df.empty:
        raise DataError("文件只有表头，没有数据")

    for c in OPTIONAL:
        if c not in df.columns:
            df[c] = ""
    df = df[REQUIRED + OPTIONAL + [c for c in df.columns if c not in REQUIRED + OPTIONAL]]
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()

    if df["id"].duplicated().any():
        dup = df.loc[df["id"].duplicated(), "id"].tolist()[:5]
        raise DataError(f"id 重复：{', '.join(dup)}")

    empty = df[(df["user_utterance"] == "") | (df["bot_intent"] == "")]["id"].tolist()
    if empty:
        raise DataError(f"以下对话的 user_utterance 或 bot_intent 为空：{', '.join(empty[:10])}")

    conf = pd.to_numeric(df["bot_confidence"], errors="coerce")
    bad = df.loc[conf.isna() | (conf < 0) | (conf > 1), "id"].tolist()
    if bad:
        raise DataError(f"以下对话的 bot_confidence 不是 0–1 之间的数字：{', '.join(bad[:10])}")
    df["bot_confidence"] = conf

    warnings: list[str] = []
    known = set(scenario.intent_names)
    for col in ("bot_intent", "true_intent"):
        unknown = sorted(set(df[col]) - known - {""})
        if unknown:
            warnings.append(f"{col} 中有场景「{scenario.name}」未定义的意图：{'、'.join(unknown)}")
    return df, warnings


def has_true_intent(df: pd.DataFrame) -> bool:
    return bool((df["true_intent"] != "").any())


def is_sample(df: pd.DataFrame) -> bool:
    """带植入标记的示例数据才能做自检。"""
    return bool((df["planted_type"] != "").any())
