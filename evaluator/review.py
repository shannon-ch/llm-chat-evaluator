"""F7 人工复核：对工具标出的 badcase 逐条确认或标为误报（纯函数）。

复核记录 = {id: {"verdict": "确认" | "误报" | "未复核", "note": str}}。
不落数据库（PRD 第 9 节）：页面上保存在会话里，可下载为 CSV、再上传恢复。
统计只看"当前被判为 badcase"的条目：调阈值后不再是 badcase 的条目，复核记录保留但不计入。
"""
from __future__ import annotations

import io

import pandas as pd

PENDING, CONFIRMED, FALSE_POSITIVE = "未复核", "确认", "误报"
VERDICTS = [PENDING, CONFIRMED, FALSE_POSITIVE]
CSV_COLUMNS = ["id", "复核结论", "复核备注"]


class ReviewError(ValueError):
    """复核记录文件不合法，错误信息直接展示给用户。"""


def verdict_of(reviews: dict, i: str) -> str:
    return (reviews.get(i) or {}).get("verdict", PENDING)


def summarize(df: pd.DataFrame, reviews: dict) -> dict:
    """df 为 rules.apply_rules 的输出。误报率 = 误报 ÷ 已复核（未复核不进分母）。"""
    ids = df.loc[df["is_badcase"], "id"].tolist()
    verdicts = [verdict_of(reviews, i) for i in ids]
    confirmed = [i for i, v in zip(ids, verdicts) if v == CONFIRMED]
    fps = [i for i, v in zip(ids, verdicts) if v == FALSE_POSITIVE]
    reviewed = len(confirmed) + len(fps)
    return {
        "badcase": len(ids),
        "reviewed": reviewed,
        "pending": len(ids) - reviewed,
        "confirmed": len(confirmed),
        "false_positive": len(fps),
        "fp_rate": len(fps) / reviewed if reviewed else None,
        "false_positive_ids": fps,
        # 复核过、但在当前阈值 / 模式下已不是 badcase 的条目
        "inactive": sorted(i for i, r in reviews.items() if r.get("verdict", PENDING) != PENDING and i not in ids),
    }


def to_csv(reviews: dict) -> bytes:
    rows = [[i, r.get("verdict", PENDING), r.get("note", "")] for i, r in sorted(reviews.items())
            if r.get("verdict", PENDING) != PENDING or r.get("note")]
    return pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(index=False).encode("utf-8-sig")


def from_csv(raw: bytes, known_ids: set[str]) -> tuple[dict, list[str]]:
    """解析上传的复核记录，返回 (记录, 警告)。格式不对时抛 ReviewError。"""
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as e:
        raise ReviewError(f"无法读取复核记录：{e}") from e
    missing = [c for c in CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ReviewError(f"复核记录缺少列：{', '.join(missing)}（应为 {', '.join(CSV_COLUMNS)}）")
    bad = df.loc[~df["复核结论"].isin(VERDICTS), "id"].tolist()
    if bad:
        raise ReviewError(f"以下条目的复核结论不合法（应为 {' / '.join(VERDICTS)}）：{', '.join(bad[:10])}")

    unknown = sorted(set(df["id"]) - known_ids)
    warnings = [f"以下 id 不在当前数据中，已忽略：{', '.join(unknown[:10])}"] if unknown else []
    out = {r.id: {"verdict": r.复核结论, "note": r.复核备注} for r in df.itertuples() if r.id in known_ids}
    return out, warnings
