"""大模型裁判：拼提示词、调 DeepSeek、并发、重试、缓存。

裁判只输出判断字段（judge_intent / reply_ok / emotion / attribution / reason），
是不是 badcase 由 rules.py 决定。所以调阈值、切换隐藏标注都不需要重新调用这里。

缓存按"每条对话"存：key = 提示词全文 + 模型 + 这条对话的内容。
- 模板或场景配置任一改动 → 提示词全文变了 → 全部重判
- 只改了数据里的某几行 → 只重判这几行
- 先跑 10 条调提示词，再跑全量时，这 10 条直接复用
- 评测失败的不缓存，下次运行自动重试
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from .rules import ATTRIBUTIONS
from .scenario import ROOT, Scenario

PROMPT_DIR = ROOT / "prompts"
CACHE_DIR = ROOT / ".cache"
DEFAULT_TEMPLATE = "judge_template_v3.md"
DEFAULT_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
CONCURRENCY = 5
MAX_ATTEMPTS = 2  # 首次 + 失败重试 1 次
EMOTIONS = ["正向", "中性", "负面"]
TRUE_WORDS = {"true", "是", "恰当", "yes"}
FALSE_WORDS = {"false", "否", "不恰当", "no"}


class JudgeOutputError(ValueError):
    """裁判输出不合法（不是 JSON、缺字段、取值不在允许范围内）。"""


# ---------------- 提示词 ----------------

def template_version(template: str = DEFAULT_TEMPLATE) -> str:
    """judge_template_v1.md → v1"""
    return Path(template).stem.rsplit("_", 1)[-1]


def render_system_prompt(scenario: Scenario, template: str = DEFAULT_TEMPLATE) -> str:
    """通用模板 + 场景配置 → 裁判的 system prompt。"""
    text = (PROMPT_DIR / template).read_text(encoding="utf-8")
    intents = "\n".join(
        f"- **{i.name}**：{i.definition}。例：\"{i.example}\"" for i in scenario.intents
    )
    pairs = "\n".join(
        f"- **{cp['pair'][0]} vs {cp['pair'][1]}**：{cp['boundary']}" for cp in scenario.confusable_pairs
    ) or "（本场景未配置易混淆意图对）"
    guidelines = "\n".join(f"- {g}" for g in scenario.reply_guidelines) or "（本场景未配置额外的话术要求）"
    fills = {
        "scenario_name": scenario.name,
        "scenario_description": scenario.description or scenario.name,
        "intents": intents,
        "confusable_pairs": pairs,
        "reply_guidelines": guidelines,
        "intent_names": " / ".join(scenario.intent_names),
    }
    for k, v in fills.items():
        text = text.replace("{{" + k + "}}", v)
    if "{{" in text:
        raise ValueError(f"提示词模板 {template} 中有未填充的占位符")
    return text


def render_user_message(row: dict) -> str:
    """单条对话。不给裁判看 bot_confidence：低置信度由规则判定，避免裁判被分数带偏。"""
    return (
        f"用户话术：{row['user_utterance']}\n"
        f"机器人识别的意图：{row['bot_intent']}\n"
        f"机器人回复：{row['bot_reply']}\n\n"
        "请按判断步骤评估，只输出 JSON。"
    )


def prompt_version(scenario: Scenario, template: str = DEFAULT_TEMPLATE) -> str:
    """给人看的版本号：模板版本 + 场景配置版本，如 tpl-v1+debt_collection@v1"""
    return f"tpl-{template_version(template)}+{scenario.key}@v{scenario.version}"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------- 输出解析 ----------------

def _to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in TRUE_WORDS:
        return True
    if s in FALSE_WORDS:
        return False
    raise JudgeOutputError(f"reply_ok 不是布尔值：{v!r}")


def parse_judgment(text: str, intent_names: list[str]) -> dict:
    """解析并校验裁判输出；不合法时抛 JudgeOutputError（会触发重试）。"""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError) as e:
        raise JudgeOutputError(f"输出不是合法 JSON：{str(text)[:80]}") from e
    if not isinstance(data, dict):
        raise JudgeOutputError("输出不是 JSON 对象")

    missing = [k for k in ("judge_intent", "reply_ok", "emotion", "attribution", "reason") if k not in data]
    if missing:
        raise JudgeOutputError(f"缺少字段：{', '.join(missing)}")

    intent = str(data["judge_intent"]).strip()
    if intent not in intent_names:
        raise JudgeOutputError(f"judge_intent「{intent}」不在场景意图列表中")
    emotion = str(data["emotion"]).strip()
    if emotion not in EMOTIONS:
        raise JudgeOutputError(f"emotion「{emotion}」不合法，应为 {' / '.join(EMOTIONS)}")
    attribution = str(data["attribution"]).strip().replace(" ", "")
    if attribution not in ATTRIBUTIONS:
        raise JudgeOutputError(f"attribution「{attribution}」不合法，应为 {' / '.join(ATTRIBUTIONS)}")

    return {
        "judge_intent": intent,
        "reply_ok": _to_bool(data["reply_ok"]),
        "emotion": emotion,
        "attribution": attribution,
        "reason": str(data["reason"]).strip(),
    }


# ---------------- 调用 ----------------

def make_client(api_key: str):
    from openai import OpenAI

    # max_retries 处理网络抖动 / 限流；内容不合法的重试在 judge_one 里
    return OpenAI(api_key=api_key, base_url=BASE_URL, timeout=60, max_retries=2)


def judge_one(client, system_prompt: str, row: dict, intent_names: list[str], model: str = DEFAULT_MODEL) -> dict:
    """评测一条对话。最多尝试 MAX_ATTEMPTS 次，仍失败返回 status=failed，不抛异常。"""
    last_error = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": render_user_message(row)},
                ],
            )
            result = parse_judgment(resp.choices[0].message.content, intent_names)
            usage = getattr(resp, "usage", None)
            result.update(
                status="ok",
                attempts=attempt,
                tokens=(usage.prompt_tokens + usage.completion_tokens) if usage else None,
            )
            return result
        except JudgeOutputError as e:
            last_error = str(e)
        except Exception as e:  # noqa: BLE001  API 异常也只影响这一条
            last_error = f"{type(e).__name__}：{e}"
    return {"status": "failed", "attempts": MAX_ATTEMPTS, "error": last_error}


# ---------------- 缓存 ----------------

def _row_key(row: dict) -> str:
    return _sha(json.dumps([row["id"], row["user_utterance"], row["bot_intent"], row["bot_reply"]], ensure_ascii=False))


def cache_path(scenario: Scenario, system_prompt: str, model: str, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / f"judge_{scenario.key}_{model}_{_sha(system_prompt + model)[:12]}.json"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


# ---------------- 主入口 ----------------

def run(
    logs: pd.DataFrame,
    scenario: Scenario,
    api_key: str | None = None,
    *,
    client=None,
    model: str = DEFAULT_MODEL,
    template: str = DEFAULT_TEMPLATE,
    concurrency: int = CONCURRENCY,
    progress: Callable[[int, int], None] | None = None,
    cache_dir: Path = CACHE_DIR,
) -> tuple[dict[str, dict], dict]:
    """评测全部对话，返回 (results, meta)。

    results: {id: {"status": "ok", judge_intent, reply_ok, emotion, attribution, reason, ...}
                   或 {"status": "failed", "error": ...}}
    meta: 版本、模型、条数、缓存命中、耗时、token 等，用于记录提示词迭代
    """
    system_prompt = render_system_prompt(scenario, template)
    intent_names = scenario.intent_names
    rows = logs[["id", "user_utterance", "bot_intent", "bot_reply"]].to_dict("records")

    cpath = cache_path(scenario, system_prompt, model, cache_dir)
    cache = _read_json(cpath)
    lock = threading.Lock()

    results: dict[str, dict] = {}
    todo = []
    for row in rows:
        hit = cache.get(_row_key(row))
        if hit:
            results[row["id"]] = {**hit, "cached": True}
        else:
            todo.append(row)
    cached_n = len(results)

    total, done = len(rows), cached_n
    if progress:
        progress(done, total)

    started = time.time()
    if todo:
        if client is None:
            if not api_key:
                raise ValueError("缺少 DeepSeek API Key：请在侧边栏填写，或在 .env 中设置 DEEPSEEK_API_KEY")
            client = make_client(api_key)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(judge_one, client, system_prompt, r, intent_names, model): r for r in todo}
            for fut in as_completed(futures):
                row = futures[fut]
                res = fut.result()
                with lock:
                    results[row["id"]] = res
                    if res["status"] == "ok":
                        cache[_row_key(row)] = res
                        cpath.parent.mkdir(parents=True, exist_ok=True)
                        cpath.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
                    done += 1
                    if progress:
                        progress(done, total)

    ok = [r for r in results.values() if r["status"] == "ok"]
    meta = {
        "prompt_version": prompt_version(scenario, template),
        "prompt_sha": _sha(system_prompt)[:12],
        "model": model,
        "scenario": scenario.key,
        "total": total,
        "ok": len(ok),
        "failed": total - len(ok),
        "cached": cached_n,
        "retried": sum(1 for r in results.values() if r.get("attempts", 1) > 1 and not r.get("cached")),
        "tokens": sum(r.get("tokens") or 0 for r in ok if not r.get("cached")),
        "seconds": round(time.time() - started, 1),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    # 保持输入顺序
    return {r["id"]: results[r["id"]] for r in rows}, meta


# ---------------- 预存结果（演示模式） ----------------

def save_results(path: str | Path, results: dict[str, dict], meta: dict) -> None:
    clean = {k: {f: v for f, v in r.items() if f != "cached"} for k, r in results.items()}
    Path(path).write_text(
        json.dumps({"meta": meta, "results": clean}, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def load_results(path: str | Path) -> tuple[dict[str, dict], dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["results"], data.get("meta", {})
