"""裁判模块的单元测试：用假客户端，不调真实 API、不花钱。"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluator import data_io, judge, scenario

ROOT = Path(__file__).resolve().parent.parent
SC = scenario.load(ROOT / "scenarios/debt_collection.yaml")
LOGS, _ = data_io.load_logs(ROOT / "data/debt_collection_50.csv", SC)

GOOD = {"judge_intent": "承诺还款", "reply_ok": True, "emotion": "中性", "attribution": "无问题", "reason": "明确时间"}


class FakeClient:
    """按顺序返回预设的输出；输出耗尽后一直返回最后一个。记录调用次数。"""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        assert kwargs["temperature"] == 0
        assert kwargs["response_format"] == {"type": "json_object"}
        out = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        if isinstance(out, Exception):
            raise out
        content = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )


def test_prompt_rendering():
    p = judge.render_system_prompt(SC)
    assert "{{" not in p
    for name in SC.intent_names:
        assert name in p
    assert "承诺还款 vs 协商延期" in p
    assert "不得透露借款" in p  # 场景的话术要求被填入
    user = judge.render_user_message(LOGS.iloc[0].to_dict())
    assert "置信度" not in user and str(LOGS.iloc[0]["bot_confidence"]) not in user
    assert judge.prompt_version(SC) == "tpl-v3+debt_collection@v3"


def test_parse_judgment_validation():
    names = SC.intent_names
    assert judge.parse_judgment(json.dumps({**GOOD, "reply_ok": "否"}, ensure_ascii=False), names)["reply_ok"] is False
    with pytest.raises(judge.JudgeOutputError, match="JSON"):
        judge.parse_judgment("不是 json", names)
    with pytest.raises(judge.JudgeOutputError, match="不在场景意图列表"):
        judge.parse_judgment(json.dumps({**GOOD, "judge_intent": "想还钱"}, ensure_ascii=False), names)
    with pytest.raises(judge.JudgeOutputError, match="缺少字段"):
        judge.parse_judgment(json.dumps({"judge_intent": "承诺还款"}, ensure_ascii=False), names)


def test_retry_once_then_success():
    client = FakeClient(["坏输出", GOOD])
    res = judge.judge_one(client, "sys", LOGS.iloc[0].to_dict(), SC.intent_names)
    assert res["status"] == "ok" and res["attempts"] == 2 and client.calls == 2


def test_fail_after_retry_does_not_raise():
    client = FakeClient([RuntimeError("timeout")])
    res = judge.judge_one(client, "sys", LOGS.iloc[0].to_dict(), SC.intent_names)
    assert res["status"] == "failed" and "timeout" in res["error"] and client.calls == 2


def test_run_and_cache(tmp_path):
    sub = LOGS.head(6)
    client = FakeClient([GOOD])
    seen = []
    results, meta = judge.run(sub, SC, client=client, cache_dir=tmp_path, progress=lambda d, t: seen.append((d, t)))
    assert list(results) == sub["id"].tolist()
    assert meta["ok"] == 6 and meta["cached"] == 0 and client.calls == 6
    assert seen[-1] == (6, 6)

    # 第二次：全部命中缓存，不调 API（client=None 且无 key 也不报错）
    results2, meta2 = judge.run(sub, SC, cache_dir=tmp_path)
    assert meta2["cached"] == 6 and all(r["cached"] for r in results2.values())

    # 扩到 10 条：只评新增的 4 条
    client3 = FakeClient([GOOD])
    _, meta3 = judge.run(LOGS.head(10), SC, client=client3, cache_dir=tmp_path)
    assert meta3["cached"] == 6 and client3.calls == 4


def test_failures_not_cached(tmp_path):
    sub = LOGS.head(3)
    _, meta = judge.run(sub, SC, client=FakeClient(["坏输出"]), cache_dir=tmp_path)
    assert meta["failed"] == 3
    client = FakeClient([GOOD])
    _, meta2 = judge.run(sub, SC, client=client, cache_dir=tmp_path)
    assert meta2["cached"] == 0 and meta2["ok"] == 3


def test_missing_key_message(tmp_path):
    with pytest.raises(ValueError, match="API Key"):
        judge.run(LOGS.head(1), SC, cache_dir=tmp_path)


def test_save_load_results(tmp_path):
    results, meta = judge.run(LOGS.head(2), SC, client=FakeClient([GOOD]), cache_dir=tmp_path)
    judge.save_results(tmp_path / "r.json", results, meta)
    r2, m2 = judge.load_results(tmp_path / "r.json")
    assert r2 == results and m2["prompt_version"] == meta["prompt_version"]
