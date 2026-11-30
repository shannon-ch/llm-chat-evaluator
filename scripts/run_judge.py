"""命令行跑裁判，用于调提示词。打印裁判一致率 / 检出率 / 精确率和出错条目。

用法：
  python scripts/run_judge.py --sample10            # 先用 10 条调提示词
  python scripts/run_judge.py                       # 全量 50 条
  python scripts/run_judge.py --save                # 全量并保存为演示模式的预存结果
  python scripts/run_judge.py --ids C001,C025       # 指定条目

结果有缓存：同一版提示词重复运行不会重复调 API。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from evaluator import data_io, judge, metrics, rules, scenario  # noqa: E402

# 调提示词用的 10 条：覆盖 ASR 错字、易混淆意图、合规类回复不当、"负面但处理得当"、边界正例
SAMPLE10 = ["C001", "C023", "C025", "C026", "C048", "C002", "C006", "C003", "C049", "C032"]


def pct(x):
    return "—" if x is None else f"{x:.0%}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="scenarios/debt_collection.yaml")
    ap.add_argument("--sample10", action="store_true")
    ap.add_argument("--ids", default="")
    ap.add_argument("--template", default=judge.DEFAULT_TEMPLATE)
    ap.add_argument("--model", default=judge.DEFAULT_MODEL)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--save", action="store_true", help="保存为场景配置里的 sample_results（仅全量时）")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    sc = scenario.load(ROOT / args.scenario)
    logs, _ = data_io.load_logs(sc.resolve(sc.sample_data), sc)
    ids = SAMPLE10 if args.sample10 else [i for i in args.ids.split(",") if i]
    if ids:
        logs = logs[logs["id"].isin(ids)]

    def progress(done, total):
        print(f"\r评测中 {done}/{total}", end="", flush=True)

    results, meta = judge.run(
        logs, sc, os.getenv("DEEPSEEK_API_KEY"), model=args.model, template=args.template, progress=progress
    )
    print()

    shown = rules.apply_rules(logs, results, sc, args.threshold, use_true_intent=True)
    hidden = rules.apply_rules(logs, results, sc, args.threshold, use_true_intent=False)
    m_cal, m_patrol = metrics.compute(shown), metrics.compute(hidden)
    j, s = m_cal["judge"], m_patrol["self_check"]

    print(f"\n提示词版本 {meta['prompt_version']}（{meta['prompt_sha']}）· 模型 {meta['model']}")
    print(f"条数 {meta['total']} · 成功 {meta['ok']} · 失败 {meta['failed']} · 缓存命中 {meta['cached']}"
          f" · 重试 {meta['retried']} · 新消耗 token {meta['tokens']} · 耗时 {meta['seconds']}s")
    print(f"裁判一致率 {pct(j and j['agreement'])} · Kappa {j and j['kappa'] and round(j['kappa'], 3)}")
    if s:
        print(f"巡检模式：检出率 {pct(s['recall'])}（{s['detected']}/{s['planted']}）· "
              f"精确率 {pct(s['precision'])}（{s['detected']}/{s['flagged']}）")

    # 情绪与归因：和植入标记对照
    ok = hidden[hidden["eval_status"] == "ok"]
    emo_err = ok[(ok["emotion"] == "负面") != (ok["planted_risk"] == "负面情绪")]
    print(f"负面情绪判断与标注不一致：{len(emo_err)} 条")

    def show(title, df):
        if len(df):
            print(f"\n## {title}（{len(df)}）")
            for r in df.itertuples():
                print(f"- {r.id} 「{r.user_utterance}」 bot={r.bot_intent} 真实={r.true_intent} "
                      f"裁判={r.judge_intent} reply_ok={r.reply_ok} 情绪={r.emotion} 归因={r.attribution} "
                      f"植入={r.planted_type or '-'}/{r.planted_attribution or '-'} ｜ {r.reason}")

    show("裁判意图 ≠ 人工标注", ok[ok["judge_intent"] != ok["true_intent"]])
    if s:
        show("漏检（植入但巡检未标出）", ok[ok["id"].isin(s["missed"])])
        show("误报（正常但巡检标出）", ok[ok["id"].isin(s["false_positives"])])
    show("负面情绪判断不一致", emo_err)
    attr = ok[(ok["planted_attribution"] != "") & (ok["planted_type"] != "低置信度")
              & (ok["attribution"] != ok["planted_attribution"])]
    show("归因与预期不一致（不含低置信度）", attr)
    failed = {k: v for k, v in results.items() if v["status"] != "ok"}
    for k, v in failed.items():
        print(f"- 失败 {k}：{v['error']}")

    print("\n迭代记录表格行（贴到 docs/prompt_iterations.md）：")
    print(f"| {meta['prompt_version']} | {meta['total']} | {pct(j and j['agreement'])} | "
          f"{j and j['kappa'] and round(j['kappa'], 2)} | {pct(s and s['recall'])} | {pct(s and s['precision'])} | "
          f"{len(emo_err)} | {len(attr)} | |")

    if args.save:
        if ids:
            sys.exit("--save 只能在全量运行时使用")
        if meta["failed"]:
            sys.exit(f"有 {meta['failed']} 条评测失败，未保存；请重新运行（成功的条目已缓存）")
        out = sc.resolve(sc.sample_results)
        judge.save_results(out, results, meta)
        print(f"\n已保存演示结果：{out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
