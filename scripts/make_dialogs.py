"""가상 회의 대화 생성 + 선생 라벨 + 비용 계산.

    set -a; source .env; set +a
    python -m scripts.make_dialogs --n 10 --out data/raw/test10   (effort 기본값 medium)
    python -m scripts.make_dialogs --n 10 --effort low --out data/raw/test10_low --reuse data/raw/test10   (effort 비교할 때만)

- --reuse: 이미 생성한 대화를 다시 써서 정리(tidy)와 라벨만 다시 (생성 비용 안 듦). 폴더의 대화 전부, --n/--seed 무시
    python -m scripts.make_dialogs --reuse data/raw/test50_s1000 --out data/raw/test50_s1000_r1215
- --split test: 시험용 전용 안건으로 (학습용과 안건이 안 겹침)
- 반응 라벨은 Claude가 대화 전체를 보고 다시 붙임 (pipeline/react_label.py). 생성 LLM 라벨은 gen_reaction에 남김
- --resume: 같은 --n/--seed/--start/--out으로 다시 돌리면 아직 생성 안 된 주문서만 생성
- --start: 대화 번호 시작 (학습용과 시험용 id가 안 겹치게. 예: 학습 300개는 --seed 3000 --start 1001)
- 결과: 대화마다 {id}.json (주문서, 대화, 형식 검사, 라벨), usage.jsonl, cost.md
- 지금은 일반 API로 호출 (실측용). 300개는 Batch로 돌려야 절반 가격
"""
import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from pipeline import generate
from pipeline.clients import ClaudeCaller, GeminiCaller, UsageLog
from pipeline.cost import report
from pipeline.label import label_dialog
from pipeline import react_label
from pipeline.orders import make_orders
from dotenv import load_dotenv

load_dotenv()
sys.stdout.reconfigure(encoding="utf-8")  # 윈도우 콘솔(cp949)에서 "—" 같은 문자 출력하다 죽지 않게  # 프로젝트 폴더의 .env를 읽음. 이미 set으로 넣은 값이 있으면 그게 우선


GEN_TRIES = 3


async def generate_once(order, gemini, log: UsageLog):
    """대화 하나 생성 (짧게 끝나면 최대 2번 이어 쓰기). JSON이 깨지면 (None, raw)."""
    raw = await gemini.call("generate", generate.SYSTEM, generate.prompt(order), log)
    try:
        dialog = generate.parse(raw)
    except json.JSONDecodeError:
        return None, raw
    for _ in range(2):
        if not generate.too_short(order, dialog):
            break
        more_raw = await gemini.call("generate", generate.SYSTEM, generate.continue_prompt(order, dialog), log)
        try:
            dialog = generate.merge(dialog, generate.parse(more_raw))
        except json.JSONDecodeError:
            break
    return dialog, raw


gen_only = False  # --gen-only면 Gemini 생성까지만 (라벨은 나중에 --reuse로)
cluster_claude = None  # --cluster-model을 주면 묶음 단계만 그 모델로


async def one(order, out: Path, reuse: Path | None, gemini, claude, log: UsageLog, sem: asyncio.Semaphore):
    try:
        await _one(order, out, reuse, gemini, claude, log, sem)
    except Exception as e:  # 대화 하나가 실패해도 나머지는 계속
        print(f"{order['id']}: 실패 ({type(e).__name__}: {e})")


async def _one(order, out: Path, reuse: Path | None, gemini, claude, log: UsageLog, sem: asyncio.Semaphore):
    async with sem:
        if reuse and (reuse / f"{order['id']}.json").exists():
            saved = json.loads((reuse / f"{order['id']}.json").read_text(encoding="utf-8"))
            order, dialog = saved["order"], saved["dialog"]
            dialog = generate.tidy(order, dialog)
            problems = generate.check(order, dialog)
        else:
            for attempt in range(GEN_TRIES):  # 형식 검사에 걸리면 생성부터 다시 (생성은 싸고, 버리면 그 주문서를 잃음)
                dialog, raw = await generate_once(order, gemini, log)
                if dialog is None:
                    problems = ["생성 JSON 깨짐"]
                    continue
                dialog = generate.tidy(order, dialog)
                problems = generate.check(order, dialog)
                if not problems:
                    break
                print(f"{order['id']}: 다시 생성 ({attempt + 1}/{GEN_TRIES}, {problems[0]})")
            if dialog is None:
                (out / f"{order['id']}.json").write_text(json.dumps({"order": order, "raw": raw}, ensure_ascii=False),
                                                         encoding="utf-8")
                print(f"{order['id']}: 생성 JSON 깨짐")
                return
        (out / f"{order['id']}.json").write_text(json.dumps(  # 라벨 전에 대화부터 저장 (라벨이 실패해도 --reuse 가능)
            {"order": order, "dialog": dialog, "problems": problems}, ensure_ascii=False, indent=1), encoding="utf-8")
        if gen_only:
            print(f"{order['id']}: 생성만, 메시지 {len(dialog.get('messages', []))}개, 생성 문제 {len(problems)}")
            return
        if not problems:  # 반응은 Claude가 다시 붙임 (생성 LLM 반응 라벨은 틀린 게 많음, 12-15). 그 뒤 정리, 검사 다시
            dialog, problems = await react_label.relabel(order, dialog, claude, log)
            if not problems:
                dialog = generate.tidy(order, dialog)
                problems = generate.check(order, dialog)
        if problems:  # 형식 검사에 걸린 대화는 학습에 안 쓰므로 라벨 비용을 쓰지 않음
            print(f"{order['id']}: 버림 (생성 문제 {len(problems)}: {problems[0]})")
            return
        labels = await label_dialog(order, dialog, claude, log, cluster_claude=cluster_claude)
        bad = sum(1 for e in labels.get("structure", {}).values() if e["problems"])
        bad_cluster = len(labels.get("clusters", {}).get("problems", []))
        mismatch = generate.ending_mismatch(dialog, labels.get("conclusion", {}).get("raw"))
        (out / f"{order['id']}.json").write_text(json.dumps(
            {"order": order, "dialog": dialog, "problems": problems, "labels": labels, "ending_mismatch": mismatch},
            ensure_ascii=False, indent=1), encoding="utf-8")
        s = generate.stats(dialog)
        print(f"{order['id']}: 메시지 {len(dialog.get('messages', []))}개, 생성 문제 {len(problems)}, 구조화 탈락 {bad}, "
              f"묶음 문제 {bad_cluster} | 동의 {s['동의']} 반대 {s['반대']} 확인 {s['확인']}, "
              f"답장 {s['답장']}, 대상 없음 {s['대상 없음']}, 반응 바뀜 {react_label.changed(dialog)}" + (f" | 결말 어긋남: {mismatch}" if mismatch else ""))


async def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gemini = GeminiCaller(a.gemini_model, os.getenv("GEMINI_API_KEY"),
                          os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"))
    claude = ClaudeCaller(a.claude_model, a.effort, os.getenv("ANTHROPIC_API_KEY"))
    global cluster_claude
    if a.cluster_model:
        cluster_claude = ClaudeCaller(a.cluster_model, a.cluster_effort, os.getenv("ANTHROPIC_API_KEY"))
    global gen_only
    gen_only = a.gen_only
    log = UsageLog()
    sem = asyncio.Semaphore(a.parallel)
    if a.reuse:  # 저장된 주문서를 그대로 (seed, start를 몰라도 됨)
        orders = [json.loads(f.read_text(encoding="utf-8"))["order"] for f in sorted(Path(a.reuse).glob("dlg_*.json"))]
    else:
        orders = make_orders(a.n, seed=a.seed, start=a.start, split=a.split)
        if a.resume:  # 중간에 끊긴 실행 이어 하기: 대화가 이미 생성된 주문서는 건너뜀 (라벨 실패는 --reuse로 따로)
            done = {f.stem for d in [out, *map(Path, a.skip_dir)] for f in d.glob("dlg_*.json") if "dialog" in json.loads(f.read_text(encoding="utf-8"))}
            orders = [o for o in orders if o["id"] not in done]
            print(f"이어 하기: 이미 생성된 {len(done)}개 건너뜀, {len(orders)}개 생성")
    await asyncio.gather(*(one(o, out, Path(a.reuse) if a.reuse else None, gemini, claude, log, sem) for o in orders))
    with (out / "usage.jsonl").open("a" if a.resume else "w", encoding="utf-8") as f:
        for u in log.rows:
            f.write(json.dumps(asdict(u), ensure_ascii=False) + "\n")
    text = f"effort: {a.effort}, 생성: {a.gemini_model}\n\n" + report(log.rows, len(orders))
    (out / "cost.md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cluster-model", default=None)  # 묶음 단계만 다른 모델 (예: claude-sonnet-5-5)
    ap.add_argument("--cluster-effort", default="medium")
    ap.add_argument("--split", choices=["train", "test"], default="train")  # test: 시험용 전용 안건
    ap.add_argument("--effort", default=os.getenv("CLAUDE_EFFORT", "medium"))
    ap.add_argument("--claude-model", default=os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"))
    ap.add_argument("--gemini-model", default=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"))
    ap.add_argument("--out", default="data/raw/test10")
    ap.add_argument("--reuse", default=None)
    ap.add_argument("--gen-only", action="store_true")  # 대화만 생성 (Claude 비용 없음)
    ap.add_argument("--skip-dir", action="append", default=[])  # --resume에서 이미 만든 대화가 있는 다른 폴더
    ap.add_argument("--parallel", type=int, default=3)
    asyncio.run(main(ap.parse_args()))
