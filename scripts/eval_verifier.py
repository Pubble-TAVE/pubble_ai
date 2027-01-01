"""검증기 평가 (실험용, exp/verifier-eval). API는 안 부르고 검증 모델만 쓴다.

    python -m scripts.eval_verifier data/raw/<폴더>             (전체)
    python -m scripts.eval_verifier data/raw/<폴더> --limit 3   (대화 3개만, 돌아가는지 확인용)

데이터 라벨의 구조화 결과(정답 포인트)는 통과해야 하고, 가짜 포인트는 걸러야 한다.
- 정답: 라벨의 포인트를 그 근거로 검사 (할 일은 서비스처럼 "○○ 담당: … (마감: …)" 문장)
- 가짜 (같은 대화): 같은 대화의 다른 메시지에서 나온 포인트를 이 근거에 붙임. 주제는 같지만 이 메시지가 한 말이 아님 (어려운 가짜)
- 가짜 (다른 대화): 다른 대화의 포인트를 붙임. 아예 없는 내용 (쉬운 가짜)

같은 모델 점수로 여러 방식을 한 번에 비교한다.
- 근거만 / +앞 2개 / +앞 5개 (근거 중 가장 앞선 메시지 바로 앞 메시지들을 같이 넣음. 구조화가 보는 앞 메시지가 5개)
- 함의 기준값(0.3, 0.5, 0.7) 이상이면 통과 / 모순만 탈락(모순 확률이 가장 클 때만 탈락)
숫자 검사(없는 숫자면 탈락)는 모든 방식에 적용하고, 각 방식이 보는 메시지 안에서 찾는다.

결과: <폴더>/eval_verifier/report.md (방식별 표, 포인트 종류별 통과율, 정답인데 떨어진 예시), scores.jsonl (점수 원본)
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from app.config import Settings
from app.services.verifier import Evidence, load_scorer, missing_numbers, premise_of
from app.services.writer import _todo_sentence

CONTEXTS = {"base": 0, "ctx2": 2, "ctx5": 5}  # 같이 넣는 앞 메시지 수
MAX_CHARS = 700  # 모델은 512토큰까지만 읽고 뒤(근거)부터 자른다. 넘으면 먼 앞 메시지부터 뺀다
THRESHOLDS = (0.3, 0.5, 0.7)
KINDS = ("정답", "가짜 (같은 대화)", "가짜 (다른 대화)")


def load(folder: Path, limit: int | None) -> list[dict]:
    out = []
    for f in sorted(folder.glob("*dlg_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("problems") or not d.get("dialog", {}).get("messages") or not d.get("labels"):
            continue
        out.append({"id": f.stem, "order": d["order"], "messages": d["dialog"]["messages"],
                    "structure": d["labels"].get("structure", {})})
        if limit and len(out) >= limit:
            break
    return out


def gold_points(dialog: dict) -> list[dict]:
    names = {m["id"]: m["name"] for m in dialog["order"]["members"]}
    ids = {m["id"] for m in dialog["messages"]}
    out = []
    for mid, entry in dialog["structure"].items():
        if entry.get("problems"):
            continue
        for p in entry.get("points") or []:
            ev = [i for i in p.get("evidence") or [mid] if i in ids]
            text = (p.get("text") or "").strip()
            if not text or not ev:
                continue
            owner = p.get("owner") if p.get("type") == "할 일" and p.get("owner") in names else None
            sentence = _todo_sentence(text, names[owner], p.get("due_text")) if owner else text
            out.append({"dialog": dialog["id"], "mid": mid, "type": p.get("type"), "sentence": sentence, "evidence": ev})
    return out


def premise(dialog: dict, evidence: list[str], before: int) -> list[Evidence]:
    """근거 메시지 + 그 앞 메시지 before개."""
    names = {m["id"]: m["name"] for m in dialog["order"]["members"]}
    msgs = dialog["messages"]
    pos = {m["id"]: i for i, m in enumerate(msgs)}

    def ev(m):
        return Evidence(message_id=m["id"], speaker="익명" if m.get("anonymous") else names.get(m["speaker"], m["speaker"]),
                        text=m["text"])

    base = [ev(msgs[pos[i]]) for i in evidence]
    first = min(pos[i] for i in evidence)
    ctx = [ev(m) for m in msgs[max(0, first - before):first]]
    while ctx and sum(len(e.text) for e in ctx + base) > MAX_CHARS:
        ctx.pop(0)
    return ctx + base


def build_items(dialogs: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    golds = {d["id"]: gold_points(d) for d in dialogs}
    by_id = {d["id"]: d for d in dialogs}
    items = []
    for did, pts in golds.items():
        others = [p for o, ps in golds.items() if o != did for p in ps]
        for p in pts:
            items.append({**p, "kind": "정답"})
            same = [q for q in pts if q["mid"] != p["mid"] and q["sentence"] != p["sentence"]]
            if same:
                items.append({**p, "kind": "가짜 (같은 대화)", "sentence": rng.choice(same)["sentence"]})
            if others:
                items.append({**p, "kind": "가짜 (다른 대화)", "sentence": rng.choice(others)["sentence"]})
    for it in items:
        it["_dialog"] = by_id[it["dialog"]]
    return items


def decide(r: dict, prem: str, rule: str) -> bool:
    """통과하면 True. rule: 'e0.5' (함의 ≥ 0.5) 또는 'contra' (모순만 탈락)."""
    p = r[prem]
    if p["missing_numbers"]:
        return False
    if rule == "contra":
        return not (p["contradiction"] > p["neutral"] and p["contradiction"] > p["entailment"])
    return p["entailment"] >= float(rule[1:])


METHODS = [(f"근거만, 함의 ≥ {t}", "base", f"e{t}") for t in THRESHOLDS] + \
          [(f"+앞 2개, 함의 ≥ {t}", "ctx2", f"e{t}") for t in THRESHOLDS] + \
          [(f"+앞 5개, 함의 ≥ {t}", "ctx5", f"e{t}") for t in THRESHOLDS] + \
          [("근거만, 모순만 탈락", "base", "contra"), ("+앞 2개, 모순만 탈락", "ctx2", "contra"),
           ("+앞 5개, 모순만 탈락", "ctx5", "contra")]


def rate(rows, prem, rule, want_pass: bool) -> str:
    if not rows:
        return "-"
    ok = sum(decide(r, prem, rule) == want_pass for r in rows)
    return f"{ok / len(rows):.1%} ({ok}/{len(rows)})"


def report(rows: list[dict], model: str, n_dialogs: int) -> str:
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    gold = by_kind["정답"]
    lines = [f"# 검증기 평가 ({model}, 대화 {n_dialogs}개)", "",
             f"정답 포인트 {len(gold)}개, 가짜 (같은 대화) {len(by_kind[KINDS[1]])}개, 가짜 (다른 대화) {len(by_kind[KINDS[2]])}개", "",
             "정답 통과율은 높을수록, 가짜 차단율도 높을수록 좋다.", "",
             "| 방식 | 정답 통과율 | 가짜 차단 (같은 대화) | 가짜 차단 (다른 대화) |", "|---|---|---|---|"]
    for name, prem, rule in METHODS:
        lines.append(f"| {name} | {rate(gold, prem, rule, True)} | {rate(by_kind[KINDS[1]], prem, rule, False)} | "
                     f"{rate(by_kind[KINDS[2]], prem, rule, False)} |")

    types = sorted({r["type"] for r in gold}, key=str)
    lines += ["", "## 포인트 종류별 정답 통과율", "",
              "| 방식 | " + " | ".join(f"{t} ({sum(r['type'] == t for r in gold)})" for t in types) + " |",
              "|---|" + "---|" * len(types)]
    for name, prem, rule in METHODS:
        cells = []
        for t in types:
            rs = [r for r in gold if r["type"] == t]
            cells.append(f"{sum(decide(r, prem, rule) for r in rs) / len(rs):.0%}" if rs else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    failed = [r for r in gold if not decide(r, "base", "e0.5")]
    lines += ["", f"## 지금 방식(근거만, 함의 ≥ 0.5)에서 떨어진 정답 예시 ({len(failed)}개 중 10개)", ""]
    for r in failed[:10]:
        lines.append(f"- [{r['dialog']} {r['mid']} {r['type']}] {r['sentence']} | 함의 {r['base']['entailment']:.2f} "
                     f"(+앞 2개 {r['ctx2']['entailment']:.2f}, +앞 5개 {r['ctx5']['entailment']:.2f}), 모순 {r['base']['contradiction']:.2f}"
                     + (" | 숫자 없음" if r["base"]["missing_numbers"] else ""))
        lines.append(f"  - 근거: {r['premise_text']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="대화 폴더 (dlg_*.json, 라벨 포함)")
    ap.add_argument("--limit", type=int, default=None, help="대화 몇 개만 (돌아가는지 확인용)")
    ap.add_argument("--model", default=None, help="검증 모델 (기본: config.py VERIFY_MODEL)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    folder = Path(a.data)
    dialogs = load(folder, a.limit)
    items = build_items(dialogs, a.seed)
    model = a.model or Settings().verify_model
    print(f"대화 {len(dialogs)}개, 검사 {len(items)}개 (정답, 가짜 포함), 모델 {model}")
    score = load_scorer(model)

    rows = []
    for k, it in enumerate(items, 1):
        row = {k2: v for k2, v in it.items() if k2 != "_dialog"}
        for name, before in CONTEXTS.items():
            ev = premise(it["_dialog"], it["evidence"], before)
            row[name] = {**score(premise_of(ev), it["sentence"]),
                         "missing_numbers": bool(missing_numbers(it["sentence"], ev))}
            if name == "base":
                row["premise_text"] = premise_of(ev).replace("\n", " / ")
        rows.append(row)
        if k % 200 == 0:
            print(f"{k}/{len(items)}")

    out = folder / "eval_verifier"
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    text = report(rows, model, len(dialogs))
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text.split("\n## ")[0])
    print(f"\n저장: {out / 'report.md'}")


if __name__ == "__main__":
    main()
