"""반응 분류 평가: 가상 대화의 정답 라벨과 분류 결과를 비교해서 점수를 낸다.

    python -m scripts.eval_reaction --data data/raw/test10                 (규칙 기준선, 비용 없음)
    python -m scripts.eval_reaction --data data/raw/test10 --model claude  (반응 분류 함수, Claude 비용 듦)
    python -m scripts.eval_reaction --data <시험지> --model local --label-model models/<라벨> --target-model models/<대상>
                                                                           (학습한 작은 모델, 비용 없음)

보는 것
- 라벨 정확도: 메시지마다 내용 있음 / 동의 / 반대 / 확인 / 잡담이 정답과 같은지 (+ 라벨별 혼동표)
- 대상 정확도: 정답이 동의, 반대, 확인이고 답장(user_reply_to)이 없는 메시지만. reply_to가 정답과 같은지
  (정답 대상이 최근 메시지 밖이면 함수가 맞힐 수 없으므로 따로 셈)
- 익명 메시지는 뺀다 (MVP 제외. 예전 데이터에만 있음)

결과: 화면에 표, --out 폴더에 틀린 메시지 목록(errors.jsonl)
"""
import argparse
import asyncio
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

LABELS = ["내용 있음", "동의", "반대", "확인", "잡담"]
REPLY_KINDS = {"동의", "반대", "확인"}
RECENT_N = 5  # /process-message가 보내는 최근 메시지 수 (3~5개)


# ---------------------------------------------------------------- 데이터

def load_dialogs(folder: Path) -> list[dict]:
    """dlg_*.json에서 대화를 읽는다. 형식 검사에 걸려 버린 대화(problems가 있음)는 뺀다."""
    out = []
    for f in sorted(folder.glob("*dlg_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("problems"):  # make_dialogs가 버린 대화도 저장함 (라벨 없음)
            continue
        if d.get("dialog", {}).get("messages"):
            out.append({"id": f.stem, "members": d["order"]["members"], "messages": d["dialog"]["messages"]})
    return out


def cases(dialog: dict, recent_n: int = RECENT_N):
    """메시지마다 (메시지, 최근 메시지들). 익명 메시지는 평가에서 뺀다 (최근 메시지에는 남김)."""
    msgs = dialog["messages"]
    for i, m in enumerate(msgs):
        if m.get("anonymous"):
            continue
        yield m, msgs[max(0, i - recent_n):i]


# ---------------------------------------------------------------- 분류기

_LAUGH = re.compile(r"^[ㅋㅎㅠㅜ~!?.\s]+$")
AGREE = {"ㅇㅋ", "ㅇㅇ", "오케이", "ok", "좋아요", "좋습니다", "좋네요", "저도요", "+1", "동의", "동의합니다", "찬성", "굿", "ㄱㄱ"}
DISAGREE = {"ㄴㄴ", "반대", "별로", "그건 좀", "그건좀"}
ACK = {"넵", "네", "넹", "네넵", "알겠습니다", "확인", "확인했습니다", "넵 알겠습니다"}


def rule_baseline(m: dict, recent: list[dict]) -> dict:
    """비용 없는 기준선: 짧은 반응은 단어로, 대상은 답장 또는 바로 앞 다른 사람 메시지."""
    # 끝의 문장부호와 웃음(ㅋㅋ, ㅎㅎ, ㅠㅠ)만 뗀다. "ㅇㅋ"의 ㅋ는 남김
    text = re.sub(r"(\s*([.!?~]+|ㅋ{2,}|ㅎ{2,}|[ㅠㅜ]+))+$", "", m["text"].strip()).strip().lower()
    if not text or _LAUGH.match(m["text"].strip()):
        reaction = "잡담"
    elif text in AGREE:
        reaction = "동의"
    elif text in DISAGREE:
        reaction = "반대"
    elif text in ACK:
        reaction = "확인"
    else:
        reaction = "내용 있음"
    if reaction not in REPLY_KINDS:
        return {"reaction": reaction, "reply_to": None}
    if m.get("user_reply_to"):
        return {"reaction": reaction, "reply_to": m["user_reply_to"]}
    prev = next((r for r in reversed(recent) if r["speaker"] != m["speaker"]), None)
    return {"reaction": reaction, "reply_to": prev["id"] if prev else None}


async def run_claude(dialogs: list[dict]) -> dict[tuple[str, str], dict]:
    """반응 분류 함수(app/services/reaction.py)로 분류. ANTHROPIC_API_KEY 필요, 비용 듦."""
    from app.config import Settings, build_clients
    from app.schemas.common import Member, Message
    from app.services.reaction import ReactionClassifier

    _, _, claude = build_clients(Settings())
    clf = ReactionClassifier(claude)

    def msg(x):
        return Message(id=x["id"], member_id=x["speaker"], sent_at=datetime.fromisoformat(x["time"]),
                       text=x["text"], user_reply_to=x.get("user_reply_to"))

    preds = {}
    for d in dialogs:
        members = [Member(id=m["id"], name=m["name"]) for m in d["members"]]
        for m, recent in cases(d):
            r = await clf.classify(msg(m), [msg(x) for x in recent], members)
            preds[(d["id"], m["id"])] = {"reaction": r.reaction, "reply_to": r.reply_to}
    return preds


def run_local(dialogs: list[dict], label_dir: str, target_dir: str | None = None,
              batch: int = 32) -> dict[tuple[str, str], dict]:
    """학습한 작은 모델로 분류 (train_reaction, train_target 결과 폴더). 비용 없음.

    라벨: 라벨 모델. 대상(동의, 반대, 확인만): 답장이면 그 메시지, 아니면 대상 모델(없으면 규칙 기준선과 같은 규칙).
    입력 모양은 학습 때와 같게 reaction_data의 함수로 만든다.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.reaction_data import label_examples, line
    from scripts.train_reaction import pick_device
    from scripts.train_target import first

    device = pick_device()

    def load(path):
        tok = AutoTokenizer.from_pretrained(path)
        return tok, AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()

    def run(tok, model, firsts, seconds, max_len):
        out = []
        with torch.no_grad():
            for i in range(0, len(firsts), batch):
                enc = tok(firsts[i:i + batch], seconds[i:i + batch], truncation="longest_first", max_length=max_len,
                          padding=True, return_tensors="pt").to(device)
                out += model(**enc).logits.softmax(-1).tolist()
        return out

    ltok, lmodel = load(label_dir)
    id2label = lmodel.config.id2label
    rows = [e for d in dialogs for e in label_examples(d)]
    probs = run(ltok, lmodel, [e["context"] or "(앞 메시지 없음)" for e in rows], [e["text"] for e in rows], 256)
    labels = {(e["dialog"], e["id"]): id2label[max(range(len(p)), key=p.__getitem__)] for e, p in zip(rows, probs)}

    target = load(target_dir) if target_dir else None
    preds = {}
    for d in dialogs:
        names = {x["id"]: x["name"] for x in d["members"]}
        for m, recent in cases(d):
            key = (d["id"], m["id"])
            reaction = labels[key]
            reply_to = None
            if reaction in REPLY_KINDS:
                if m.get("user_reply_to"):
                    reply_to = m["user_reply_to"]
                elif recent and target:
                    cands = [{"distance": len(recent) - k, "candidate": line(c, names)} for k, c in enumerate(recent)]
                    s = run(*target, [first(c) for c in cands], [line(m, names)] * len(cands), 192)
                    reply_to = recent[max(range(len(s)), key=lambda k: s[k][1])]["id"]
                else:
                    reply_to = rule_baseline({**m, "text": "ㅇㅋ"}, recent)["reply_to"]  # 규칙과 같은 대상 고르기
            preds[key] = {"reaction": reaction, "reply_to": reply_to}
    return preds


# ---------------------------------------------------------------- 점수

def score(dialogs: list[dict], preds: dict[tuple[str, str], dict]) -> dict:
    confusion = Counter()  # (정답, 예측)
    target = Counter()  # 대상 평가: total, correct, out_of_window
    errors = []
    for d in dialogs:
        for m, recent in cases(d):
            p = preds[(d["id"], m["id"])]
            gold = m.get("reaction")
            confusion[(gold, p["reaction"])] += 1
            if gold != p["reaction"]:
                errors.append({"dialog": d["id"], "id": m["id"], "text": m["text"], "gold": gold,
                               "pred": p["reaction"], "kind": "label"})
            if gold in REPLY_KINDS and not m.get("user_reply_to"):
                target["total"] += 1
                if m.get("reply_to") is not None and m["reply_to"] not in {r["id"] for r in recent}:
                    target["out_of_window"] += 1
                if p.get("reply_to") == m.get("reply_to"):
                    target["correct"] += 1
                elif gold == p["reaction"]:
                    errors.append({"dialog": d["id"], "id": m["id"], "text": m["text"], "gold": m.get("reply_to"),
                                   "pred": p.get("reply_to"), "kind": "target"})
    total = sum(confusion.values())
    correct = sum(v for (g, p), v in confusion.items() if g == p)
    per_label = {}
    for lab in LABELS:
        g = sum(v for (gg, _), v in confusion.items() if gg == lab)
        hit = confusion[(lab, lab)]
        pred_n = sum(v for (_, pp), v in confusion.items() if pp == lab)
        per_label[lab] = {"정답 수": g, "맞힘": hit, "틀림": g - hit,
                          "재현율": hit / g if g else None, "정밀도": hit / pred_n if pred_n else None}
    return {
        "메시지": total,
        "라벨 정확도": correct / total if total else None,
        "라벨별": per_label,
        "혼동": {f"{g}→{p}": v for (g, p), v in sorted(confusion.items()) if g != p},
        "혼동표": {g: {p: confusion[(g, p)] for p in LABELS} for g in LABELS},
        "대상 평가 수": target["total"],
        "대상 정확도": target["correct"] / target["total"] if target["total"] else None,
        "대상이 최근 메시지 밖": target["out_of_window"],
        "errors": errors,
    }


def report(s: dict, name: str, examples: int = 2) -> str:
    pct = lambda x: "-" if x is None else f"{x * 100:.1f}%"  # noqa: E731
    lines = [f"## 반응 분류 평가 ({name})", "",
             f"- 메시지 {s['메시지']}개, 라벨 정확도 {pct(s['라벨 정확도'])}",
             f"- 대상 정확도 {pct(s['대상 정확도'])} (답장 없는 동의, 반대, 확인 {s['대상 평가 수']}개,"
             f" 그중 정답 대상이 최근 메시지 밖 {s['대상이 최근 메시지 밖']}개)", "",
             "### 라벨별", "",
             "| 라벨 | 정답 수 | 맞힘 | 틀림 | 재현율 | 정밀도 |", "| --- | --- | --- | --- | --- | --- |"]
    for lab, v in s["라벨별"].items():
        lines.append(f"| {lab} | {v['정답 수']} | {v['맞힘']} | {v['틀림']} | {pct(v['재현율'])} | {pct(v['정밀도'])} |")

    lines += ["", "### 혼동표 (행: 정답, 열: 예측)", "",
              "| 정답 \\ 예측 | " + " | ".join(LABELS) + " |", "| --- |" + " --- |" * len(LABELS)]
    for g in LABELS:
        row = s["혼동표"][g]
        lines.append(f"| {g} | " + " | ".join(f"**{row[p]}**" if p == g else str(row[p]) for p in LABELS) + " |")

    top = sorted(s["혼동"].items(), key=lambda kv: -kv[1])[:5]
    if top and examples:
        lines += ["", "### 많이 틀린 것과 예시"]
        for pair, n in top:
            g, p = pair.split("→")
            lines.append(f"- **{pair}** {n}개")
            shown = [e for e in s["errors"] if e["kind"] == "label" and e["gold"] == g and e["pred"] == p][:examples]
            lines += [f"  - [{e['dialog']} {e['id']}] {e['text'][:60]}" for e in shown]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/test10")
    ap.add_argument("--model", choices=["rule", "claude", "local"], default="rule")
    ap.add_argument("--label-model", default=None, help="--model local: train_reaction 결과 폴더")
    ap.add_argument("--target-model", default=None, help="--model local: train_target 결과 폴더 (없으면 대상은 규칙)")
    ap.add_argument("--out", default=None, help="틀린 메시지 목록을 저장할 폴더 (기본: 데이터 폴더/eval_<model>)")
    a = ap.parse_args()

    folder = Path(a.data)
    dialogs = load_dialogs(folder)
    if a.model == "claude":
        preds = asyncio.run(run_claude(dialogs))
    elif a.model == "local":
        if not a.label_model:
            ap.error("--model local은 --label-model이 필요해요")
        preds = run_local(dialogs, a.label_model, a.target_model)
    else:
        preds = {(d["id"], m["id"]): rule_baseline(m, recent) for d in dialogs for m, recent in cases(d)}
    s = score(dialogs, preds)
    print(report(s, f"{a.model}, {folder}, 대화 {len(dialogs)}개"))

    out = Path(a.out) if a.out else folder / f"eval_{a.model}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "errors.jsonl").open("w", encoding="utf-8") as f:
        for e in s["errors"]:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    (out / "report.md").write_text(report(s, a.model), encoding="utf-8")
    print(f"\n틀린 메시지 {len(s['errors'])}개 → {out / 'errors.jsonl'}")


if __name__ == "__main__":
    main()
