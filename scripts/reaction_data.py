"""반응 분류 학습 데이터 만들기 (실험용, exp/reaction-train).

    python -m scripts.reaction_data data/raw/<폴더>          (기본 저장 위치: <폴더>/reaction_data/)

대화 파일(dlg_*.json)을 두 종류 예시로 바꾼다. 데이터 내용이 바뀌어도 형식(make_dialogs)이 같으면 그대로 쓴다.
- label: (앞 메시지, 이번 메시지) → 내용 있음 / 동의 / 반대 / 확인 / 잡담
- target: (앞 메시지 하나, 이번 메시지) → 그 메시지가 반응 대상이면 1, 아니면 0
  동의, 반대, 확인 중 답장(user_reply_to)이 없고 정답 대상이 앞 메시지 안에 있는 것만 (답장이면 대상이 이미 정해져 있음)
대화 단위로 train / val을 나눈다 (같은 대화의 메시지가 양쪽에 섞이면 점수가 부풀어서).
형식 검사에 걸린 대화와 익명 메시지는 뺀다 (평가 스크립트 eval_reaction과 같은 규칙).
"""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

from scripts.eval_reaction import LABELS, RECENT_N, load_dialogs

LABEL_CONTEXT = 3  # 라벨 모델에 넣을 앞 메시지 수
REPLY_KINDS = {"동의", "반대", "확인"}


def line(m: dict, names: dict) -> str:
    return f"{names.get(m['speaker'], m['speaker'])}: {m['text']}"


def label_examples(dialog: dict, context_n: int = LABEL_CONTEXT) -> list[dict]:
    names = {x["id"]: x["name"] for x in dialog["members"]}
    msgs = dialog["messages"]
    by_id = {m["id"]: m for m in msgs}
    out = []
    for i, m in enumerate(msgs):
        if m.get("anonymous") or m.get("reaction") not in LABELS:
            continue
        context = [line(x, names) for x in msgs[max(0, i - context_n):i]]
        text = line(m, names)
        replied = by_id.get(m.get("user_reply_to") or "")
        if replied:  # 답장 기능을 쓴 메시지: 어느 말에 답했는지 같이 보여 줌 (서비스 프롬프트의 ↩ 표시와 같은 뜻)
            text = f"↩ {line(replied, names)}\n{text}"
        out.append({"dialog": dialog["id"], "id": m["id"], "context": "\n".join(context), "text": text,
                    "label": m["reaction"]})
    return out


def target_examples(dialog: dict, recent_n: int = RECENT_N) -> tuple[list[dict], int]:
    """(예시, 정답 대상이 앞 메시지 밖이라 뺀 수)."""
    names = {x["id"]: x["name"] for x in dialog["members"]}
    msgs = dialog["messages"]
    out, outside = [], 0
    for i, m in enumerate(msgs):
        if m.get("anonymous") or m.get("reaction") not in REPLY_KINDS or m.get("user_reply_to"):
            continue
        recent = msgs[max(0, i - recent_n):i]
        if m.get("reply_to") not in {x["id"] for x in recent}:
            outside += 1
            continue
        for k, c in enumerate(recent):
            out.append({"dialog": dialog["id"], "id": m["id"], "candidate_id": c["id"],
                        "distance": len(recent) - k,  # 바로 앞이면 1
                        "candidate": line(c, names), "text": line(m, names), "label": int(c["id"] == m["reply_to"])})
    return out, outside


def split_dialogs(ids: list[str], val_ratio: float, seed: int) -> set[str]:
    """val로 쓸 대화 ID."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return set(ids[:math.ceil(len(ids) * val_ratio)]) if val_ratio > 0 else set()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="대화 폴더 (dlg_*.json)")
    ap.add_argument("--out", default=None, help="저장 폴더 (기본: <data>/reaction_data)")
    ap.add_argument("--val", type=float, default=0.2, help="val로 쓸 대화 비율 (0이면 전부 train)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    folder = Path(a.data)
    dialogs = load_dialogs(folder)
    val_ids = split_dialogs([d["id"] for d in dialogs], a.val, a.seed)
    out = Path(a.out) if a.out else folder / "reaction_data"
    out.mkdir(parents=True, exist_ok=True)

    rows = {"label_train": [], "label_val": [], "target_train": [], "target_val": []}
    outside = 0
    for d in dialogs:
        part = "val" if d["id"] in val_ids else "train"
        rows[f"label_{part}"] += label_examples(d)
        t, o = target_examples(d)
        rows[f"target_{part}"] += t
        outside += o
    for name, r in rows.items():
        write_jsonl(out / f"{name}.jsonl", r)

    print(f"대화 {len(dialogs)}개 (val {len(val_ids)}개) → {out}")
    for part in ("train", "val"):
        c = Counter(r["label"] for r in rows[f"label_{part}"])
        print(f"label_{part}: {sum(c.values())}개 | " + ", ".join(f"{k} {c[k]}" for k in LABELS))
        t = rows[f"target_{part}"]
        print(f"target_{part}: 메시지 {len({(r['dialog'], r['id']) for r in t})}개, 후보 쌍 {len(t)}개")
    print(f"정답 대상이 앞 메시지 {RECENT_N}개 밖이라 뺀 반응: {outside}개")


if __name__ == "__main__":
    main()
