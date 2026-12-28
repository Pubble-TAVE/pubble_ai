"""라벨 끝난 대화 → 학습 데이터 (프롬프트, 정답 쌍). 대화 파일은 읽기만 한다.

- 구조화: 짧은 형식 (app/services/short_format.py). 정답은 선생 원문(raw)이 아니라 고친 points
- 상황 요약: 서비스 프롬프트와 JSON 그대로 (prompts.summary)
- 입력은 저장된 프롬프트를 자르지 않고 서비스와 같은 함수로 다시 만든다.
  다시 만든 원래 프롬프트가 저장된 것과 다르면 ValueError (라벨과 입력이 어긋난 것).
  구조화의 고정 지시문은 비교하지 않는다 (실제 로그는 지시문이 바뀌기 전에 라벨링함)
"""
import json
import random
import re
from collections import Counter

from app.schemas.board import BoardResponse
from app.schemas.common import Member
from app.schemas.write import OpenItem
from app.services import prompts, short_format
from pipeline.label import to_messages

RECENT_N = 5  # label_dialog와 같음
_OPEN_ITEM = re.compile(r"^- (\S+): (.*) \(([^()]*)\)$", re.M)
_BOARD_ID = re.compile(r"^- (\S+): ", re.M)


def _open_items(user: str) -> list[OpenItem]:
    block = user.split("답이 아직 없는 질문·요청:\n", 1)[1].split("\n앞 메시지:\n", 1)[0]
    return [OpenItem(id=i, text=t, speaker=s) for i, t, s in _OPEN_ITEM.findall(block)]


def _example(system: str, user: str, answer: str, **meta) -> dict:
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                         {"role": "assistant", "content": answer}], **meta}


def structure_examples(d: dict, skipped: Counter, clean: bool = True) -> list[dict]:
    """clean이면 입력만 보고는 쓸 수 없는 정답을 뺀다 (시험지는 정답을 그대로 두려고 False)."""
    order = d["order"]
    members = [Member(id=m["id"], name=m["name"]) for m in order["members"]]
    msgs = to_messages(d["dialog"])
    by_id = {m.id: m for m in msgs}
    out = []
    for i, m in enumerate(msgs):
        entry = d["labels"]["structure"].get(m.id)
        if entry is None or entry.get("problems"):
            continue
        recent = msgs[max(0, i - RECENT_N):i]
        if m.user_reply_to in by_id and m.user_reply_to not in {r.id for r in recent}:
            recent = [by_id[m.user_reply_to], *recent]
        items = _open_items(entry["user"])
        base = m.sent_at.date()
        args = (order["agenda"], order["form"], members, m, recent, items, base)
        if short_format.without_guide(prompts.structure(*args)) != short_format.without_guide(entry["user"]):
            raise ValueError(f"{order['id']} {m.id}: 저장된 프롬프트와 다름")
        points = entry["points"]
        if clean:
            # 새 메시지가 근거에 없으면 앞 메시지 내용을 잘못 붙인 포인트 (label.py와 같은 기준)
            kept = [p for p in points if m.id in p["evidence"]]
            skipped["새 메시지가 근거에 없는 포인트"] += len(points) - len(kept)
            seen = {m.id, *(r.id for r in recent), *(o.id.rsplit("-", 1)[0] for o in items)}
            open_ids = {o.id for o in items}
            if any(set(p["evidence"]) - seen or (p.get("answer_to") and p["answer_to"] not in open_ids) for p in kept):
                skipped["입력에 없는 ID를 쓴 구조화"] += 1
                continue
            if points and not kept:  # 포인트가 있던 메시지를 "없음"으로 가르치지 않음
                skipped["포인트가 다 빠진 구조화"] += 1
                continue
            points = kept
        out.append(_example(short_format.SYSTEM, short_format.structure_user(*args),
                            short_format.encode(points, m.id, base),
                            task="structure", dialog=order["id"], at=m.id, base=base.isoformat()))
    return out


def summary_examples(d: dict, skipped: Counter) -> list[dict]:
    order, out = d["order"], []
    for s in d["labels"]["summaries"]:
        if prompts.summary(order["agenda"], BoardResponse.model_validate(s["board"])) != s["user"]:
            raise ValueError(f"{order['id']} 요약 {s['at']}: 저장된 프롬프트와 다름")
        answer = json.loads(s["raw"])
        ids = set(_BOARD_ID.findall(s["user"]))
        if any(set(x["evidence"]) - ids for x in answer["sentences"]):
            skipped["근거 ID가 틀린 요약"] += 1
            continue
        out.append(_example(prompts.SYSTEM, s["user"], json.dumps(answer, ensure_ascii=False),
                            task="summary", dialog=order["id"], at=s["at"]))
    return out


def split_dialogs(dialogs: list[dict], n_valid: int, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """(학습용, 점검용). 대화 단위로 나누고, 회의 형태 비율을 맞춘다."""
    groups: dict[str, list[dict]] = {}
    for d in sorted(dialogs, key=lambda d: d["order"]["id"]):
        groups.setdefault(d["order"]["form"], []).append(d)
    rng = random.Random(seed)
    # 형태마다 고르게 퍼지도록 순서를 매겨 앞에서 n_valid개
    ranked = []
    for form in sorted(groups):
        g = groups[form]
        rng.shuffle(g)
        ranked += [((k + 0.5) / len(g), form, d) for k, d in enumerate(g)]
    ranked.sort(key=lambda x: x[:2])
    return [d for *_, d in ranked[n_valid:]], [d for *_, d in ranked[:n_valid]]
