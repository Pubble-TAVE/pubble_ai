"""구조화의 짧은 형식 (자체 모델용). 모델이 읽고 쓰는 글자를 줄여 CPU에서 빨리 돌린다 (목표: p90 10초).

- 출력: JSON 대신 포인트마다 한 줄. decode()가 원래 JSON 모양({"points": [...]})으로 되돌린다.
    유형|입장|내용|주제|이유=..|담당=u2|마감=금요일까지|날짜=2026-12-13|답=msg_3-1|근거=msg_3,msg_5
  - 앞 3칸은 항상 있고, 주제는 있을 때만. 나머지는 값이 있을 때만 이름을 붙여 쓴다.
  - 근거가 새 메시지 하나뿐이면 생략. 담당, 마감, 날짜는 할 일에만.
  - 날짜는 dates.py가 마감 원문으로 계산하지 못할 때만 ("주말까지"). 포인트가 없으면 "없음".
- 입력: 매번 같은 지시문은 system에 둔다 (llama-server가 한 번 읽고 재사용). user에는 바뀌는 내용만.
  앞 메시지가 길면 잘라서 입력 길이를 제한한다. 새 메시지는 자르지 않는다.
- 학습 데이터(pipeline/train_data.py)와 서비스가 이 파일을 같이 쓴다. 형식을 바꾸면 다시 학습해야 한다.
"""
from datetime import date

from app.schemas.common import Member, Message
from app.schemas.write import OpenItem
from app.services import prompts
from app.services.dates import resolve_due

NONE = "없음"
MAX_USER_CHARS = 1000  # 700토큰 안쪽 (한국어 1토큰 = 1.7자쯤, system 제외). 임시
_CUTS = (300, 200, 150, 100, 70, 50, 30)  # 앞 메시지 하나의 최대 글자 수. 한도에 들어올 때까지 줄여 봄

_KEYS = {"이유": "reason", "담당": "owner", "마감": "due_text", "날짜": "due", "답": "answer_to", "근거": "evidence"}
_FIELDS = ("text", "type", "stance", "reason", "target", "owner", "due_text", "due", "answer_to", "evidence")

SYSTEM = """너는 팀 채팅방의 회의 진행 도우미 Pubble이다.
새 메시지를 의견 단위(포인트)로 나눠 한 줄에 하나씩 쓴다. 대화에 없는 내용은 지어내지 않는다.
형식: 유형|입장|내용|주제
- 유형: 제안, 의견, 질문, 요청, 정보, 할 일
- 입장: 찬성, 반대, 조건부, 없음
- 있을 때만 뒤에 붙임: |이유=|담당=팀원 ID|마감=원문 표현|날짜=YYYY-MM-DD|답=답한 질문·요청 ID|근거=메시지 ID들(새 메시지뿐이면 생략)
- 포인트가 없으면: 없음"""


# ---------- 입력 ----------
def without_guide(prompt: str) -> str:
    """prompts.structure에서 뒤쪽의 고정 지시문을 뺀 것."""
    return prompt.split("\n\n새 메시지를 의견 단위(포인트)로 나눈다.")[0]


def structure_user(agenda: str, form: str | None, members: list[Member], message: Message, recent: list[Message],
                   open_items: list[OpenItem], now: date, max_chars: int = MAX_USER_CHARS) -> str:
    user = without_guide(prompts.structure(agenda, form, members, message, recent, open_items, now))
    for cut in _CUTS:
        if len(user) <= max_chars:
            break
        short = [m.model_copy(update={"text": m.text[:cut] + "…"}) if len(m.text) > cut else m for m in recent]
        user = without_guide(prompts.structure(agenda, form, members, message, short, open_items, now))
    return user


# ---------- 출력 ----------
def _clean(v) -> str:
    """칸 구분(|)과 줄바꿈이 값에 섞이지 않게."""
    return " ".join(str(v).replace("|", "/").split())


def encode(points: list[dict], message_id: str, base: date) -> str:
    """포인트 목록 → 짧은 형식."""
    lines = []
    for p in points:
        cells = [p["type"], p["stance"], _clean(p["text"])]
        if p.get("target"):
            cells.append(_clean(p["target"]))
        extra = {"이유": p.get("reason"), "답": p.get("answer_to")}
        if p["type"] == "할 일":
            extra["담당"], extra["마감"] = p.get("owner"), p.get("due_text")
            if p.get("due") and resolve_due(p.get("due_text"), base) is None:
                extra["날짜"] = p["due"]
        if p["evidence"] != [message_id]:
            extra["근거"] = ",".join(p["evidence"])
        cells += [f"{k}={_clean(extra[k])}" for k in _KEYS if extra.get(k)]
        lines.append("|".join(cells))
    return "\n".join(lines) or NONE


def decode(raw: str, message_id: str, base: date) -> dict:
    """짧은 형식 → {"points": [...]}. 못 읽는 줄이 있으면 ValueError (다시 쓰기).

    값이 맞는지(type, stance, ID)는 여기서 보지 않는다. writer가 JSON일 때와 똑같이 확인한다.
    """
    lines = [x.strip() for x in raw.strip().splitlines() if x.strip()]
    if not lines:
        raise ValueError("빈 출력")
    if lines == [NONE]:
        return {"points": []}
    points = []
    for line in lines:
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 3 or not cells[2]:
            raise ValueError(f"칸이 모자람: {line}")
        p = dict.fromkeys(_FIELDS)
        p["type"], p["stance"], p["text"] = cells[:3]
        p["evidence"] = [message_id]
        for i, c in enumerate(cells[3:]):
            key, eq, value = c.partition("=")
            if eq and key in _KEYS:
                p[_KEYS[key]] = value or None
            elif i == 0:
                p["target"] = c or None
            else:
                raise ValueError(f"모르는 칸: {c}")
        if isinstance(p["evidence"], str):
            p["evidence"] = [e.strip() for e in p["evidence"].split(",") if e.strip()]
        p["evidence"] = p["evidence"] or [message_id]
        due = resolve_due(p["due_text"], base)
        if due:
            p["due"] = due.isoformat()
        points.append(p)
    return {"points": points}
