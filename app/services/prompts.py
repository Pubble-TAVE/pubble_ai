"""task별 user 프롬프트. 선생 LLM(Claude)과 자체 모델(Qwen3-1.7B)이 같은 프롬프트를 쓴다.

학습 데이터의 입력도 이 형식 그대로 만든다 (형식이 다르면 학습한 게 안 맞음).
작성 기준과 예시는 선생에게만 system으로 붙인다 (teacher_guides.py).
"""
import json
from datetime import date

from app.schemas.board import BoardResponse
from app.schemas.common import AssignedTodo, Member, Message

_WEEKDAY_KO = "월화수목금토일"

SYSTEM = """너는 팀 채팅방의 회의 진행 도우미 Pubble이다.
규칙:
- 대화와 현황판에 있는 내용만 쓴다. 없는 사실, 숫자, 담당자, 날짜를 지어내지 않는다.
- 근거(evidence)에는 입력에 있는 ID만 쓴다.
- 반드시 지정된 JSON 형식 하나만 출력한다."""


def fmt_date(d: date) -> str:
    return f"{d.isoformat()} ({_WEEKDAY_KO[d.weekday()]})"


def fmt_messages(messages: list[Message], members: list[Member]) -> str:
    names = {m.id: m.name for m in members}
    lines = []
    for m in messages:
        who = names.get(m.member_id, "알 수 없음")
        reply = f" (↩ {m.user_reply_to}에 답장)" if m.user_reply_to else ""
        lines.append(f"[{m.id}] {who} ({m.sent_at.strftime('%m/%d %H:%M')}){reply}: {m.text}")
    return "\n".join(lines) if lines else "(없음)"


def fmt_members(members: list[Member]) -> str:
    return "\n".join(f"- {m.id}: {m.name}" for m in members)


def _namer(members: list[Member] | None):
    """팀원 ID(u2)를 이름(서연)으로. 이미 이름이거나 모르는 값은 그대로 (학습 데이터와 같은 모양이 되게)."""
    names = {m.id: m.name for m in members or []}
    return lambda v: names.get(v, v)


def fmt_board(board: BoardResponse, members: list[Member] | None = None) -> str:
    """현황판을 칸별로. 항목 ID는 근거로 씀. 사람은 이름으로 보여줌."""
    name = _namer(members)
    labels = {"common": "일치", "split": "불일치", "new": "신규", "need_check": "확인 필요", "todos": "할 일"}
    out = []
    for key, label in labels.items():
        items = getattr(board, key)
        out.append(f"[{label}]")
        if not items:
            out.append("(없음)")
        for i in items:
            people = ", ".join(name(p.name) for p in i.people)
            line = f"- {i.id}: {i.text} ({people})"
            if i.opponents:
                line += f" vs 반대 ({', '.join(name(p.name) for p in i.opponents)})"
            if i.owner:
                line += f" / 담당 {name(i.owner)}" + (f", 마감 {i.due}" if i.due else "")
            out.append(line)
    return "\n".join(out)


def structure(agenda, form, members, message, recent, open_items, now: date) -> str:
    name = _namer(members)
    items = "\n".join(f"- {o.id}: {o.text} ({name(o.speaker)})" for o in open_items) or "(없음)"
    return f"""[task] structure
안건: {agenda}{f" ({form})" if form else ""}
기준 날짜: {fmt_date(now)}
팀원:
{fmt_members(members)}
답이 아직 없는 질문·요청:
{items}
앞 메시지:
{fmt_messages(recent, members)}
새 메시지:
{fmt_messages([message], members)}

새 메시지를 의견 단위(포인트)로 나눈다. 포인트가 없으면 빈 목록.
- type: 제안 / 의견 / 질문 / 요청 / 정보 / 할 일
- stance: text가 가리키는 안에 대한 말한 사람의 입장 (찬성 / 반대 / 조건부 / 없음)
- target: 무엇에 대한 말인지 주제 텍스트. 질문·요청은 받는 사람 이름 또는 "전원"
- 할 일이면 owner(팀원 ID), due_text(마감 원문 표현), due(YYYY-MM-DD)
- 할 일 evidence: 무슨 일인지 나온 부탁·제안 메시지와 맡겠다고 한 메시지를 함께 넣는다 (앞 메시지에 있으면 그 ID도)
- answer_to: 위 '답이 아직 없는 질문·요청' 중 이 포인트가 답한 것의 ID, 아니면 null
출력 형식:
{{"points": [{{"text": "...", "type": "...", "stance": "...", "reason": "..." 또는 null, "target": "..." 또는 null, "owner": "..." 또는 null, "due_text": "..." 또는 null, "due": "YYYY-MM-DD" 또는 null, "answer_to": "..." 또는 null, "evidence": ["msg_id"]}}]}}"""


def summary(agenda: str, board: BoardResponse, members: list[Member] | None = None) -> str:
    return f"""[task] summary
안건: {agenda}
현황판:
{fmt_board(board, members)}

지금 어디까지 왔고 무엇이 걸려 있는지 2~3문장으로 쓴다. evidence는 현황판 항목 ID.
출력 형식:
{{"sentences": [{{"text": "...", "evidence": ["항목 ID"]}}]}}"""


VOTE_ID = "vote"  # 결론의 근거로 쓰는 투표 결과 ID (메시지 ID 자리에 씀)


def vote_counts(result: dict[str, int]) -> str:
    """표가 많은 순서로 "링크업 4표, 잇다 1표"."""
    return ", ".join(f"{k} {v}표" for k, v in sorted(result.items(), key=lambda x: -x[1]))


def fmt_vote(result: dict[str, int] | None) -> str:
    return f"[{VOTE_ID}] {vote_counts(result)}" if result else "(없음)"


def conclusion(agenda, members, board: BoardResponse, messages, base_date: date,
               existing_todos: list[AssignedTodo], vote_result: dict[str, int] | None = None,
               previous_draft: dict | None = None, revision_request: str | None = None) -> str:
    existing = (
        "\n".join(f"- {t.id}: {t.task} (담당 {', '.join(t.owner_ids)}, 마감 {t.due})" for t in existing_todos)
        or "(없음)"
    )
    revision = ""
    if previous_draft is not None and revision_request:
        revision = f"""
이전 결론 초안:
{json.dumps(previous_draft, ensure_ascii=False, default=str)}
수정 요청:
{revision_request}
수정 요청한 부분만 고치고 나머지는 이전 초안 그대로 쓴다. 고친 부분도 근거 메시지 ID를 단다.
"""
    return f"""[task] conclusion
안건: {agenda}
기준 날짜: {fmt_date(base_date)}
팀원:
{fmt_members(members)}
현황판:
{fmt_board(board, members)}
이미 할당된 할 일 (다시 등록하지 않음, 결론에 나오면 existing_todo_id로 표시):
{existing}
근거 메시지:
{fmt_messages(messages, members)}
마감된 투표 결과:
{fmt_vote(vote_result)}
{revision}
쓸 것:
- decision: 합의된 결론. title은 결정 한 줄, summary는 결정을 설명하는 한 문장. 합의가 없으면 null.
- reasons: 이렇게 정한 이유 1~3개. text는 이유 한 문장, tag는 짧은 분류(일정, 비용 등),
  quote_id는 그 이유를 가장 잘 보여주는 근거 메시지 ID 하나. 결정이 없으면 빈 목록.
- other_opinions: 결정과 다른 의견. title은 한 줄, quote_id는 그 의견을 말한 메시지 ID 하나.
- todos: 담당자가 정해진 할 일. 합의된 행동 제안("~하면 어떨까요?")도 할 일로 뽑는다.
  owner_ids는 담당 팀원 ID 목록 (여러 명이 같이 맡으면 여러 개). due_text는 마감 원문 표현, due는 YYYY-MM-DD 또는 null.
  담당자가 없는 일은 todos가 아니라 open_issues에 쓴다.
  할 일 evidence에는 무슨 일인지 나온 부탁·제안 메시지와 맡겠다고 한 메시지를 함께 넣는다.
- open_issues: 정해지지 않은 것.
- phases: 논의가 거쳐 온 단계 2~4개, 시간 순서. title은 단계 이름(문제 정의, 조사 설계 등).
- next_agendas: 다음 안건 추천 최대 3개. 현황판 [확인 필요], [불일치], 반응이 없던 [신규]에서 고르고
  title은 질문 문장("~할까?"), description은 왜 다음 안건인지 한 문장, tag는 그 칸 이름(확인 필요 / 불일치 / 신규).
evidence와 quote_id는 근거 메시지 ID (투표 결과가 근거면 evidence에 "{VOTE_ID}").
출력 형식:
{json.dumps({"decision": {"title": "...", "summary": "...", "evidence": ["msg_id"]},
             "reasons": [{"text": "...", "tag": "...", "quote_id": "msg_id", "evidence": ["msg_id"]}],
             "other_opinions": [{"title": "...", "quote_id": "msg_id", "evidence": ["msg_id"]}],
             "todos": [{"task": "...", "owner_ids": ["..."], "due_text": "...", "due": "YYYY-MM-DD",
                        "evidence": ["msg_id"], "existing_todo_id": None}],
             "open_issues": [{"text": "...", "evidence": ["msg_id"]}],
             "phases": [{"title": "...", "evidence": ["msg_id"]}],
             "next_agendas": [{"title": "...", "description": "...", "tag": "...", "evidence": ["msg_id"]}]},
            ensure_ascii=False)}
(decision은 합의가 없으면 null, due_text와 due는 없으면 null)"""
