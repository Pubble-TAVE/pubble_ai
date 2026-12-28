import asyncio

from app.main import app
from app.schemas.common import Source
from app.schemas.write import ConclusionRequest, StructureRequest, SummaryRequest
from app.services.writer import Writer
from tests.conftest import BOARD, MEMBERS, SCOPE, FakeLLM, msg, item

SEORYEON = ("저도 정리해봤는데요\n- 일정이 빠듯한 건 동의합니다\n"
            "- 근데 놓친 내용 요약은 빼면 아쉬워요\n- 시안은 제가 금요일까지 1차 올릴게요")


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


# ---------- 구조화 ----------
def structure_body(**kw):
    body = {
        **SCOPE, "agenda_title": "MVP 범위 줄이기", "agenda_form": "선택", "members": MEMBERS,
        "message": msg("msg_4", "u2", SEORYEON),
        "recent_messages": [msg("msg_3", "u1", "디자인 시안은 언제쯤 나올까요?")],
        "open_items": [{"id": "msg_3-1", "text": "디자인 시안 언제 나오나", "speaker": "지민"}],
        "now": "2026-11-24",
    }
    body.update(kw)
    return body


def p(text, type_, stance, **kw):
    return {"text": text, "type": type_, "stance": stance, "reason": None, "target": None, "owner": None,
            "due_text": None, "due": None, "answer_to": None, "evidence": ["msg_4"], **kw}


def test_structure_rules(client, llm):
    llm.queue("structure", {"points": [
        p("12/11 일정이 빠듯함", "의견", "찬성", target="일정"),
        p("놓친 내용 요약 빼기", "의견", "반대", target="놓친 내용 요약"),
        p("디자인 시안 1차", "할 일", "없음", owner="u2", due_text="금요일까지", due="2026-11-30",
          answer_to="msg_3-1"),
        p("없는 근거", "정보", "없음", evidence=["msg_99"]),
    ]})
    r = client.post("/write/structure", json=structure_body()).json()
    pts = r["points"]
    assert r["status"] == "ok"
    assert [x["id"] for x in pts] == ["msg_4-1", "msg_4-2", "msg_4-3"]  # 포인트 ID는 코드가 붙임
    assert pts[2]["due"] == "2026-11-27"  # 금요일까지 = 11/27 (LLM 날짜보다 규칙 우선)
    assert pts[2]["answer_to"] == "msg_3-1"
    assert pts[0]["owner"] is None  # 할 일이 아니면 담당자 없음


def test_structure_answer_to_only_open_items(client, llm):
    llm.queue("structure", {"points": [p("시안 금요일", "정보", "없음", answer_to="msg_1-9")]})
    r = client.post("/write/structure", json=structure_body()).json()
    assert r["points"][0]["answer_to"] is None  # open_items에 없는 ID는 버림


def test_structure_todo_without_owner_is_request(client, llm):
    llm.queue("structure", {"points": [p("자료 찾기", "할 일", "없음", owner=None, target="전원")]})
    r = client.post("/write/structure", json=structure_body()).json()
    assert r["points"][0]["type"] == "요청"  # 맡은 사람이 없으면 요청


def test_structure_empty_is_ok(client, llm):
    llm.queue("structure", {"points": []})  # 진행 발언, 꼬리 줄
    r = client.post("/write/structure", json=structure_body(message=msg("msg_4", "u2", "자유롭게 의견 주세요"))).json()
    assert r["status"] == "ok" and r["points"] == []


def test_structure_bad_value_retries_then_fails(client, llm):
    llm.queue("structure", {"points": [p("x", "반대함", "찬성")]}, "JSON 아님")
    r = client.post("/write/structure", json=structure_body()).json()
    assert r["status"] == "failed" and r["attempts"] == 2


def test_structure_prompt_shows_reply(client, llm):
    llm.queue("structure", {"points": []})
    body = structure_body(message=msg("msg_6", "u3", "점 표시만 해도 충분할 듯요", reply="msg_3"))
    client.post("/write/structure", json=body)
    assert "(↩ msg_3에 답장)" in llm.calls[0]
    assert "msg_3-1: 디자인 시안 언제 나오나" in llm.calls[0]  # 답이 없는 질문 목록


def write(kind, body):
    """요약, 결론의 글쓰기 규칙은 Writer로 바로 확인 (공개 주소는 state를 받음: test_process 참고)."""
    req = SummaryRequest(**body) if kind == "summary" else ConclusionRequest(**body)
    return asyncio.run(getattr(app.state.writer, kind)(req)).model_dump(mode="json")


# ---------- 상황 요약 ----------
def summary_body():
    return {**SCOPE, "agenda_title": "MVP 범위 줄이기", "board": BOARD}


def test_summary_evidence_is_board_items(client, llm):
    llm.queue("summary", {"sentences": [
        {"text": "MVP 범위를 줄이자는 데는 의견이 모였어요.", "evidence": ["c1"]},
        {"text": "놓친 내용 요약을 뺄지는 의견이 갈려 있어요.", "evidence": ["c3", "c99"]},
        {"text": "없는 항목", "evidence": ["c99"]},
    ]})
    r = write("summary", summary_body())
    assert r["status"] == "ok"
    assert [s["evidence"] for s in r["sentences"]] == [["c1"], ["c3"]]  # 현황판에 없는 ID는 버림
    assert "c3: 놓친 내용 요약 빼기 (지민) vs 반대 (서연)" in llm.calls[0]


def test_summary_failed(client, llm):
    llm.queue("summary", "깨짐", "또 깨짐")
    r = write("summary", summary_body())
    assert r["status"] == "template"  # 못 쓰면 현황판으로 템플릿 대체
    assert r["sentences"] and all(s["evidence"] for s in r["sentences"])


def test_summary_empty_board_skipped(client, llm):
    empty = {k: [] for k in ("common", "split", "new", "need_check", "todos")}
    r = write("summary", {**summary_body(), "board": empty})
    assert r["status"] == "skipped" and not llm.calls


# ---------- 결론 ----------
def conclusion_body():
    return {
        **SCOPE, "agenda_title": "MVP 범위 줄이기", "members": MEMBERS, "board": BOARD,
        "evidence_messages": [
            msg("msg_3", "u1", "결론적으로 범위를 줄이는 게 맞다고 봅니다"),
            msg("msg_4", "u2", "시안은 제가 금요일까지 1차 올릴게요"),
            msg("msg_9", "u1", "토요일까지 각자 파트별로 정리해서 오면 어떨까요?"),
            msg("msg_10", "u2", "좋아요"),
        ],
        "base_date": "2026-11-25",
        "existing_todos": [{"id": "t1", "task": "디자인 시안 1차", "owner_ids": ["u2"], "due": "2026-11-27"}],
    }


def test_conclusion_rules(client, llm):
    llm.queue("conclusion", {
        "decision": {"title": "MVP 범위 축소로 결정", "summary": "일정이 빠듯해요.", "evidence": ["msg_3"]},
        "todos": [
            {"task": "디자인 시안 1차", "owner_ids": ["u2"], "due_text": "금요일까지", "due": None,
             "evidence": ["msg_4"], "existing_todo_id": "t1"},
            {"task": "파트별 정리 공유", "owner_ids": ["u1"], "due_text": "토요일까지", "due": None,
             "evidence": ["msg_9", "msg_10"], "existing_todo_id": None},
            {"task": "견적 받기", "owner_ids": [], "due_text": None, "due": None, "evidence": ["msg_3"],
             "existing_todo_id": None},
        ],
        "open_issues": [{"text": "놓친 내용 요약 포함 여부 미정", "evidence": ["msg_4"]}],
        "phases": [{"title": "범위 축소 제안", "evidence": ["msg_3"]}],
    })
    r = write("conclusion", conclusion_body())
    d = r["draft"]
    assert r["status"] == "ok"
    assert d["todos"][0]["existing_todo_id"] == "t1"  # 이미 할당된 할 일은 ID로 표시
    assert d["todos"][1]["due"] == "2026-11-28"  # 토요일까지
    assert len(d["todos"]) == 2
    assert {"놓친 내용 요약 포함 여부 미정", "견적 받기"} == {x["text"] for x in d["open_issues"]}


def test_conclusion_no_agreement(client, llm):
    llm.queue("conclusion", {"decision": None, "todos": [],
                             "open_issues": [{"text": "범위", "evidence": ["msg_3"]}], "phases": []})
    r = write("conclusion", conclusion_body())
    assert r["status"] == "ok" and r["draft"]["decision"] is None  # 합의 없음은 ok + decision null


def test_conclusion_failed_uses_template(client, llm):
    llm.queue("conclusion", "깨짐", "깨짐", "깨짐")
    r = write("conclusion", conclusion_body())
    assert r["status"] == "template" and r["draft"]["decision"] is None
    assert r["draft"]["todos"] or r["draft"]["open_issues"]  # 현황판 할 일, 미결로 채움


async def test_conclusion_uses_claude_even_when_local():
    local, claude = FakeLLM(Source.local), FakeLLM(Source.api)
    claude.queue("conclusion", {"decision": None, "todos": [],
                                "open_issues": [{"text": "범위", "evidence": ["msg_3"]}], "phases": []})
    from app.schemas.write import ConclusionRequest

    r = await Writer(local, claude, conclusion_client=claude).conclusion(ConclusionRequest(**conclusion_body()))
    assert r.source == "api" and not local.calls


# ---------- 대체 모델 ----------
async def test_fallback_to_claude():
    local, claude = FakeLLM(Source.local), FakeLLM(Source.api)
    local.queue("structure", "깨진 출력", "또 깨짐")
    claude.queue("structure", {"points": [p("12/11 일정이 빠듯함", "의견", "찬성")]})
    r = await Writer(local, claude, max_retries=1).structure(StructureRequest(**structure_body()))
    assert r.status == "ok" and r.source == "api" and r.attempts == 3


def test_prompts_show_names_not_member_ids(client, llm):
    """/process-message는 speaker·owner를 member_id로 넘긴다. 프롬프트에는 학습 데이터처럼 이름으로 보여야 함."""
    board = {**BOARD, "common": [item("c1", "MVP 범위 줄이기", ["u1", "u3"], evidence=["msg_3"])],
             "todos": [item("msg_4-4", "디자인 시안 1차", ["u2"], owner="u2", due="2026-11-27", evidence=["msg_4"])]}
    llm.queue("summary", {"sentences": [{"text": "범위를 줄이자는 데 의견이 모였어요.", "evidence": ["c1"]}]})
    write("summary", {**summary_body(), "board": board, "members": MEMBERS})
    assert "c1: MVP 범위 줄이기 (지민, 하준)" in llm.calls[0]
    assert "담당 서연" in llm.calls[0] and "u2" not in llm.calls[0]


async def test_conclusion_uses_closed_vote_result():
    """마감된 투표 결과가 프롬프트에 들어가고, 결정의 근거로 "vote"를 쓸 수 있음."""
    from app.schemas.write import ConclusionRequest
    claude = FakeLLM(Source.api)
    claude.queue("conclusion", {"decision": {"title": "링크업으로 결정", "summary": "투표로 정했어요.", "evidence": ["vote"]}, "todos": [],
                                "open_issues": [], "phases": []})
    body = {**conclusion_body(), "vote_result": {"잇다": 1, "링크업": 4}}
    r = await Writer(claude, claude, conclusion_client=claude).conclusion(ConclusionRequest(**body))
    assert "[vote] 링크업 4표, 잇다 1표" in claude.calls[0]
    assert r.draft.decision.title == "링크업으로 결정" and r.draft.decision.evidence == ["vote"]


async def test_conclusion_without_vote_drops_vote_evidence():
    from app.schemas.write import ConclusionRequest
    claude = FakeLLM(Source.api)
    claude.queue("conclusion", {"decision": {"title": "링크업으로 결정", "summary": "투표로 정했어요.", "evidence": ["vote"]}, "todos": [],
                                "open_issues": [], "phases": []})
    r = await Writer(claude, claude, conclusion_client=claude).conclusion(ConclusionRequest(**conclusion_body()))
    assert "마감된 투표 결과:\n(없음)" in claude.calls[0]
    assert r.draft.decision is None  # 투표가 없는데 vote를 근거로 쓰면 버림


# ---------- 12/22 피그마 기준 추가: 요약 시각, 결론 새 필드, 수정 요청 ----------
def test_summary_last_at_sorts_by_last_evidence_time(client, llm):
    llm.queue("summary", {"sentences": [
        {"text": "놓친 내용 요약을 뺄지는 의견이 갈려 있어요.", "evidence": ["c3"]},
        {"text": "MVP 범위를 줄이자는 데는 의견이 모였어요.", "evidence": ["c1"]},
    ]})
    body = {**summary_body(), "messages": [
        msg("msg_3", "u1", "범위 줄이죠", at="2026-11-24T21:00:00+09:00"),
        msg("msg_4", "u2", "요약은 빼면 아쉬워요", at="2026-11-24T21:05:00+09:00"),
        msg("msg_8", "u3", "찬성", at="2026-11-24T21:20:00+09:00"),
    ]}
    r = write("summary", body)
    # c3 마지막 근거 21:05, c1 마지막 근거 21:20 → 시각 순서로 정렬
    assert [s["evidence"] for s in r["sentences"]] == [["c3"], ["c1"]]
    assert r["sentences"][0]["last_at"].startswith("2026-11-24T21:05")
    assert r["sentences"][1]["last_at"].startswith("2026-11-24T21:20")


def conclusion_full():
    return {
        "decision": {"title": "MVP 범위 축소로 결정", "summary": "일정이 빠듯해요.", "evidence": ["msg_3"]},
        "reasons": [{"text": "범위를 줄이는 게 맞음", "tag": "일정", "quote_id": "msg_3", "evidence": ["msg_3"]}],
        "other_opinions": [{"title": "시안은 금요일까지", "quote_id": "msg_99", "evidence": ["msg_4"]}],
        "todos": [{"task": "파트별 정리 공유", "owner_ids": ["u1", "u2", "u9"], "due_text": "토요일까지",
                   "due": None, "evidence": ["msg_9", "msg_10"], "existing_todo_id": None}],
        "open_issues": [],
        "phases": [{"title": "역할 나누기", "evidence": ["msg_9"]}, {"title": "범위 축소 제안", "evidence": ["msg_3"]},
                   {"title": "근거 없음", "evidence": ["msg_99"]}],
        "next_agendas": [{"title": "놓친 내용 요약을 넣을까?", "description": "갈린 채 끝남", "tag": "불일치",
                          "evidence": ["msg_4"]},
                         {"title": "칸 이름이 틀림", "tag": "할 일", "evidence": ["msg_4"]}],
    }


def conclusion_body_timed():
    body = conclusion_body()
    times = {"msg_3": "21:00", "msg_4": "21:05", "msg_9": "21:30", "msg_10": "21:31"}
    for m in body["evidence_messages"]:
        m["sent_at"] = f"2026-11-24T{times[m['id']]}:00+09:00"
    body["evidence_messages"][3]["text"] = "좋아요 저도 같이 할게요"
    return body


def test_conclusion_new_fields(client, llm):
    llm.queue("conclusion", conclusion_full())
    d = write("conclusion", conclusion_body_timed())["draft"]
    assert d["decision"]["title"] == "MVP 범위 축소로 결정" and d["decision"]["summary"] == "일정이 빠듯해요."
    r = d["reasons"][0]  # 인용 원문, 말한 사람은 코드가 메시지에서 복사
    assert (r["quote"], r["speaker"], r["tag"]) == ("결론적으로 범위를 줄이는 게 맞다고 봅니다", "u1", "일정")
    assert d["other_opinions"][0]["quote"] is None  # 없는 메시지 ID는 인용 없이
    assert d["todos"][0]["owner_ids"] == ["u1", "u2"]  # 여러 명, 팀원이 아닌 ID는 뺌
    assert [p["title"] for p in d["phases"]] == ["범위 축소 제안", "역할 나누기"]  # 시각 순서, 근거 없는 단계는 버림
    assert d["phases"][0]["start_at"].startswith("2026-11-24T21:00")
    assert [a["tag"] for a in d["next_agendas"]] == ["불일치"]  # 정해진 칸 이름만
    assert d["brief"] == "주요 논의: MVP 범위 줄이기 결정 사항: MVP 범위 축소로 결정"


def test_conclusion_revision_request_goes_into_prompt(client, llm):
    llm.queue("conclusion", conclusion_full())
    prev = {"decision": {"title": "A안으로 결정", "summary": "요약", "evidence": ["msg_3"]}}
    body = {**conclusion_body_timed(), "previous_draft": prev, "revision_request": "담당자에 서연도 넣어주세요"}
    write("conclusion", body)
    assert "이전 결론 초안" in llm.calls[0] and "A안으로 결정" in llm.calls[0]
    assert "담당자에 서연도 넣어주세요" in llm.calls[0]


def test_conclusion_without_revision_has_no_revision_section(client, llm):
    llm.queue("conclusion", conclusion_full())
    write("conclusion", conclusion_body_timed())
    assert "이전 결론 초안" not in llm.calls[0]


def test_existing_todos_accept_old_owner_id():
    from app.schemas.common import AssignedTodo
    t = AssignedTodo(id="t1", task="시안", owner_id="u2")  # 백엔드 지금 명세 (한 명)
    assert t.owner_ids == ["u2"]


def test_conclusion_template_keeps_todo_with_member_id_owner(client, llm):
    llm.queue("conclusion", "깨짐", "깨짐")
    board = {**BOARD, "todos": [item("msg_4-4", "디자인 시안 1차", ["u2"], owner="u2", evidence=["msg_4"])]}
    d = write("conclusion", {**conclusion_body(), "board": board})["draft"]
    assert [t["owner_ids"] for t in d["todos"]] == [["u2"]]  # 실제 현황판 owner는 member_id


def test_quote_must_be_in_item_evidence(client, llm):
    answer = conclusion_full()
    answer["reasons"][0]["quote_id"] = "msg_4"  # 이 이유의 근거(msg_3)에 없는 메시지
    llm.queue("conclusion", answer)
    d = write("conclusion", conclusion_body_timed())["draft"]
    assert d["reasons"][0]["quote"] is None
