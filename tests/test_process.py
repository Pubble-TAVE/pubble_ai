"""/process-message: 단계를 순서대로 이어 부르는지, 연 담당 단계와 맞물리는지, 응답 state를 다음 요청에 그대로 넣으면 이어지는지."""
import asyncio

from app.main import app
from app.schemas.process import ProcessRequest
from app.services.facilitate import Facilitator
from app.services.process import Processor
from app.services.reaction import ReactionClassifier
from app.services.relate import Relater
from tests.conftest import MEMBERS, SCOPE, FakeLLM, msg

QUESTION = {"id": "msg_3-1", "text": "디자인 시안 언제 나오나", "type": "질문", "stance": "없음", "target": "u2",
            "evidence": ["msg_3"], "speaker": "u1"}


def body(text="시안은 제가 금요일까지 올릴게요", member="u2", mid="msg_4", **state):
    return {
        **SCOPE, "agenda_title": "MVP 범위 줄이기", "agenda_form": "선택", "members": MEMBERS,
        "message": msg(mid, member, text),
        "recent_messages": [msg("msg_3", "u1", "서연님 디자인 시안은 언제쯤 나올까요?")],
        "state": {"points": [QUESTION], **state},
    }


def todo_answer():
    return {"points": [{"text": "디자인 시안 1차", "type": "할 일", "stance": "없음", "reason": None, "target": "디자인 시안",
                        "owner": "u2", "due_text": "금요일까지", "due": None, "answer_to": "msg_3-1",
                        "evidence": ["msg_4"]}]}


def test_without_yeon_steps_structure_and_board_run(client, llm):
    llm.queue("structure", todo_answer())
    r = client.post("/process-message", json=body()).json()
    assert r["steps"] == {"reaction": "not_ready", "structure": "ok", "relate": "not_ready",
                          "board": "ok", "facilitate": "not_ready"}
    assert r["action"]["type"] == "none"
    assert "msg_3-1: 디자인 시안 언제 나오나 (지민)" in llm.calls[0]  # 확인 필요 칸을 state로 직접 계산해서 구조화에 넘김
    p = r["state"]["points"][-1]
    assert p["id"] == "msg_4-1" and p["speaker"] == "u2" and p["due"] == "2026-11-27"
    assert r["board"]["need_check"] == []  # 답이 달린 질문은 확인 필요에서 빠짐
    assert [t["text"] for t in r["board"]["todos"]] == ["디자인 시안 1차"]


def test_structure_failure_does_not_stop_board(client, llm):
    llm.queue("structure", "JSON 아님", "JSON 아님")
    r = client.post("/process-message", json=body()).json()
    assert r["steps"]["structure"] == "failed" and r["steps"]["board"] == "ok"
    assert len(r["state"]["points"]) == 1  # 새 포인트 없음, 기존 상태는 그대로 돌려줌
    assert [i["id"] for i in r["board"]["need_check"]] == ["msg_3-1"]  # 기존 상태로 현황판은 계속 계산


def full(llm):
    from app.services.writer import Writer
    return Processor(Writer(llm, fallback=None, max_retries=1), classifier=ReactionClassifier(llm),
                     relater=Relater(llm), facilitator=Facilitator())


OPINION = {"id": "msg_1-1", "text": "MVP 범위 줄이기", "type": "의견", "stance": "찬성", "evidence": ["msg_1"],
           "speaker": "u1"}


def test_agree_skips_structure_and_counts_on_board(llm):
    llm.queue("reaction", {"reaction": "동의", "reply_to": "msg_3", "reply_confidence": 0.9})
    req = ProcessRequest(**body(text="ㅇㅋ 저도요", member="u3", mid="msg_5", points=[
        {**OPINION, "evidence": ["msg_3"], "id": "msg_3-1"}]))
    r = asyncio.run(full(llm).process(req))
    assert [c.split("\n", 1)[0] for c in llm.calls] == ["[task] reaction"]  # 동의는 구조화, 관계 판단 안 부름
    assert r.steps.reaction == "ok" and r.steps.structure == "skipped" and r.steps.relate == "skipped"
    assert r.state.reactions[-1].reaction == "동의" and r.state.reactions[-1].reply_to == "msg_3"
    common = r.board.common[0]
    assert common.text == "MVP 범위 줄이기" and len(common.people) == 2  # 동의가 인원수에 들어감
    assert r.steps.facilitate == "ok" and r.action.type == "none"  # 안건 시작 카드는 백엔드가 보냄
    assert r.state.last_actions == [] and r.state.stage == "의견 수집"


def test_reaction_failure_goes_to_structure(llm):
    llm.queue("reaction", "JSON 아님", "JSON 아님")
    llm.queue("structure", todo_answer())
    r = asyncio.run(full(llm).process(ProcessRequest(**body())))
    assert r.steps.reaction == "failed" and r.state.reactions == []  # 내용 있음으로 넘겨서 반응 저장 없음
    assert r.steps.structure == "ok" and r.steps.relate == "ok"  # 할 일은 묶지 않아서 LLM 안 부름
    assert [t.text for t in r.board.todos] == ["디자인 시안 1차"]


def test_relate_changes_are_merged_into_all_clusters(llm):
    llm.queue("reaction", {"reaction": "내용 있음", "reply_to": None, "reply_confidence": 0})
    llm.queue("structure", {"points": [
        {"text": "MVP 범위 줄이지 말기", "type": "의견", "stance": "반대", "reason": None, "target": "MVP 범위",
         "owner": None, "due_text": None, "due": None, "answer_to": None, "evidence": ["msg_5"]},
        {"text": "투표 커스텀 구현", "type": "제안", "stance": "찬성", "reason": None, "target": "투표",
         "owner": None, "due_text": None, "due": None, "answer_to": None, "evidence": ["msg_5"]}]})
    llm.queue("relate", {"assignments": [{"point_id": "msg_5-1", "cluster": "c1", "relation": "반대"},
                                         {"point_id": "msg_5-2", "cluster": "new1", "relation": "같음"}]})
    other = {"id": "c9", "points": [{"id": "msg_2-1", "relation": "같음"}]}
    req = ProcessRequest(**body(text="범위는 그대로 두고 투표는 직접 만들어요", member="u3", mid="msg_5",
                                points=[OPINION, {**OPINION, "id": "msg_2-1", "text": "디자인 먼저", "speaker": "u2"}],
                                clusters=[{"id": "c1", "points": [{"id": "msg_1-1", "relation": "같음"}]}, other]))
    r = asyncio.run(full(llm).process(req))
    assert [c.id for c in r.state.clusters] == ["c1", "c9", "c10"]  # 바뀐 c1은 제자리, 안 바뀐 c9 유지, 새 묶음은 뒤에
    assert [p.id for p in r.state.clusters[0].points] == ["msg_1-1", "msg_5-1"]
    assert [i.text for i in r.board.split] == ["MVP 범위 줄이기"]  # 이번 메시지까지 반영된 현황판


def test_facilitate_sees_current_message_and_returns_template(llm):
    """진행은 이번 메시지까지 반영된 상태로 판단. 멘트 기록과 단계는 state에 들어감."""
    llm.queue("reaction", {"reaction": "반대", "reply_to": "msg_3", "reply_confidence": 0.9})
    state = dict(stage="의견 수집",
                 points=[{**OPINION, "id": "msg_3-1", "evidence": ["msg_3"]},
                         {**OPINION, "id": "msg_2-1", "text": "투표 기능 빼기", "speaker": "u2", "evidence": ["msg_2"]},
                         {**OPINION, "id": "msg_1-1", "text": "익명 빼기", "speaker": "u2", "evidence": ["msg_1"]}],
                 reactions=[{"id": "msg_4", "speaker": "u1", "reaction": "동의", "reply_to": "msg_2", "reply_confidence": 0.9}],
                 participation=[{"member_id": "u1", "message_count": 2}, {"member_id": "u2", "message_count": 2}])
    r = asyncio.run(full(llm).process(ProcessRequest(**body(text="그건 좀..", member="u3", mid="msg_5", **state))))
    # 이번 반대로 불일치가 생겨 일치, 불일치, 신규가 처음 다 참 → 중간 정리. u3는 지금 말했으니 미참여 아님
    assert r.state.last_actions[-1].template == "midpoint" and r.action.type == "message" and r.action.targets == []
    assert r.state.stage == "정리 중"
    assert r.action.title == "지금까지의 의견을 정리했어요." and [x.tag for x in r.action.lines] == ["일치", "불일치", "신규"]
    assert r.action.text.startswith(r.action.title)  # 카드를 못 그릴 때 쓸 글
    assert {p.member_id: p.message_count for p in r.state.participation} == {"u1": 2, "u2": 2, "u3": 1}


def test_question_target_name_becomes_member_id(llm):
    llm.queue("structure", {"points": [
        {"text": "디자인 시안 언제 나오나", "type": "질문", "stance": "없음", "reason": None, "target": "서연",
         "owner": None, "due_text": None, "due": None, "answer_to": None, "evidence": ["msg_3"]}]})
    from app.services.writer import Writer
    req = ProcessRequest(**body(text="서연님 디자인 시안은 언제쯤 나올까요?", member="u1", mid="msg_3", points=[]))
    r = asyncio.run(Processor(Writer(llm, fallback=None, max_retries=1)).process(req))
    assert r.state.points[-1].target == "u2"
    assert r.board.need_check[0].target == "u2"


def test_state_round_trip(llm):
    """첫 메시지는 state 없이, 다음 메시지는 직전 응답 state를 그대로 넣음 → 이어서 계산."""
    llm.queue("reaction", {"reaction": "내용 있음", "reply_to": None, "reply_confidence": 0},
              {"reaction": "동의", "reply_to": "msg_1", "reply_confidence": 0.9})
    llm.queue("structure", {"points": [OPINION_ANSWER]})
    llm.queue("relate", {"assignments": [{"point_id": "msg_1-1", "cluster": "new1", "relation": "같음"}]})
    first = {**SCOPE, "agenda_title": "MVP 범위 줄이기", "members": MEMBERS,
             "message": msg("msg_1", "u1", "MVP 범위 줄이는 게 맞아요")}
    r1 = asyncio.run(full(llm).process(ProcessRequest(**first)))
    assert r1.action.type == "none" and r1.state.stage == "의견 수집"
    second = {**first, "message": msg("msg_2", "u2", "저도요", at="2026-11-24T21:30:00+09:00"),
              "recent_messages": [first["message"]],
              "state": r1.state.model_dump(mode="json")}
    r2 = asyncio.run(full(llm).process(ProcessRequest(**second)))
    assert len(r2.board.common[0].people) == 2  # 앞 메시지의 포인트에 동의가 붙음
    assert r2.action.type == "none" and r2.state.last_actions == []


OPINION_ANSWER = {"text": "MVP 범위 줄이기", "type": "의견", "stance": "찬성", "reason": None, "target": "MVP 범위",
                  "owner": None, "due_text": None, "due": None, "answer_to": None, "evidence": ["msg_1"]}


def round_trip(llm):
    """메시지 두 개를 처리한 응답 state (요약, 결론 테스트용)."""
    llm.queue("reaction", {"reaction": "내용 있음", "reply_to": None, "reply_confidence": 0},
              {"reaction": "동의", "reply_to": "msg_1", "reply_confidence": 0.9},
              {"reaction": "잡담", "reply_to": None, "reply_confidence": 0})
    llm.queue("structure", {"points": [OPINION_ANSWER]})
    llm.queue("relate", {"assignments": [{"point_id": "msg_1-1", "cluster": "new1", "relation": "같음"}]})
    base = {**SCOPE, "agenda_title": "MVP 범위 줄이기", "members": MEMBERS}
    m1, m2 = msg("msg_1", "u1", "MVP 범위 줄이는 게 맞아요"), msg("msg_2", "u2", "저도요", at="2026-11-26T10:00:00+09:00")
    proc = full(llm)
    st = asyncio.run(proc.process(ProcessRequest(**base, message=m1))).state
    st = asyncio.run(proc.process(ProcessRequest(**base, message=m2, recent_messages=[m1], state=st))).state
    m3 = msg("msg_3", "u3", "ㅋㅋ 배고프다", at="2026-11-26T11:00:00+09:00")
    st = asyncio.run(proc.process(ProcessRequest(**base, message=m3, recent_messages=[m1, m2], state=st))).state
    return base, st


def test_state_keeps_only_messages_with_points_or_reactions(llm):
    _, st = round_trip(llm)
    assert [m.id for m in st.messages] == ["msg_1", "msg_2"]  # 잡담은 결론 근거에 안 넣음
    assert st.version == 1


def test_summary_and_conclusion_take_state(client, llm):
    base, st = round_trip(llm)
    state = st.model_dump(mode="json")
    llm.queue("summary", {"sentences": [{"text": "범위를 줄이자는 데 의견이 모였어요.", "evidence": ["c1"]}]})
    r = client.post("/write/summary", json={**base, "state": state}).json()
    assert r["status"] == "ok" and "c1: MVP 범위 줄이기 (지민, 서연)" in llm.calls[-1]

    llm.queue("conclusion", {"decision": {"title": "MVP 범위 축소", "summary": "범위를 줄여요.",
                                          "evidence": ["msg_1", "msg_2"]}, "todos": [],
                             "open_issues": [], "phases": [{"title": "범위 축소에 동의", "evidence": ["msg_2"]}]})
    r = client.post("/write/conclusion", json={**base, "state": state, "existing_todos": []}).json()
    assert r["status"] == "ok" and r["draft"]["decision"]["title"] == "MVP 범위 축소"
    assert "[msg_2] 서연" in llm.calls[-1] and "2026-11-26" in llm.calls[-1]  # 근거 메시지, 기준 날짜는 state에서


def test_summary_without_state_is_skipped(client, llm):
    r = client.post("/write/summary", json={**SCOPE, "agenda_title": "범위", "members": MEMBERS, "state": None}).json()
    assert r["status"] == "skipped" and not llm.calls


def test_vote_and_buttons_format():
    """투표는 status로 받고, 버튼은 label(화면)과 action(백엔드 분기)으로, 투표 질문과 선택지는 vote로 나감."""
    from app.schemas.facilitate import Button, FacilitateResult, VoteDraft
    from app.services.writer import Writer

    class Fixed:
        def decide(self, **kw):
            assert kw["open_vote"] is True  # vote.status open → 진행 규칙에는 열린 투표 있음
            assert kw["vote_closed"] is False  # 마감은 closed일 때만
            return FacilitateResult(
                type="vote_suggest", template="vote", title="투표로 결론을 정해 보세요.",
                buttons=[Button(label="투표 만들기", action="open_vote")],
                vote=VoteDraft(question="점심 메뉴", options=["피자", "치킨"]))

    req = ProcessRequest(**{**SCOPE, "agenda_title": "범위", "members": MEMBERS, "message": msg("msg_1", "u1", "ㅋㅋ"),
                            "vote": {"status": "open"}})
    r = asyncio.run(Processor(Writer(FakeLLM(), fallback=None), facilitator=Fixed()).process(req))
    assert [(b.label, b.action) for b in r.action.buttons] == [("투표 만들기", "open_vote")]
    assert r.action.vote.model_dump() == {"question": "점심 메뉴", "options": ["피자", "치킨"]}
    assert r.state.last_actions[-1].message_id == "msg_1"  # 멘트를 한 메시지 (메시지 수 간격 계산용)


def test_app_has_route():
    assert "/process-message" in app.openapi()["paths"]


def test_conclusion_gets_only_closed_vote(client, llm):
    base, st = round_trip(llm)
    state = st.model_dump(mode="json")
    answer = {"decision": None, "todos": [], "open_issues": [], "flow": []}
    for status, shown in (("open", False), ("closed", True)):
        llm.queue("conclusion", answer)
        vote = {"status": status, "result": {"범위 축소": 2, "그대로": 1}}
        client.post("/write/conclusion", json={**base, "state": state, "vote": vote})
        assert ("[vote] 범위 축소 2표, 그대로 1표" in llm.calls[-1]) is shown  # 열린 투표는 결과를 안 넣음
