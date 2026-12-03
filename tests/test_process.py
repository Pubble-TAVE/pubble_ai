"""/process-message: 단계를 순서대로 이어 부르는지, 연 담당 단계(반응 분류, 관계 판단, 진행)와 맞물리는지."""
import asyncio

from app.main import app
from app.schemas.process import ProcessRequest
from app.services.facilitate import Facilitator
from app.services.process import Processor
from app.services.reaction import ReactionClassifier
from app.services.relate import Relater
from tests.conftest import MEMBERS, SCOPE, msg

QUESTION = {"id": "msg_3-1", "text": "디자인 시안 언제 나오나", "type": "질문", "stance": "없음", "target": "u2",
            "evidence": ["msg_3"], "speaker": "u1"}


def body(text="시안은 제가 금요일까지 올릴게요", member="u2", mid="msg_4", **state):
    return {
        **SCOPE, "agenda_title": "MVP 범위 줄이기", "agenda_form": "선택", "members": MEMBERS, "now": "2026-11-24",
        "message": msg(mid, member, text),
        "recent_messages": [msg("msg_3", "u1", "서연님 디자인 시안은 언제쯤 나올까요?")],
        "state": {"points": [QUESTION],
                  "open_items": [{"id": "msg_3-1", "text": "디자인 시안 언제 나오나", "speaker": "u1"}], **state},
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
    assert r["reaction"] is None and r["action"]["type"] == "none"
    p = r["new_points"][0]
    assert p["id"] == "msg_4-1" and p["speaker"] == "u2" and p["due"] == "2026-11-27"
    assert r["board"]["need_check"] == []  # 답이 달린 질문은 확인 필요에서 빠짐
    assert [t["text"] for t in r["board"]["todos"]] == ["디자인 시안 1차"]


def test_structure_failure_does_not_stop_board(client, llm):
    llm.queue("structure", "JSON 아님", "JSON 아님")
    r = client.post("/process-message", json=body()).json()
    assert r["steps"]["structure"] == "failed" and r["steps"]["board"] == "ok"
    assert r["new_points"] == []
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
        {**OPINION, "evidence": ["msg_3"], "id": "msg_3-1"}], open_items=[]))
    r = asyncio.run(full(llm).process(req))
    assert [c.split("\n", 1)[0] for c in llm.calls] == ["[task] reaction"]  # 동의는 구조화, 관계 판단 안 부름
    assert r.steps.reaction == "ok" and r.steps.structure == "skipped" and r.steps.relate == "skipped"
    assert r.reaction.reaction == "동의" and r.reaction.reply_to == "msg_3"
    common = r.board.common[0]
    assert common.text == "MVP 범위 줄이기" and len(common.people) == 2  # 동의가 인원수에 들어감
    assert r.steps.facilitate == "ok" and r.action.template == "start" and r.stage == "의견 수집"  # 처음 불린 메시지


def test_reaction_failure_goes_to_structure(llm):
    llm.queue("reaction", "JSON 아님", "JSON 아님")
    llm.queue("structure", todo_answer())
    r = asyncio.run(full(llm).process(ProcessRequest(**body())))
    assert r.steps.reaction == "failed" and r.reaction.reaction == "내용 있음"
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
    req = ProcessRequest(**body(text="범위는 그대로 두고 투표는 직접 만들어요", member="u3", mid="msg_5", open_items=[],
                                points=[OPINION, {**OPINION, "id": "msg_2-1", "text": "디자인 먼저", "speaker": "u2"}],
                                clusters=[{"id": "c1", "points": [{"id": "msg_1-1", "relation": "같음"}]}, other]))
    r = asyncio.run(full(llm).process(req))
    assert [c.id for c in r.clusters] == ["c1", "c9", "c10"]  # 바뀐 c1은 제자리, 안 바뀐 c9 유지, 새 묶음은 뒤에
    assert [p.id for p in r.clusters[0].points] == ["msg_1-1", "msg_5-1"]
    assert [i.text for i in r.board.split] == ["MVP 범위 줄이기"]  # 이번 메시지까지 반영된 현황판


def test_facilitate_sees_current_message_and_returns_template(llm):
    """진행은 이번 메시지까지 반영된 상태로 판단. 응답 action의 template, item_id와 stage를 백엔드가 저장."""
    llm.queue("reaction", {"reaction": "반대", "reply_to": "msg_3", "reply_confidence": 0.9})
    state = dict(open_items=[], stage="의견 수집",
                 points=[{**OPINION, "id": "msg_3-1", "evidence": ["msg_3"]},
                         {**OPINION, "id": "msg_2-1", "text": "투표 기능 빼기", "speaker": "u2", "evidence": ["msg_2"]},
                         {**OPINION, "id": "msg_1-1", "text": "익명 빼기", "speaker": "u2", "evidence": ["msg_1"]}],
                 reactions=[{"id": "msg_4", "speaker": "u1", "reaction": "동의", "reply_to": "msg_2", "reply_confidence": 0.9}],
                 participation=[{"member_id": "u1", "message_count": 2}, {"member_id": "u2", "message_count": 2}])
    r = asyncio.run(full(llm).process(ProcessRequest(**body(text="그건 좀..", member="u3", mid="msg_5", **state))))
    # 이번 반대로 불일치가 생겨 일치, 불일치, 신규가 처음 다 참 → 중간 정리. u3는 지금 말했으니 미참여 아님
    assert r.action.template == "midpoint" and r.action.type == "message" and r.action.targets == []
    assert r.stage == "정리 중"


def test_question_target_name_becomes_member_id(llm):
    llm.queue("structure", {"points": [
        {"text": "디자인 시안 언제 나오나", "type": "질문", "stance": "없음", "reason": None, "target": "서연",
         "owner": None, "due_text": None, "due": None, "answer_to": None, "evidence": ["msg_3"]}]})
    from app.services.writer import Writer
    req = ProcessRequest(**body(text="서연님 디자인 시안은 언제쯤 나올까요?", member="u1", mid="msg_3", open_items=[], points=[]))
    r = asyncio.run(Processor(Writer(llm, fallback=None, max_retries=1)).process(req))
    assert r.new_points[0].target == "u2"
    assert r.board.need_check[0].target == "u2"


def test_app_has_route():
    assert "/process-message" in app.openapi()["paths"]
