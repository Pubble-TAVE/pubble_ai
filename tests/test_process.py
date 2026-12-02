"""/process-message: 단계를 순서대로 이어 부르는지, 없는 단계(연 담당)는 건너뛰는지."""
import asyncio

from app.main import app
from app.schemas.board import ClusterIn
from app.schemas.process import Action, ProcessRequest, ReactionOut
from app.services.process import Processor
from tests.conftest import MEMBERS, SCOPE, msg

QUESTION = {"id": "msg_3-1", "text": "디자인 시안 언제 나오나", "type": "질문", "stance": "없음", "target": "서연",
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


def test_plugged_steps_reaction_skips_structure(llm):
    async def classify(req):
        return ReactionOut(reaction="동의", reply_to="msg_1", reply_confidence=0.9)

    async def relate(points, clusters):
        raise AssertionError("동의면 새 포인트가 없어서 안 불림")

    async def facilitate(req, board):
        return Action(type="message", text="중간 정리", targets=["u3"])

    from app.services.writer import Writer
    proc = Processor(Writer(llm, fallback=None, max_retries=1), classify, relate, facilitate)
    req = ProcessRequest(**body(text="ㅇㅋ 저도요", member="u3", mid="msg_5", points=[
        {"id": "msg_1-1", "text": "MVP 범위 줄이기", "type": "의견", "stance": "찬성", "evidence": ["msg_1"], "speaker": "u1"}],
        open_items=[]))
    r = asyncio.run(proc.process(req))
    assert llm.calls == []  # 동의는 구조화 안 부름
    assert r.steps.reaction == "ok" and r.steps.structure == "skipped" and r.steps.relate == "skipped"
    assert r.steps.facilitate == "ok" and r.action.text == "중간 정리"
    common = r.board.common[0]
    assert common.text == "MVP 범위 줄이기" and len(common.people) == 2  # 동의가 인원수에 들어감


def test_relate_result_is_returned(llm):
    llm.queue("structure", todo_answer())

    async def relate(points, clusters):
        return [*clusters, ClusterIn(id="c_1", points=[{"id": points[0].id, "relation": "같음"}])]

    from app.services.writer import Writer
    r = asyncio.run(Processor(Writer(llm, fallback=None, max_retries=1), relate=relate).process(ProcessRequest(**body())))
    assert r.steps.relate == "ok" and r.clusters[0].id == "c_1"


def test_app_has_route():
    assert "/process-message" in app.openapi()["paths"]
