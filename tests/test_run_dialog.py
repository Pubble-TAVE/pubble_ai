"""실행 스크립트: 대화 파일을 /process-message 요청으로 바꾸는 부분과 현황판 표시 (API 안 부름)."""
from app.schemas.process import ProcessRequest
from scripts.run_dialog import board_lines, build_request, to_message

ORDER = {"id": "dlg_0001", "agenda": "디자인 시안 A안 vs B안", "form": "선택",
         "members": [{"id": "u1", "name": "도윤", "persona": "말이 많음"}, {"id": "u2", "name": "시우"}]}


def m(i, speaker, text, user_reply_to=None):
    return {"id": f"msg_{i}", "speaker": speaker, "name": "", "time": f"2026-12-06T15:0{i % 10}", "text": text,
            "reaction": "내용 있음", "reply_to": None, "user_reply_to": user_reply_to}


MSGS = [m(i, "u1" if i % 2 else "u2", f"메시지 {i}") for i in range(1, 9)]


def test_to_message_maps_dialog_fields():
    got = to_message(m(3, "u2", "넵", user_reply_to="msg_2"))
    assert got == {"id": "msg_3", "member_id": "u2", "sent_at": "2026-12-06T15:03", "text": "넵",
                   "anonymous": False, "user_reply_to": "msg_2"}


def test_build_request_is_valid_and_keeps_recent_5():
    req = build_request(ORDER, MSGS, 7, state=None)
    ProcessRequest.model_validate(req)  # 백엔드 형식과 맞는지 (팀원의 persona 같은 남는 필드는 무시됨)
    assert [x["id"] for x in req["recent_messages"]] == ["msg_3", "msg_4", "msg_5", "msg_6", "msg_7"]
    assert req["message"]["id"] == "msg_8" and req["state"] is None and req["vote"] == {"status": "none"}


def test_first_message_has_no_recent():
    assert build_request(ORDER, MSGS, 0, state=None)["recent_messages"] == []


def test_board_lines_show_names_not_ids():
    board = {"common": [], "split": [], "new": [], "need_check": [], "todos": [
        {"id": "t1", "text": "레이아웃 마무리", "people": [{"name": "u2", "evidence": ["msg_2"]}],
         "opponents": [], "owner": "u2", "due": "2026-12-07", "evidence": ["msg_2"]}]}
    assert board_lines(board, {"u1": "도윤", "u2": "시우"}) == ["[할 일] 레이아웃 마무리 (시우; 담당 시우; 마감 2026-12-07)"]
