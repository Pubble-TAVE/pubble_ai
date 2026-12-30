"""반응 분류 학습 데이터 만들기: 예시 모양, 답장 표시, 대상 후보, 대화 단위 분할."""
from scripts.reaction_data import label_examples, split_dialogs, target_examples


def m(i, speaker, text, reaction, reply_to=None, user_reply_to=None, anonymous=False):
    return {"id": f"msg_{i}", "speaker": speaker, "text": text, "reaction": reaction,
            "reply_to": reply_to, "user_reply_to": user_reply_to, "anonymous": anonymous}


DIALOG = {"id": "dlg_0001", "members": [{"id": "u1", "name": "지민"}, {"id": "u2", "name": "서연"}], "messages": [
    m(1, "u1", "A안 어때요?", "내용 있음"),
    m(2, "u2", "ㅋㅋ 점심 뭐 먹죠", "잡담"),
    m(3, "u2", "좋아요", "동의", reply_to="msg_1"),
    m(4, "u1", "넵", "확인", reply_to="msg_3", user_reply_to="msg_3"),
    m(5, "u1", "익명 의견", "내용 있음", anonymous=True),
]}


def test_label_examples_keep_context_and_mark_reply():
    ex = label_examples(DIALOG, context_n=2)
    assert [e["id"] for e in ex] == ["msg_1", "msg_2", "msg_3", "msg_4"]  # 익명은 뺌
    assert ex[0]["context"] == ""
    assert ex[2]["context"] == "지민: A안 어때요?\n서연: ㅋㅋ 점심 뭐 먹죠" and ex[2]["label"] == "동의"
    assert ex[3]["text"] == "↩ 서연: 좋아요\n지민: 넵"  # 답장이면 답한 메시지를 같이 보여 줌


def test_target_examples_only_for_reactions_without_user_reply():
    ex, outside = target_examples(DIALOG, recent_n=5)
    assert {e["id"] for e in ex} == {"msg_3"}  # msg_4는 답장이라 대상이 이미 정해짐
    assert [(e["candidate_id"], e["distance"], e["label"]) for e in ex] == [("msg_1", 2, 1), ("msg_2", 1, 0)]
    assert outside == 0


def test_target_outside_recent_is_counted_not_used():
    ex, outside = target_examples(DIALOG, recent_n=1)  # msg_3의 대상 msg_1이 앞 메시지 1개 밖
    assert ex == [] and outside == 1


def test_split_is_by_dialog_and_repeatable():
    ids = [f"dlg_{i:04d}" for i in range(10)]
    a, b = split_dialogs(ids, 0.2, 42), split_dialogs(list(reversed(ids)), 0.2, 42)
    assert a == b and len(a) == 2
    assert split_dialogs(ids, 0, 42) == set()
