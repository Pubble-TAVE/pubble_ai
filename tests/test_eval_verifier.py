"""검증기 평가 스크립트: 정답, 가짜 만들기와 방식별 판정 (모델 없이)."""
from scripts.eval_verifier import build_items, decide, gold_points, premises

D = {"id": "dlg_0001", "order": {"members": [{"id": "u1", "name": "지민"}, {"id": "u2", "name": "서연"}]},
     "messages": [
         {"id": "msg_1", "speaker": "u1", "text": "링크 공유해 주실 분?"},
         {"id": "msg_2", "speaker": "u2", "text": "점심 뭐 먹죠"},
         {"id": "msg_3", "speaker": "u2", "text": "넵 제가 올릴게요"},
         {"id": "msg_4", "speaker": "u1", "text": "A안이 깔끔해요"},
     ],
     "structure": {
         "msg_3": {"problems": [], "points": [{"text": "링크 공유", "type": "할 일", "owner": "u2",
                                               "due_text": None, "evidence": ["msg_3"]}]},
         "msg_4": {"problems": [], "points": [{"text": "A안 선호", "type": "의견", "evidence": ["msg_4"]}]},
         "msg_2": {"problems": ["형식"], "points": [{"text": "버려야 함", "type": "정보", "evidence": ["msg_2"]}]},
     }}


def test_gold_points_skip_problems_and_use_todo_sentence():
    g = gold_points(D)
    assert [p["sentence"] for p in g] == ["서연 담당: 링크 공유", "A안 선호"]


def test_premises_add_two_previous_messages():
    base, ctx = premises(D, ["msg_3"])
    assert [e.message_id for e in base] == ["msg_3"]
    assert [e.message_id for e in ctx] == ["msg_1", "msg_2", "msg_3"]


def test_build_items_make_fakes_from_same_and_other_dialogs():
    other = {**D, "id": "dlg_0002"}
    items = build_items([D, other], seed=1)
    kinds = [i["kind"] for i in items if i["dialog"] == "dlg_0001"]
    assert kinds.count("정답") == 2 and kinds.count("가짜 (같은 대화)") == 2 and kinds.count("가짜 (다른 대화)") == 2
    fake = next(i for i in items if i["dialog"] == "dlg_0001" and i["mid"] == "msg_4" and i["kind"] == "가짜 (같은 대화)")
    assert fake["sentence"] == "서연 담당: 링크 공유" and fake["evidence"] == ["msg_4"]


def test_decide_by_threshold_and_contradiction_only():
    r = {"missing_numbers": False, "base": {"entailment": 0.4, "neutral": 0.5, "contradiction": 0.1}}
    assert not decide(r, "base", "e0.5") and decide(r, "base", "e0.3")
    assert decide(r, "base", "contra")  # 중립이 가장 큼 → 모순만 탈락이면 통과
    r2 = {"missing_numbers": False, "base": {"entailment": 0.1, "neutral": 0.2, "contradiction": 0.7}}
    assert not decide(r2, "base", "contra")
    assert not decide({**r, "missing_numbers": True}, "base", "contra")  # 숫자 검사는 모든 방식에 적용
