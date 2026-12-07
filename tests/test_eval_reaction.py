"""반응 분류 평가 스크립트 테스트. 작은 가짜 대화로 점수 계산이 맞는지 본다."""
import json

from scripts.eval_reaction import cases, load_dialogs, report, rule_baseline, score


def m(i, speaker, text, reaction, reply_to=None, user_reply_to=None, anonymous=False):
    return {"id": f"msg_{i}", "speaker": speaker, "text": text, "time": "2026-11-24T21:00", "reaction": reaction,
            "reply_to": reply_to, "user_reply_to": user_reply_to, "anonymous": anonymous}


DIALOG = {"id": "dlg_0001", "members": [{"id": "u1", "name": "지민"}, {"id": "u2", "name": "서연"}], "messages": [
    m(1, "u1", "놓친 내용 요약은 빼죠", "내용 있음"),
    m(2, "u2", "ㅇㅋ", "동의", reply_to="msg_1"),
    m(3, "u2", "누가 자료 좀 찾아봐 주세요", "내용 있음"),
    m(4, "u1", "넵", "동의", reply_to="msg_3", user_reply_to="msg_3"),
    m(5, "u2", "ㅋㅋㅋ", "잡담"),
    m(6, "u1", "익명 의견", "내용 있음", anonymous=True),
]}


def gold_preds(dialog):
    return {(dialog["id"], x["id"]): {"reaction": x["reaction"], "reply_to": x["reply_to"]}
            for x, _ in cases(dialog)}


def test_gold_predictions_score_full_marks():
    s = score([DIALOG], gold_preds(DIALOG))
    assert (s["메시지"], s["라벨 정확도"], s["대상 정확도"], s["errors"]) == (5, 1.0, 1.0, [])


def test_anonymous_messages_are_skipped():
    assert [x["id"] for x, _ in cases(DIALOG)] == ["msg_1", "msg_2", "msg_3", "msg_4", "msg_5"]


def test_target_is_scored_only_without_user_reply():
    preds = gold_preds(DIALOG)
    preds[("dlg_0001", "msg_4")]["reply_to"] = "msg_1"  # 답장 있는 메시지는 대상 평가에서 빠짐
    preds[("dlg_0001", "msg_2")]["reply_to"] = None
    s = score([DIALOG], preds)
    assert (s["대상 평가 수"], s["대상 정확도"]) == (1, 0.0)
    assert [e["kind"] for e in s["errors"]] == ["target"]


def test_label_errors_and_per_label_recall():
    preds = gold_preds(DIALOG)
    preds[("dlg_0001", "msg_4")]["reaction"] = "확인"
    s = score([DIALOG], preds)
    assert s["라벨 정확도"] == 0.8 and s["혼동"] == {"동의→확인": 1}
    assert s["라벨별"]["동의"]["재현율"] == 0.5


def test_target_outside_recent_window_is_counted():
    msgs = [m(i, "u1", f"의견 {i}", "내용 있음") for i in range(1, 8)]
    msgs.append(m(8, "u2", "저도요", "동의", reply_to="msg_1"))  # 최근 5개는 msg_3~7
    d = {"id": "d", "members": [], "messages": msgs}
    assert score([d], gold_preds(d))["대상이 최근 메시지 밖"] == 1


def test_rule_baseline():
    recent = DIALOG["messages"][:1]
    assert rule_baseline(m(2, "u2", "ㅇㅋ", ""), recent) == {"reaction": "동의", "reply_to": "msg_1"}
    assert rule_baseline(m(5, "u2", "ㅋㅋㅋ", ""), recent)["reaction"] == "잡담"
    assert rule_baseline(m(4, "u1", "넵!", "", user_reply_to="msg_3"), recent) == {"reaction": "확인", "reply_to": "msg_3"}
    assert rule_baseline(m(9, "u2", "그건 좋은데 일정이 걱정이에요", ""), recent)["reaction"] == "내용 있음"


def test_load_dialogs_reads_pipeline_files(tmp_path):
    saved = {"order": {"members": DIALOG["members"]}, "dialog": {"messages": DIALOG["messages"]}, "labels": {}}
    (tmp_path / "dlg_0001.json").write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "conclusion.md").write_text("무시", encoding="utf-8")
    assert [d["id"] for d in load_dialogs(tmp_path)] == ["dlg_0001"]


def test_load_dialogs_skips_dropped_dialogs(tmp_path):
    kept = {"order": {"members": DIALOG["members"]}, "dialog": {"messages": DIALOG["messages"]},
            "problems": [], "labels": {}}
    dropped = {"order": {"members": DIALOG["members"]}, "dialog": {"messages": DIALOG["messages"]},
               "problems": ["msg_3: 대상 없음"]}  # 형식 검사에 걸려 버린 대화 (라벨 없음)
    (tmp_path / "dlg_0001.json").write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "dlg_0002.json").write_text(json.dumps(dropped, ensure_ascii=False), encoding="utf-8")
    assert [d["id"] for d in load_dialogs(tmp_path)] == ["dlg_0001"]


def test_report_shows_counts_matrix_and_examples():
    preds = gold_preds(DIALOG)
    preds[("dlg_0001", "msg_4")]["reaction"] = "확인"
    text = report(score([DIALOG], preds), "test")
    assert "| 동의 | 2 | 1 | 1 | 50.0% |" in text  # 정답 수, 맞힘, 틀림, 재현율
    assert "| 동의 | 0 | **1** | 0 | 1 | 0 |" in text  # 혼동표 행: 동의를 확인으로 1개
    assert "**동의→확인** 1개" in text and "[dlg_0001 msg_4] 넵" in text
