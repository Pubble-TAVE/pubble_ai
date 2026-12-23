"""짧은 형식(변환, 되돌리기, 입력 자르기)과 학습 데이터 만들기."""
import json
from collections import Counter
from datetime import date, datetime

import pytest

from app.schemas.common import Member, Message
from app.services import short_format as sf
from pipeline.clients import UsageLog
from pipeline.label import label_dialog
from pipeline.train_data import split_dialogs, structure_examples, summary_examples
from tests.test_pipeline import DIALOG, ORDER, FakeClaude

BASE = date(2026, 11, 24)  # 화요일


def point(**kw):
    return {"text": "2시에 만나기", "type": "제안", "stance": "찬성", "reason": None, "target": None, "owner": None,
            "due_text": None, "due": None, "answer_to": None, "evidence": ["msg_5"], **kw}


@pytest.mark.parametrize("p, line", [
    (point(), "제안|찬성|2시에 만나기"),
    (point(target="회의 시간"), "제안|찬성|2시에 만나기|회의 시간"),
    (point(reason="다들 됨"), "제안|찬성|2시에 만나기|이유=다들 됨"),
    (point(type="할 일", stance="없음", owner="u2", due_text="금요일까지", due="2026-11-27", answer_to="msg_3-1",
           evidence=["msg_3", "msg_5"]),
     "할 일|없음|2시에 만나기|담당=u2|마감=금요일까지|답=msg_3-1|근거=msg_3,msg_5"),
    (point(type="할 일", owner="u2", due_text="주말까지", due="2026-11-29"),  # 코드가 못 읽는 마감은 날짜도 씀
     "할 일|찬성|2시에 만나기|담당=u2|마감=주말까지|날짜=2026-11-29"),
])
def test_encode_and_back(p, line):
    assert sf.encode([p], "msg_5", BASE) == line
    assert sf.decode(line, "msg_5", BASE) == {"points": [p]}


def test_no_points():
    assert sf.encode([], "msg_5", BASE) == "없음"
    assert sf.decode("없음\n", "msg_5", BASE) == {"points": []}


def test_separator_in_value():
    line = sf.encode([point(text="A|B\n고르기"), point()], "msg_5", BASE)
    assert [p["text"] for p in sf.decode(line, "msg_5", BASE)["points"]] == ["A/B 고르기", "2시에 만나기"]


@pytest.mark.parametrize("raw", ["", "제안|찬성", "제안|찬성|", "제안|찬성|내용|주제|뭔지 모를 칸"])
def test_unreadable_raises(raw):
    with pytest.raises(ValueError):
        sf.decode(raw, "msg_5", BASE)


def test_long_recent_is_cut_but_new_message_is_not():
    msg = lambda i, t: Message(id=f"msg_{i}", member_id="u1", sent_at=datetime(2026, 11, 24, 21, i), text=t)
    args = ("안건", None, [Member(id="u1", name="지민")], msg(9, "새" * 500), [msg(i, "앞" * 400) for i in range(3)], [], BASE)
    user = sf.structure_user(*args)
    assert len(user) <= sf.MAX_USER_CHARS
    assert "새" * 500 in user and "앞" * 100 not in user and "[msg_0]" in user
    assert "출력 형식" not in user  # 고정 지시문은 system에


async def _labeled():
    return {"order": ORDER, "dialog": DIALOG, "labels": await label_dialog(ORDER, DIALOG, FakeClaude(), UsageLog())}


async def test_examples_from_labels():
    d = await _labeled()
    before = json.dumps(d, ensure_ascii=False)
    skipped = Counter()
    rows = structure_examples(d, skipped)
    assert [r["at"] for r in rows] == [k for k, e in d["labels"]["structure"].items() if not e["problems"]]
    for r in rows:
        want = d["labels"]["structure"][r["at"]]["points"]
        got = sf.decode(r["messages"][2]["content"], r["at"], date.fromisoformat(r["base"]))["points"]
        assert [(p["text"], p["type"], p["owner"], p["due"], p["evidence"]) for p in got] == \
               [(p["text"], p["type"], p.get("owner"), p.get("due"), p["evidence"]) for p in want]
    assert json.dumps(d, ensure_ascii=False) == before  # 원본은 그대로


async def test_wrong_attribution_is_skipped():
    d = await _labeled()
    entry = d["labels"]["structure"]["msg_2"]
    entry["points"] = [{**entry["points"][0], "evidence": ["msg_1"]}]
    skipped = Counter()
    assert "msg_2" not in [r["at"] for r in structure_examples(d, skipped)]
    assert skipped["새 메시지가 근거에 없는 포인트"] == 1
    assert "msg_2" in [r["at"] for r in structure_examples(d, Counter(), clean=False)]


async def test_summary_with_unknown_evidence_is_skipped():
    d = await _labeled()
    for s in d["labels"]["summaries"]:
        s["raw"] = json.dumps({"sentences": [{"text": "x", "evidence": ["c999"]}]})
    skipped = Counter()
    assert summary_examples(d, skipped) == [] and skipped["근거 ID가 틀린 요약"] == 4


def test_split_keeps_form_ratio():
    ds = [{"order": {"id": f"dlg_{i}", "form": "선택" if i % 3 else "공유"}} for i in range(90)]
    train, valid = split_dialogs(ds, 9)
    assert len(train) == 81 and Counter(d["order"]["form"] for d in valid) == {"선택": 6, "공유": 3}
    assert not {d["order"]["id"] for d in train} & {d["order"]["id"] for d in valid}
    assert split_dialogs(ds[::-1], 9) == (train, valid)
