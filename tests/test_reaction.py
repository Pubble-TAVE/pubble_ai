"""반응 분류 테스트. LLM은 가짜로 (정해둔 답을 돌려줌)."""
import json
from datetime import datetime

import pytest

from app.schemas.common import Member, Message, Source
from app.services.reaction import GUIDE, ReactionClassifier, build_prompt


class FakeLLM:
    """정해둔 답을 차례로 돌려주는 가짜 LLM (conftest의 것과 같은 방식, 서버 없이 돌게 여기 둠)."""

    source = Source.api

    def __init__(self):
        self.answers, self.calls = [], []

    def queue(self, _task, *answers):
        self.answers.extend(answers)

    async def complete(self, system: str, user: str) -> str:
        self.calls.append(user)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)


MEMBERS = [Member(id="u1", name="지민"), Member(id="u2", name="서연"), Member(id="u3", name="하준")]


def m(i, member, text, reply=None, minute=0):
    return Message(id=i, member_id=member, sent_at=datetime(2026, 11, 24, 21, minute), text=text, user_reply_to=reply)


RECENT = [m("msg_3", "u1", "놓친 내용 요약은 빼죠", minute=10), m("msg_4", "u2", "시안은 제가 금요일까지 올릴게요", minute=25)]


async def run(answer, message, recent=RECENT, *more):
    llm = FakeLLM()
    llm.queue("reaction", answer, *more)
    result = await ReactionClassifier(llm, max_retries=1).classify(message, recent, MEMBERS)
    return result, llm


async def test_agreement_points_to_recent_message():
    r, _ = await run({"reaction": "동의", "reply_to": "msg_3", "reply_confidence": 0.8}, m("msg_5", "u3", "ㅇㅋ"))
    assert (r.reaction, r.reply_to, r.reply_confidence, r.status) == ("동의", "msg_3", 0.8, "ok")


async def test_user_reply_wins_with_full_confidence():
    msg = m("msg_5", "u3", "좋아요", reply="msg_4")
    r, _ = await run({"reaction": "동의", "reply_to": "msg_3", "reply_confidence": 0.4}, msg)
    assert (r.reply_to, r.reply_confidence) == ("msg_4", 1.0)


async def test_user_reply_outside_recent_is_kept():
    msg = m("msg_9", "u3", "그건 좀..", reply="msg_1")
    r, _ = await run({"reaction": "반대", "reply_to": None, "reply_confidence": 0}, msg)
    assert (r.reaction, r.reply_to, r.reply_confidence) == ("반대", "msg_1", 1.0)


async def test_content_message_has_no_target_even_with_user_reply():
    msg = m("msg_6", "u3", "점 표시만 해도 충분할 듯요", reply="msg_3")
    r, _ = await run({"reaction": "내용 있음", "reply_to": "msg_3", "reply_confidence": 1}, msg)
    assert (r.reaction, r.reply_to, r.reply_confidence) == ("내용 있음", None, None)


async def test_chitchat_has_no_target():
    r, _ = await run({"reaction": "잡담", "reply_to": "msg_4", "reply_confidence": 0.9}, m("msg_5", "u3", "ㅋㅋㅋ"))
    assert (r.reaction, r.reply_to) == ("잡담", None)


@pytest.mark.parametrize("bad", ["msg_99", "msg_7", None])
async def test_target_outside_recent_becomes_null(bad):
    r, _ = await run({"reaction": "동의", "reply_to": bad, "reply_confidence": 0.9}, m("msg_5", "u3", "저도요"))
    assert (r.reaction, r.reply_to, r.reply_confidence) == ("동의", None, 0.0)


async def test_confidence_is_clamped():
    r, _ = await run({"reaction": "확인", "reply_to": "msg_4", "reply_confidence": 3}, m("msg_5", "u1", "넵"))
    assert r.reply_confidence == 1.0


async def test_bad_answer_is_retried():
    r, llm = await run("이건 JSON 아님", m("msg_5", "u3", "ㅇㅋ"), RECENT,
                       {"reaction": "동의", "reply_to": "msg_4", "reply_confidence": 0.7})
    assert (r.reaction, r.status) == ("동의", "ok") and len(llm.calls) == 2


async def test_unknown_label_is_retried_then_fails_as_content():
    r, llm = await run({"reaction": "감탄"}, m("msg_5", "u3", "와"), RECENT, {"reaction": "동의", "reply_to": "msg_4"})
    # 두 번째 답은 대상이 있는데 확신이 없어서 쓸 수 없음 → 실패하면 내용 있음으로 넘김
    assert (r.reaction, r.status, r.reply_to) == ("내용 있음", "failed", None) and len(llm.calls) == 2


async def test_llm_error_fails_as_content():
    r, _ = await run(RuntimeError("timeout"), m("msg_5", "u3", "ㅇㅋ"), RECENT, RuntimeError("timeout"))
    assert (r.reaction, r.status) == ("내용 있음", "failed")


def test_prompt_has_task_recent_and_target():
    p = build_prompt(m("msg_5", "u3", "좋아요", reply="msg_4"), RECENT, MEMBERS)
    assert p.startswith("[task] reaction")
    assert "[msg_3] 지민" in p and "[msg_4] 서연" in p
    assert p.index("분류할 메시지") < p.index("[msg_5] 하준") and "↩ msg_4에 답장" in p


def test_guide_says_accepting_a_request_is_agreement():
    """현황판은 요청 받은 사람의 동의만 수락으로 셈 (확인은 안 셈). 데이터 생성 규칙과 같게."""
    assert "요청이나 질문을 받은 사람의 수락" in GUIDE and "동의 (확인 아님)" in GUIDE


def test_guide_has_addon_rule():
    """동의, 반대에 말이 덧붙으면 새 이유나 새 안이 있을 때만 내용 있음. 데이터 기준 v2와 같게."""
    assert "새 이유나 새 안이 있으면 내용 있음" in GUIDE
    assert "맞아요 조절이 필요해 보여요" in GUIDE


def test_guide_has_summary_and_greeting_rule():
    """결정을 알리는 정리글에 단 "넵"은 확인, 결정을 묻는 정리글이면 동의, 인사만 하면 잡담."""
    assert "결정을 알리는 정리글" in GUIDE
    assert "결정을 물으며 끝나면 동의" in GUIDE
    assert "인사만 한 말" in GUIDE


def test_guide_has_oppose_reason_rule():
    """판정이나 거절만 하면 반대, 왜 안 되는지가 있으면 내용 있음. 최종 데이터 라벨 기준과 같게."""
    assert "판정만 하는 말도 반대" in GUIDE
    assert "거절하기만 하는 말도 반대" in GUIDE
    assert "짧아도 왜 안 되는지가 있음 → 내용 있음" in GUIDE


def test_guide_has_complaint_and_undecided_rule():
    """거절 없는 투덜댐과 입장을 못 정했다는 말은 잡담."""
    assert "거절 없이 투덜대기만 하는 말" in GUIDE
    assert "아직 입장을 못 정했다는 말" in GUIDE


def test_guide_has_joining_opposition_rule():
    """남의 반대에 맞장구: 이유 있는 반대면 그 메시지에 동의, 거절만 한 말이면 원래 제안에 반대.
    거절만 한 말은 포인트가 없어서 거기에 동의를 달면 현황판에서 안 세짐."""
    assert "그 메시지에 동의" in GUIDE
    assert "원래 제안에 반대 (reply_to도 원래 제안)" in GUIDE
