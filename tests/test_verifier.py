"""검증기 연결: task, 근거(ID, 이름, 내용) 전달 / 점수 / 오류는 실패 / 전부 걸러지면 skipped."""
import asyncio

from app.schemas.write import ConclusionRequest, StructureRequest, SummaryRequest
from app.services.verifier import Evidence, PassThroughVerifier, VerifyResult, owner_in_evidence
from app.services.writer import Writer
from tests.conftest import BOARD, MEMBERS, SCOPE, FakeLLM, msg


class RecordingVerifier:
    """받은 값을 기록하고 정해진 결과를 돌려주는 가짜 검증기."""

    def __init__(self, result=None, error=None, delay=0.0):
        self.calls = []
        self.result = result or VerifyResult(passed=True, score=0.9)
        self.error, self.delay = error, delay

    async def verify(self, task, sentence, evidence):
        self.calls.append((task, sentence, evidence))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.result


def structure_req(message=None, recent=()):
    return StructureRequest(
        **SCOPE, agenda_title="MVP 범위", members=MEMBERS,
        message=message or msg("msg_4", "u2", "일정이 빠듯한 건 동의합니다"), recent_messages=list(recent),
        now="2026-11-24",
    )


def point(text="12/11 일정이 빠듯함", **kw):
    return {"text": text, "type": "의견", "stance": "찬성", "reason": None, "target": "일정", "owner": None,
            "due_text": None, "due": None, "answer_to": None, "evidence": ["msg_4"], **kw}


def structure_llm(*points):
    llm = FakeLLM()
    llm.queue("structure", *[{"points": list(points or [point()])}] * 2)
    return llm


async def test_passthrough_fails_without_evidence():
    r = await PassThroughVerifier().verify("structure", "x", [])
    assert not r.passed and r.reason == "근거 없음"


async def test_verifier_gets_task_speaker_and_score():
    v = RecordingVerifier()
    r = await Writer(structure_llm(), verifier=v).structure(structure_req())
    task, sentence, evidence = v.calls[0]
    assert task == "structure" and sentence == "12/11 일정이 빠듯함"
    assert evidence[0] == Evidence(message_id="msg_4", speaker="서연", text="일정이 빠듯한 건 동의합니다")
    assert r.points[0].verify_score == 0.9


async def test_all_dropped_is_skipped():
    v = RecordingVerifier(result=VerifyResult(passed=False, score=0.1))
    r = await Writer(structure_llm(), verifier=v).structure(structure_req())
    assert r.status == "skipped" and r.points == []


async def test_verifier_error_drops_point():
    v = RecordingVerifier(error=RuntimeError("모델 로드 실패"))
    r = await Writer(structure_llm(), verifier=v).structure(structure_req())
    assert r.status == "skipped"  # 통과시키지 않음


async def test_verifier_timeout_drops_point():
    v = RecordingVerifier(delay=0.2)
    r = await Writer(structure_llm(), verifier=v, verify_timeout=0.05).structure(structure_req())
    assert r.status == "skipped"


async def test_todo_sentence_has_owner_and_due():
    v = RecordingVerifier()
    llm = structure_llm(point("디자인 시안 1차", type="할 일", stance="없음", owner="u2", due_text="금요일까지"))
    await Writer(llm, verifier=v).structure(structure_req(msg("msg_4", "u2", "시안은 제가 금요일까지 올릴게요")))
    assert v.calls[0][1] == "서연 담당: 디자인 시안 1차 (마감: 금요일까지)"  # 담당자, 마감도 검증


def test_owner_in_evidence():
    ev = [Evidence(message_id="msg_2", speaker="지민", text="하준님 시안 좀 부탁해요"),
          Evidence(message_id="msg_3", speaker="서연", text="넵 제가 할게요")]
    assert owner_in_evidence("서연", ev)  # 맡겠다고 한 사람 (보낸 사람)
    assert owner_in_evidence("하준", ev)  # 부탁받은 사람 (이름이 나옴)
    assert not owner_in_evidence("도윤", ev)  # 말하지도, 이름이 나오지도 않음


async def test_todo_verified_with_previous_messages():
    v = RecordingVerifier()
    recent = [msg("msg_1", "u3", "점심 뭐 먹죠"), msg("msg_2", "u1", "핀터레스트 링크 몇 개 공유해주실 분?"),
              msg("msg_3", "u3", "저도 궁금해요")]
    llm = structure_llm(point("참고 링크 공유", type="할 일", stance="없음", owner="u2"))
    r = await Writer(llm, verifier=v).structure(structure_req(msg("msg_4", "u2", "넵 찾아서 올려둘게요"), recent))
    assert [e.message_id for e in v.calls[0][2]] == ["msg_2", "msg_3", "msg_4"]  # 앞 메시지 2개 + 근거
    assert r.points[0].evidence == ["msg_4"]  # 응답의 근거는 그대로


async def test_opinion_verified_with_two_previous_messages():
    """"15장 정도요"만 보면 무엇이 15장인지 모르므로 의견도 앞 메시지 2개를 같이 본다."""
    v = RecordingVerifier()
    recent = [msg("msg_1", "u3", "점심 뭐 먹죠"), msg("msg_2", "u1", "발표 자료 몇 장으로 할까요?"),
              msg("msg_3", "u3", "음 글쎄요")]
    r = await Writer(structure_llm(point("발표 자료 15장 정도")), verifier=v).structure(
        structure_req(msg("msg_4", "u2", "15장 정도요"), recent))
    assert [e.message_id for e in v.calls[0][2]] == ["msg_2", "msg_3", "msg_4"]
    assert r.points[0].evidence == ["msg_4"]  # 응답의 근거는 그대로


async def test_verify_context_zero_checks_only_evidence():
    v = RecordingVerifier()
    await Writer(structure_llm(), verifier=v, verify_context=0).structure(
        structure_req(recent=[msg("msg_3", "u1", "일정 어때요")]))
    assert [e.message_id for e in v.calls[0][2]] == ["msg_4"]


async def test_todo_with_wrong_owner_becomes_request():
    v = RecordingVerifier()
    llm = structure_llm(point("디자인 시안 1차", type="할 일", stance="없음", owner="u3", due_text="금요일까지"))
    r = await Writer(llm, verifier=v).structure(  # 하준(u3)은 말하지도, 이름도 안 나옴
        structure_req(msg("msg_4", "u2", "제가 올릴게요"), [msg("msg_3", "u1", "시안 누가 올릴까요")]))
    p = r.points[0]
    assert (p.type, p.owner, p.due) == ("요청", None, None)  # 버리지 않고 맡은 사람 없는 요청으로
    assert v.calls[0][1] == "디자인 시안 1차"  # 담당자 없이 내용만 검증


async def test_conclusion_todo_uses_previous_messages_and_owner_rule():
    v = RecordingVerifier()
    llm = FakeLLM()
    todo = {"task": "참고 링크 공유", "due_text": None, "due": None, "evidence": ["msg_10"], "existing_todo_id": None}
    llm.queue("conclusion", {"decision": None, "open_issues": [],
                             "todos": [{**todo, "owner_ids": ["u2"]}, {**todo, "owner_ids": ["u3"]}]})
    req = ConclusionRequest(**SCOPE, agenda_title="범위", members=MEMBERS, board=BOARD, base_date="2026-11-25",
                            evidence_messages=[msg("msg_3", "u1", "범위 줄이죠"),
                                               msg("msg_9", "u1", "링크 공유해주실 분?"),
                                               msg("msg_10", "u2", "넵 찾아서 올려둘게요")])
    r = await Writer(llm, verifier=v, conclusion_client=llm).conclusion(req)
    assert [t.owner_ids for t in r.draft.todos] == [["u2"]]  # 하준(u3)은 담당자 근거 없음
    assert [x.text for x in r.draft.open_issues] == ["참고 링크 공유"]  # 버리지 않고 미결 사항으로
    assert [e.message_id for e in v.calls[0][2]] == ["msg_3", "msg_9", "msg_10"]


async def test_summary_verifies_against_board_items():
    v = RecordingVerifier()
    llm = FakeLLM()
    llm.queue("summary", {"sentences": [{"text": "놓친 내용 요약을 뺄지는 의견이 갈려 있어요.", "evidence": ["c3"]}]})
    await Writer(llm, verifier=v).summary(SummaryRequest(**SCOPE, agenda_title="범위", board=BOARD))
    task, _, evidence = v.calls[0]
    assert task == "summary" and evidence[0].message_id == "c3"
    assert "반대: 서연" in evidence[0].text


# ---------- NLI 검증기 (모델 대신 가짜 scorer) ----------
from app.services.verifier import NLIVerifier, build_verifier, missing_numbers, premise_of  # noqa: E402

EV = [Evidence(message_id="msg_37", speaker="현우", text="연사 리스트는 오늘 밤까지 제가 뽑아볼게요.")]


def scorer(entailment, neutral=0.0, contradiction=0.0, seen=None):
    def f(premise, hypothesis):
        if seen is not None:
            seen.append((premise, hypothesis))
        return {"entailment": entailment, "neutral": neutral, "contradiction": contradiction}
    return f


async def test_nli_passes_when_entailed():
    seen = []
    r = await NLIVerifier(scorer(0.9, seen=seen)).verify("conclusion", "현우가 오늘 밤까지 연사 리스트를 뽑기로 함", EV)
    assert (r.passed, r.score) == (True, 0.9)
    assert seen == [("현우: 연사 리스트는 오늘 밤까지 제가 뽑아볼게요.", "현우가 오늘 밤까지 연사 리스트를 뽑기로 함")]


async def test_nli_reason_contradiction_or_no_support():
    v = NLIVerifier(scorer(0.1, neutral=0.1, contradiction=0.8))
    assert (await v.verify("conclusion", "현우가 연사 리스트를 안 뽑기로 함", EV)).reason == "모순"
    v = NLIVerifier(scorer(0.1, neutral=0.8, contradiction=0.1))
    r = await v.verify("conclusion", "현우가 연사 섭외 비용을 정함", EV)
    assert (r.passed, r.reason) == (False, "근거 없음")


async def test_threshold_is_setting():
    v = NLIVerifier(scorer(0.6), threshold=0.7)
    assert not (await v.verify("conclusion", "현우가 연사 리스트를 뽑기로 함", EV)).passed


async def test_numbers_not_in_evidence_fail_without_model():
    seen = []
    r = await NLIVerifier(scorer(0.99, seen=seen)).verify("conclusion", "현우가 연사 섭외에 50만 원을 쓰기로 함", EV)
    assert (r.passed, r.reason, seen) == (False, "근거에 없는 숫자: 50", [])  # 모델을 부르지 않음


async def test_numbers_in_evidence_are_fine_and_summary_skips_number_check():
    ev = [Evidence(message_id="msg_29", speaker="현우", text="3:2로 연사 초빙이 앞서네요.")]
    assert missing_numbers("3:2로 연사 초빙이 앞섬", ev) == []
    r = await NLIVerifier(scorer(0.9)).verify("summary", "의견 3개 중 2개가 일치해요", EV)
    assert r.passed


async def test_nli_without_evidence_fails():
    r = await NLIVerifier(scorer(0.99)).verify("structure", "x", [])
    assert (r.passed, r.reason) == (False, "근거 없음")


def test_premise_lists_speaker_and_text():
    ev = [*EV, Evidence(message_id="msg_38", speaker="다은", text="굿굿")]
    assert premise_of(ev) == "현우: 연사 리스트는 오늘 밤까지 제가 뽑아볼게요.\n다은: 굿굿"


def test_build_verifier_falls_back_when_model_cannot_load():
    assert isinstance(build_verifier("pass", "x", 0.5), PassThroughVerifier)
    assert isinstance(build_verifier("nli", "없는-모델/이름", 0.5), PassThroughVerifier)  # 불러오기 실패
