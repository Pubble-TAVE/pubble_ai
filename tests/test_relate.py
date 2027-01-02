"""관계 판단 테스트. LLM은 가짜로 (정해둔 답을 돌려줌). 예시는 합성 대화 기준 v2의 JSON 예시."""
import json

from app.schemas.board import BoardRequest, ClusterIn
from app.schemas.common import Source
from app.schemas.relate import RelatePoint
from app.services.board import compute_board
from app.services.relate import GUIDE, Relater, build_prompt


class FakeLLM:
    """정해둔 답을 차례로 돌려주는 가짜 LLM (서버 없이 돌게 여기 둠)."""

    source = Source.api

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    async def complete(self, system: str, user: str) -> str:
        self.calls.append(user)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)


def pt(pid, text, speaker, stance="찬성", type="의견"):
    return RelatePoint(id=pid, text=text, type=type, stance=stance, speaker=speaker)


# v2 예시: 지민(msg_3)이 놓친 내용 요약 빼기 제안, 서연(msg_4)이 반대
P2 = pt("msg_3-2", "놓친 내용 요약 빼기 (점 표시만)", "지민", type="제안")
P3 = pt("msg_3-3", "투표 오픈소스 라이브러리 사용", "지민", type="제안")
P7 = pt("msg_4-2", "놓친 내용 요약 빼기", "서연", stance="반대")
P10 = pt("msg_6-1", "놓친 내용 요약 빼기", "민재")
EXISTING = [ClusterIn.model_validate({"id": "c1", "points": [{"id": "msg_3-2", "relation": "같음"}]}),
            ClusterIn.model_validate({"id": "c2", "points": [{"id": "msg_3-3", "relation": "같음"}]})]
POINTS = [P2, P3]


def assign(*rows):
    return {"assignments": [{"point_id": p, "cluster": c, "relation": r} for p, c, r in rows]}


def as_dict(result):
    return {c.id: [(p.id, p.relation) for p in c.points] for c in result.clusters}


async def test_opposite_stance_joins_as_opponent():
    llm = FakeLLM(assign(("msg_4-2", "c1", "반대")))
    r = await Relater(llm).relate([P7], EXISTING, POINTS)
    assert r.status == "ok"
    assert as_dict(r) == {"c1": [("msg_3-2", "같음"), ("msg_4-2", "반대")]}  # 바뀐 c1만, c2는 없음


async def test_same_idea_joins_as_same():
    r = await Relater(FakeLLM(assign(("msg_6-1", "c1", "같음")))).relate([P10], EXISTING, POINTS)
    assert as_dict(r) == {"c1": [("msg_3-2", "같음"), ("msg_6-1", "같음")]}


async def test_new_clusters_get_next_ids_and_share_name():
    a = pt("msg_7-1", "회의 정기 요일 정하기", "유진", type="제안")
    b = pt("msg_7-2", "정기 회의 요일 고정", "하준")
    c = pt("msg_7-3", "디자인 시안 툴 바꾸기", "하준", type="제안")
    llm = FakeLLM(assign(("msg_7-1", "new1", "같음"), ("msg_7-2", "new1", "같음"), ("msg_7-3", "new2", "같음")))
    r = await Relater(llm).relate([a, b, c], EXISTING, POINTS)
    assert as_dict(r) == {"c3": [("msg_7-1", "같음"), ("msg_7-2", "같음")], "c4": [("msg_7-3", "같음")]}


async def test_new_cluster_without_base_is_flipped():
    a = pt("msg_8-1", "MVP에 투표 넣기", "유진", stance="반대")
    r = await Relater(FakeLLM(assign(("msg_8-1", "new1", "반대")))).relate([a], EXISTING, POINTS)
    assert as_dict(r) == {"c3": [("msg_8-1", "같음")]}


async def test_point_missing_from_answer_gets_own_cluster():
    r = await Relater(FakeLLM(assign(("msg_4-2", "c1", "반대")))).relate([P7, P10], EXISTING, POINTS)
    assert as_dict(r) == {"c1": [("msg_3-2", "같음"), ("msg_4-2", "반대")], "c3": [("msg_6-1", "같음")]}


async def test_questions_requests_todos_are_not_related():
    q = pt("msg_3-4", "디자인 시안 언제 나오나", "지민", stance="없음", type="질문")
    t = pt("msg_4-4", "디자인 시안 1차", "서연", stance="없음", type="할 일")
    llm = FakeLLM()
    r = await Relater(llm).relate([q, t], EXISTING, POINTS)
    assert (r.status, r.clusters, llm.calls) == ("ok", [], [])


async def test_unknown_cluster_is_retried():
    llm = FakeLLM(assign(("msg_4-2", "c9", "반대")), assign(("msg_4-2", "c1", "반대")))
    r = await Relater(llm, max_retries=1).relate([P7], EXISTING, POINTS)
    assert as_dict(r) == {"c1": [("msg_3-2", "같음"), ("msg_4-2", "반대")]} and len(llm.calls) == 2


async def test_bad_relation_then_failure_leaves_clusters_unchanged():
    llm = FakeLLM(assign(("msg_4-2", "c1", "무관")), "JSON 아님")
    r = await Relater(llm, max_retries=1).relate([P7], EXISTING, POINTS)
    assert (r.status, r.clusters) == ("failed", [])


def test_prompt_lists_cluster_members_and_new_points():
    p = build_prompt([P7], EXISTING, POINTS)
    assert p.startswith("[task] relate")
    assert "- c1\n  - (같음) msg_3-2: 놓친 내용 요약 빼기 (점 표시만) [찬성, 지민]" in p
    assert p.index("새 포인트") < p.index("msg_4-2: 놓친 내용 요약 빼기 [반대, 서연]")


async def test_result_feeds_board_as_split():
    """관계 판단 결과를 현황판에 넣으면 c1이 불일치(split)가 된다."""
    r = await Relater(FakeLLM(assign(("msg_4-2", "c1", "반대")))).relate([P7], EXISTING, POINTS)
    clusters = {c.id: c for c in EXISTING} | {c.id: c for c in r.clusters}
    req = BoardRequest.model_validate({
        "points": [{"id": p.id, "text": p.text, "type": p.type, "stance": p.stance, "speaker": p.speaker,
                    "evidence": [p.id.rsplit("-", 1)[0]]} for p in (P2, P3, P7)],
        "clusters": [c.model_dump() for c in clusters.values()],
    })
    board = compute_board(*req.to_domain())
    assert [i.id for i in board.split] == ["c1"]
    assert [p.name for p in board.split[0].opponents] == ["서연"]


def test_guide_splits_same_topic_by_option():
    """주제가 같아도 안이 다르면 다른 묶음, 같은 안은 이유가 달라도 한 묶음."""
    assert "주제가 같아도 고르는 안이 다르면 다른 묶음" in GUIDE
    assert "이유나 표현이 달라도 나누지 않는다" in GUIDE
    assert "긴 글은 접고 요약만" not in GUIDE  # 다른 안을 한 묶음으로 보여주던 예시
