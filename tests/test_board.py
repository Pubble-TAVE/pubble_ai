"""현황판 5칸 계산 테스트. 모델도 API도 쓰지 않는다."""

import pytest
from pydantic import ValidationError

from app.config import BoardSettings
from app.schemas.board import BoardRequest, BoardResponse
from app.services.board import (
    Cluster,
    ClusterPoint,
    ExcludedReaction,
    Point,
    Reaction,
    compute_board,
)


# ---------------------------------------------------------------- 만들기 도구

def point(pid, text, speaker, type="의견", stance="찬성", target=None, anonymous=False,
          owner=None, due=None, reason=None, answer_to=None):
    message_id = pid.rsplit("-", 1)[0]
    return Point(id=pid, text=text, type=type, stance=stance, speaker=speaker,
                 evidence=(message_id,), anonymous=anonymous, reason=reason,
                 target=target, answer_to=answer_to, owner=owner, due=due)


def reaction(rid, speaker, kind="동의", reply_to=None, conf=0.9, anonymous=False):
    return Reaction(id=rid, speaker=speaker, reaction=kind, reply_to=reply_to,
                    reply_confidence=conf, anonymous=anonymous)


def cluster(cid, *pairs):
    return Cluster(cid, tuple(ClusterPoint(pid, relation) for pid, relation in pairs))


def ids(items):
    return [i.id for i in items]


def names(people):
    return [p.name for p in people]


# ---------------------------------------------------------------- v2 예시

def v2_example():
    points = [
        point("msg_4-1", "채팅 요약 필요", "가은", reason="AI 정리글이 김"),
        point("msg_4-2", "참여 독촉 필요", "가은", reason="조용한 사람이 많음"),
        point("msg_4-3", "질의응답 빼기", "가은", stance="반대", reason="비용이 큼"),
        point("msg_5-1", "요약 필수", "윤서", target="msg_4-1"),
        point("msg_5-2", "오해 감지 기능", "윤서", type="제안"),
    ]
    clusters = [cluster("c1", ("msg_4-1", "같음"), ("msg_5-1", "같음"))]
    reactions = [reaction("msg_6", "해원", reply_to="msg_5")]
    return points, clusters, reactions


def test_v2_example():
    points, clusters, reactions = v2_example()
    board = compute_board(points, clusters, reactions)

    assert ids(board.common) == ["c1"]
    assert names(board.common[0].people) == ["가은", "윤서"]
    assert board.common[0].text == "채팅 요약 필요"
    assert board.split == []
    assert ids(board.new) == ["solo:msg_4-2", "solo:msg_4-3", "solo:msg_5-2"]
    # msg_5에 포인트가 2개라 해원의 "ㅇㅋ"는 인원수에서 빠진다
    assert board.excluded_reactions == [ExcludedReaction("msg_6", "대상 메시지에 포인트 여러 개")]


def test_evidence_stays_inside_input():
    points, clusters, reactions = v2_example()
    board = compute_board(points, clusters, reactions)
    allowed = {e for p in points for e in p.evidence} | {r.id for r in reactions}
    for item in [*board.common, *board.split, *board.new, *board.need_check, *board.todos]:
        assert item.evidence
        assert set(item.evidence) <= allowed


def test_same_input_same_output():
    points, clusters, reactions = v2_example()
    assert compute_board(points, clusters, reactions) == compute_board(points, clusters, reactions)


# ---------------------------------------------------------------- 공통, 갈림, 새로움

def test_new_becomes_common_when_someone_agrees():
    points = [point("msg_1-1", "홍대 가자", "민수", type="제안")]
    assert ids(compute_board(points, [], []).new) == ["solo:msg_1-1"]

    board = compute_board(points, [], [reaction("msg_2", "지은", reply_to="msg_1")])
    assert ids(board.common) == ["solo:msg_1-1"]
    assert board.new == []
    assert names(board.common[0].people) == ["민수", "지은"]


def test_disagree_reaction_makes_split():
    points = [point("msg_1-1", "홍대 가자", "민수", type="제안")]
    board = compute_board(points, [], [reaction("msg_2", "지은", "반대", reply_to="msg_1")])
    assert ids(board.split) == ["solo:msg_1-1"]
    assert names(board.split[0].opponents) == ["지은"]
    assert board.common == [] and board.new == []


def test_opposite_relation_makes_split():
    points = [
        point("msg_1-1", "채팅 요약 필요", "가은"),
        point("msg_2-1", "요약은 필요 없음", "지호", stance="반대"),
    ]
    board = compute_board(points, [cluster("c1", ("msg_1-1", "같음"), ("msg_2-1", "반대"))], [])
    assert ids(board.split) == ["c1"]
    assert names(board.split[0].people) == ["가은"]
    assert names(board.split[0].opponents) == ["지호"]


def test_stance_against_target_point_makes_split():
    points = [
        point("msg_1-1", "홍대 가자", "민수", type="제안"),
        point("msg_2-1", "너무 멀어요", "지은", stance="반대", target="msg_1-1", reason="멀다"),
    ]
    board = compute_board(points, [], [])
    assert ids(board.split) == ["solo:msg_1-1"]
    assert names(board.split[0].opponents) == ["지은"]
    assert board.split[0].opponents[0].reason == "멀다"
    assert board.new == []  # 지은의 반대 포인트가 혼자 새로움으로 또 뜨지 않는다


def test_agree_on_opposing_point_joins_opposition():
    points = [
        point("msg_1-1", "채팅 요약 필요", "가은"),
        point("msg_2-1", "요약은 필요 없음", "지호", stance="반대"),
    ]
    clusters = [cluster("c1", ("msg_1-1", "같음"), ("msg_2-1", "반대"))]
    board = compute_board(points, clusters, [reaction("msg_3", "서연", reply_to="msg_2")])
    assert names(board.split[0].opponents) == ["지호", "서연"]


def test_same_person_counts_once():
    points = [point("msg_1-1", "홍대 가자", "민수", type="제안")]
    reactions = [
        reaction("msg_2", "민수", reply_to="msg_1"),  # 자기 의견에 동의
        reaction("msg_3", "지은", reply_to="msg_1"),
        reaction("msg_4", "지은", reply_to="msg_1"),
    ]
    board = compute_board(points, [], reactions)
    assert names(board.common[0].people) == ["민수", "지은"]


def test_person_who_changed_mind_follows_latest_message():
    points = [point("msg_1-1", "홍대 가자", "민수", type="제안")]
    agree_then_disagree = [
        reaction("msg_2", "지은", "동의", reply_to="msg_1"),
        reaction("msg_5", "지은", "반대", reply_to="msg_1"),
    ]
    board = compute_board(points, [], agree_then_disagree)
    assert names(board.split[0].opponents) == ["지은"]
    assert names(board.split[0].people) == ["민수"]

    disagree_then_agree = [
        reaction("msg_2", "지은", "반대", reply_to="msg_1"),
        reaction("msg_5", "지은", "동의", reply_to="msg_1"),
    ]
    board = compute_board(points, [], disagree_then_agree)
    assert names(board.common[0].people) == ["민수", "지은"]
    assert board.split == []

    # 입력 목록의 순서가 메시지 순서와 달라도 메시지 번호가 큰 쪽을 따른다
    board = compute_board(points, [], list(reversed(agree_then_disagree)))
    assert names(board.split[0].opponents) == ["지은"]
    board = compute_board(points, [], list(reversed(disagree_then_agree)))
    assert names(board.common[0].people) == ["민수", "지은"]


# ---------------------------------------------------------------- 반응 제외 기준

def test_unreliable_reactions_are_excluded():
    points = [point("msg_1-1", "홍대 가자", "민수", type="제안")]
    reactions = [
        reaction("msg_2", "지은", reply_to="msg_1", conf=0.3),
        reaction("msg_3", "하나", reply_to=None),
        reaction("msg_4", "보라", reply_to="msg_1", conf=None),
        reaction("msg_5", "다온", reply_to="msg_99"),
    ]
    board = compute_board(points, [], reactions)
    assert ids(board.new) == ["solo:msg_1-1"]
    assert [(e.id, e.why) for e in board.excluded_reactions] == [
        ("msg_2", "확신도 낮음"),
        ("msg_3", "대상 없음"),
        ("msg_4", "확신도 낮음"),
        ("msg_5", "대상 메시지에 포인트 없음"),
    ]


def test_confidence_threshold_comes_from_settings():
    points = [point("msg_1-1", "홍대 가자", "민수", type="제안")]
    reactions = [reaction("msg_2", "지은", reply_to="msg_1", conf=0.3)]
    board = compute_board(points, [], reactions, settings=BoardSettings(reaction_confidence_min=0.2))
    assert ids(board.common) == ["solo:msg_1-1"]


def test_confirm_reaction_is_ignored():
    points = [point("msg_1-1", "홍대 가자", "민수", type="제안")]
    board = compute_board(points, [], [reaction("msg_2", "지은", "확인", reply_to="msg_1")])
    assert ids(board.new) == ["solo:msg_1-1"]
    assert board.excluded_reactions == []


# ---------------------------------------------------------------- 익명

def test_anonymous_is_counted_and_labeled():
    points = [point("msg_1-1", "홍대 가자", "민수", type="제안")]
    reactions = [reaction("msg_2", "철수", reply_to="msg_1", anonymous=True)]
    board = compute_board(points, [], reactions)
    assert names(board.common[0].people) == ["민수", "익명 1"]
    assert "철수" not in str(board)  # 익명의 실제 이름은 나가지 않는다


def test_anonymous_can_be_left_out_by_setting():
    points = [point("msg_1-1", "홍대 가자", "민수", type="제안")]
    reactions = [reaction("msg_2", "철수", reply_to="msg_1", anonymous=True)]
    board = compute_board(points, [], reactions, settings=BoardSettings(count_anonymous=False))
    assert ids(board.new) == ["solo:msg_1-1"]
    assert names(board.new[0].people) == ["민수"]


def test_anonymous_labels_follow_first_appearance():
    points = [
        point("msg_1-1", "A안", "민수", type="제안", anonymous=True),
        point("msg_2-1", "B안", "지은", type="제안", anonymous=True),
    ]
    board = compute_board(points, [], [])
    assert names(board.new[0].people) == ["익명 1"]
    assert names(board.new[1].people) == ["익명 2"]


# ---------------------------------------------------------------- 확인 필요

def test_unanswered_question_needs_check():
    points = [point("msg_1-1", "실시간으로 가능한가요?", "지현", type="질문", stance="없음", target="연")]
    board = compute_board(points, [], [])
    assert ids(board.need_check) == ["msg_1-1"]
    assert board.need_check[0].target == "연"
    assert board.new == []  # 질문은 새로움에 안 들어간다


def test_answer_removes_question_from_need_check():
    points = [
        point("msg_1-1", "실시간으로 가능한가요?", "지현", type="질문", stance="없음", target="연"),
        point("msg_2-1", "가능해요", "연", type="정보", stance="없음", answer_to="msg_1-1"),
    ]
    board = compute_board(points, [], [])
    assert board.need_check == []
    assert board.new == []  # 답 포인트가 새로움에 또 뜨지 않는다


def test_askers_own_follow_up_is_not_an_answer():
    points = [
        point("msg_1-1", "실시간으로 가능한가요?", "지현", type="질문", stance="없음", target="연"),
        point("msg_2-1", "급하진 않아요", "지현", type="정보", stance="없음", answer_to="msg_1-1"),
    ]
    assert ids(compute_board(points, [], []).need_check) == ["msg_1-1"]


def test_answer_far_above_still_resolves_the_question():
    points = [
        point("msg_1-1", "실시간으로 가능한가요?", "지현", type="질문", stance="없음", target="연"),
        point("msg_2-1", "요약 필요", "가은"),
        point("msg_3-1", "독촉 필요", "윤서"),
        point("msg_9-1", "가능해요", "연", type="정보", stance="없음", answer_to="msg_1-1"),
    ]
    assert compute_board(points, [], []).need_check == []


def test_only_the_linked_question_is_resolved():
    points = [
        point("msg_1-1", "실시간으로 가능한가요?", "지현", type="질문", stance="없음", target="연"),
        point("msg_2-1", "비용은요?", "윤서", type="질문", stance="없음", target="전원"),
        point("msg_3-1", "가능해요", "연", type="정보", stance="없음", answer_to="msg_2-1"),
    ]
    assert ids(compute_board(points, [], []).need_check) == ["msg_1-1"]


def test_unknown_answer_to_is_ignored():
    points = [
        point("msg_1-1", "실시간으로 가능한가요?", "지현", type="질문", stance="없음", target="연"),
        point("msg_2-1", "가능해요", "연", type="정보", stance="없음", answer_to="msg_99-1"),
    ]
    assert ids(compute_board(points, [], []).need_check) == ["msg_1-1"]  # 없는 ID는 무시, 오류 없음


def test_target_alone_is_not_an_answer():
    # target은 주제 텍스트다. 질문 ID가 들어 있어도 답으로 치지 않는다 (답은 answer_to로만).
    points = [
        point("msg_1-1", "실시간으로 가능한가요?", "지현", type="질문", stance="없음", target="연"),
        point("msg_2-1", "가능해요", "연", type="정보", stance="없음", target="msg_1-1"),
    ]
    assert ids(compute_board(points, [], []).need_check) == ["msg_1-1"]


# ---------------------------------------------------------------- 할 일

def test_todo_point_goes_to_todos():
    points = [point("msg_1-1", "회의록 정리", "가은", type="할 일", stance="없음", owner="가은", due="2026-12-06")]
    board = compute_board(points, [], [])
    assert ids(board.todos) == ["msg_1-1"]
    assert (board.todos[0].owner, board.todos[0].due) == ("가은", "2026-12-06")
    assert board.new == []


def test_todo_without_owner_falls_back_to_speaker():
    points = [point("msg_1-1", "예약은 제가 할게요", "민수", type="할 일", stance="없음")]
    assert compute_board(points, [], []).todos[0].owner == "민수"


def test_request_accepted_by_recipient_becomes_todo():
    points = [point("msg_1-1", "피그마 확인", "유민", type="요청", stance="없음", target="가은", due="2026-12-01")]
    board = compute_board(points, [], [reaction("msg_2", "가은", reply_to="msg_1")])
    assert board.need_check == []
    assert [(t.owner, t.due) for t in board.todos] == [("가은", "2026-12-01")]


def test_request_stays_open_when_someone_else_agrees():
    points = [point("msg_1-1", "피그마 확인", "유민", type="요청", stance="없음", target="가은")]
    board = compute_board(points, [], [reaction("msg_2", "지현", reply_to="msg_1")])
    assert ids(board.need_check) == ["msg_1-1"]
    assert board.todos == []


def test_request_to_everyone_is_accepted_by_anyone_but_the_asker():
    points = [point("msg_1-1", "피그마 확인", "유민", type="요청", stance="없음")]
    own = compute_board(points, [], [reaction("msg_2", "유민", reply_to="msg_1")])
    assert ids(own.need_check) == ["msg_1-1"]  # 요청한 사람 본인의 동의는 수락이 아니다

    board = compute_board(points, [], [reaction("msg_2", "가은", reply_to="msg_1")])
    assert board.need_check == [] and [t.owner for t in board.todos] == ["가은"]


def test_request_with_target_everyone_is_accepted_by_anyone_but_the_asker():
    points = [point("msg_1-1", "피그마 확인", "유민", type="요청", stance="없음", target="전원")]
    own = compute_board(points, [], [reaction("msg_2", "유민", reply_to="msg_1")])
    assert ids(own.need_check) == ["msg_1-1"]

    board = compute_board(points, [], [reaction("msg_2", "가은", reply_to="msg_1")])
    assert board.need_check == [] and [t.owner for t in board.todos] == ["가은"]


def test_todo_point_answering_a_request_resolves_it():
    points = [
        point("msg_1-1", "피그마 확인", "유민", type="요청", stance="없음", target="가은"),
        point("msg_2-1", "제가 할게요", "가은", type="할 일", stance="없음", answer_to="msg_1-1", owner="가은"),
    ]
    board = compute_board(points, [], [])
    assert board.need_check == []
    assert ids(board.todos) == ["msg_2-1"]


def test_response_to_non_claim_point_falls_back_to_solo():
    points = [
        point("msg_1-1", "예약", "민수", type="할 일", stance="없음", owner="민수"),
        point("msg_2-1", "좋아요", "지은", target="msg_1-1"),
    ]
    board = compute_board(points, [], [])
    assert ids(board.todos) == ["msg_1-1"]
    assert ids(board.new) == ["solo:msg_2-1"]


# ---------------------------------------------------------------- 스키마

def v2_request_dict():
    return {
        "points": [
            {"id": "msg_4-1", "text": "채팅 요약 필요", "type": "의견", "stance": "찬성",
             "reason": "AI 정리글이 김", "evidence": ["msg_4"], "speaker": "가은"},
            {"id": "msg_5-1", "text": "요약 필수", "type": "의견", "stance": "찬성",
             "target": "msg_4-1", "evidence": ["msg_5"], "speaker": "윤서"},
            {"id": "msg_5-2", "text": "오해 감지 기능", "type": "제안", "stance": "찬성",
             "evidence": ["msg_5"], "speaker": "윤서", "anonymous": True},
        ],
        "clusters": [{"id": "c1", "points": [{"id": "msg_4-1", "relation": "같음"},
                                              {"id": "msg_5-1", "relation": "같음"}]}],
        "reactions": [{"id": "msg_6", "speaker": "해원", "reaction": "동의",
                       "reply_to": "msg_5", "reply_confidence": 0.9}],
    }


def test_request_to_response_round_trip():
    request = BoardRequest.model_validate(v2_request_dict())
    points, clusters, reactions = request.to_domain()
    board = compute_board(points, clusters, reactions)
    dumped = BoardResponse.from_domain(board).model_dump()

    assert set(dumped) == {"common", "split", "new", "need_check", "todos"}
    assert [i["id"] for i in dumped["common"]] == ["c1"]
    assert dumped["new"][0]["people"][0]["name"] == "익명 1"
    # 제외된 반응은 응답에는 없고 계산 결과에만 남는다 (평가용)
    assert board.excluded_reactions == [ExcludedReaction("msg_6", "대상 메시지에 포인트 여러 개")]


def test_answer_to_passes_through_the_schema():
    data = v2_request_dict()
    data["points"] += [
        {"id": "msg_7-1", "text": "가능한가요?", "type": "질문", "stance": "없음", "target": "전원",
         "evidence": ["msg_7"], "speaker": "윤서"},
        {"id": "msg_8-1", "text": "가능해요", "type": "정보", "stance": "없음", "answer_to": "msg_7-1",
         "evidence": ["msg_8"], "speaker": "연"},
    ]
    points, clusters, reactions = BoardRequest.model_validate(data).to_domain()
    assert {p.id: p.answer_to for p in points}["msg_8-1"] == "msg_7-1"
    assert "msg_7-1" not in ids(compute_board(points, clusters, reactions).need_check)


def test_request_rejects_unknown_values():
    data = v2_request_dict()
    data["points"][0]["type"] = "감탄"
    with pytest.raises(ValidationError):
        BoardRequest.model_validate(data)

    data = v2_request_dict()
    data["reactions"][0]["reaction"] = "내용 있음"
    with pytest.raises(ValidationError):
        BoardRequest.model_validate(data)


def test_mention_without_stance_is_not_support():
    """남의 안을 정리만 한 사람(입장 없음)은 찬성 인원에서 뺀다. 근거에는 남는다."""
    points = [point("msg_1-1", "피자", "지현", type="제안", stance="찬성"),
              point("msg_2-1", "후보: 피자", "연", type="정보", stance="없음")]
    cl = [Cluster("c1", (ClusterPoint("msg_2-1", "같음"), ClusterPoint("msg_1-1", "같음")))]
    board = compute_board(points, cl, [])
    assert not board.common and [p.name for p in board.new[0].people] == ["지현"]
    assert board.new[0].text == "피자" and set(board.new[0].evidence) == {"msg_1", "msg_2"}


def test_facts_without_stance_still_counted():
    """모두 입장이 없는 묶음(같은 사실)은 전처럼 사람을 센다."""
    points = [point("msg_1-1", "서버 다운", "지현", type="정보", stance="없음"),
              point("msg_2-1", "서버 다운", "연", type="정보", stance="없음")]
    cl = [Cluster("c1", (ClusterPoint("msg_1-1", "같음"), ClusterPoint("msg_2-1", "같음")))]
    assert len(compute_board(points, cl, []).common) == 1


def test_only_opponent_voiced_is_not_split():
    """찬성 쪽이 정리만 한 사람뿐이고 반대 쪽만 입장이 있으면 찬성 0명 불일치가 아니라 반대한 사람의 의견으로 둔다."""
    points = [point("msg_1-1", "후보: 피자", "연", type="정보", stance="없음"),
              point("msg_2-1", "피자", "지현", type="의견", stance="반대")]
    cl = [Cluster("c1", (ClusterPoint("msg_1-1", "같음"), ClusterPoint("msg_2-1", "반대")))]
    board = compute_board(points, cl, [])
    assert not board.split and not board.common
    item = board.new[0]
    assert item.text == "피자 반대" and [p.name for p in item.people] == ["지현"] and not item.opponents
    assert set(item.evidence) == {"msg_1", "msg_2"}


def test_only_opponents_voiced_two_people_is_common():
    """반대한 사람이 둘이면 서로 같은 의견이라 일치."""
    points = [point("msg_1-1", "후보: 피자", "연", type="정보", stance="없음"),
              point("msg_2-1", "피자", "지현", type="의견", stance="반대"),
              point("msg_3-1", "피자", "도윤", type="의견", stance="반대")]
    cl = [Cluster("c1", (ClusterPoint("msg_1-1", "같음"), ClusterPoint("msg_2-1", "반대"), ClusterPoint("msg_3-1", "반대")))]
    board = compute_board(points, cl, [])
    assert not board.split and board.common[0].text == "피자 반대" and [p.name for p in board.common[0].people] == ["지현", "도윤"]


# ---------------------------------------------------------------- 현황판 카드용 값 (title, summary, point_type, quote_id)

def card(item):
    return item.title, item.summary, item.point_type, item.quote_id, item.opponent_quote_id


def test_card_title_is_target_and_summary_is_text():
    board = compute_board([point("msg_1-1", "3시로 고정", "지민", type="제안", target="회의 시간")], [], [])
    assert card(board.new[0]) == ("회의 시간", "3시로 고정", "제안", "msg_1", None)


def test_card_without_target_uses_text_once():
    board = compute_board([point("msg_1-1", "3시로 고정", "지민", type="제안")], [], [])
    assert card(board.new[0])[:2] == ("3시로 고정", None)  # 같은 글이 제목과 설명에 두 번 나오지 않음


def test_card_target_point_id_is_not_a_title():
    # 답할 묶음이 없는 응답 포인트의 target은 포인트 ID라 제목으로 쓰지 않음
    ask = point("msg_1-1", "언제 하나", "지민", type="질문", stance="없음")
    reply = point("msg_2-1", "3시가 좋음", "서연", target="msg_1-1")
    board = compute_board([ask, reply], [], [])
    assert board.new[0].title == "3시가 좋음"


def test_card_question_title_is_the_question():
    ask = point("msg_1-1", "시안은 언제 나오나", "지민", type="질문", stance="없음", target="서연")
    item = compute_board([ask], [], []).need_check[0]
    assert card(item) == ("시안은 언제 나오나", None, "질문", "msg_1", None) and item.target == "서연"


def test_card_quotes_both_sides_of_split():
    points = [point("msg_1-1", "요약 빼기", "지민", type="제안", target="요약 기능"),
              point("msg_2-1", "요약 빼기", "서연", stance="반대"),
              point("msg_3-1", "요약 빼기", "하준", stance="반대", reason="제일 많이 씀")]
    clusters = [cluster("c1", ("msg_1-1", "같음"), ("msg_2-1", "반대"), ("msg_3-1", "반대"))]
    item = compute_board(points, clusters, []).split[0]
    assert (item.quote_id, item.opponent_quote_id) == ("msg_1", "msg_3")  # 이유를 말한 쪽이 대표


def test_card_quotes_reaction_when_opponent_only_reacted():
    points = [point("msg_1-1", "요약 빼기", "지민", type="제안")]
    item = compute_board(points, [], [reaction("msg_2", "서연", "반대", reply_to="msg_1")]).split[0]
    assert (item.quote_id, item.opponent_quote_id) == ("msg_1", "msg_2")


def test_card_does_not_quote_someone_who_changed_sides():
    # 지민이 나중에 반대로 바꿈 → 찬성 쪽 대표 발언은 남아 있는 서연 것
    points = [point("msg_1-1", "요약 빼기", "지민", type="제안"), point("msg_2-1", "요약 빼기", "서연"),
              point("msg_3-1", "요약 빼기", "지민", stance="반대", reason="다시 보니 필요함")]
    clusters = [cluster("c1", ("msg_1-1", "같음"), ("msg_2-1", "같음"), ("msg_3-1", "반대"))]
    item = compute_board(points, clusters, []).split[0]
    assert (item.quote_id, item.opponent_quote_id) == ("msg_2", "msg_3")


def test_card_values_are_in_response():
    board = compute_board([point("msg_1-1", "3시로 고정", "지민", type="제안", target="회의 시간")], [], [])
    dumped = BoardResponse.from_domain(board).model_dump()["new"][0]
    assert {k: dumped[k] for k in ("title", "summary", "point_type", "quote_id", "opponent_quote_id")} == {
        "title": "회의 시간", "summary": "3시로 고정", "point_type": "제안", "quote_id": "msg_1", "opponent_quote_id": None}


def test_old_saved_board_without_card_values_still_loads():
    old = {"id": "c1", "text": "요약 빼기", "evidence": ["msg_1"]}
    board = BoardResponse.model_validate({"common": [old], "split": [], "new": [], "need_check": [], "todos": []})
    assert board.common[0].title is None


def test_proposer_giving_in_is_not_split():
    """제안한 사람도 반대에 동의하면 찬성 0명 → 불일치가 아니라 "안 반대"로 일치."""
    points = [point("msg_1-1", "메일로 공유", "수아", type="제안"),
              point("msg_2-1", "메일로 공유", "다은", stance="반대", reason="반응 먼저 보기")]
    clusters = [cluster("c1", ("msg_1-1", "같음"), ("msg_2-1", "반대"))]
    assert len(compute_board(points, clusters, []).split) == 1  # 물러나기 전에는 불일치
    board = compute_board(points, clusters, [reaction("msg_3", "수아", reply_to="msg_2")])
    assert board.split == [] and names(board.common[0].people) == ["다은", "수아"]
    assert board.common[0].text == "메일로 공유 반대" and board.common[0].quote_id == "msg_2"


def test_proposer_withdrawing_alone_is_new():
    points = [point("msg_1-1", "3시로 고정", "지민", type="제안"), point("msg_2-1", "3시로 고정", "지민", stance="반대")]
    clusters = [cluster("c1", ("msg_1-1", "같음"), ("msg_2-1", "반대"))]
    board = compute_board(points, clusters, [])
    assert board.split == [] and board.new[0].text == "3시로 고정 반대"


# ---------------------------------------------------------------- 시험지 확인에서 나온 문제 (2027-01-02)

def test_agreement_to_message_with_one_offer_and_facts_counts():
    """"QA 끝났고 10시 배포 어때요?" → "ㅇㅋ". 처음에 반대했던 유진도 마음을 바꾼 것으로 센다."""
    points = [
        point("msg_1-1", "10시 배포", "채원", type="제안"),
        point("msg_1-2", "QA 완료", "채원", type="정보", stance="없음"),
        point("msg_2-1", "10시 배포", "유진", stance="반대"),
    ]
    clusters = [cluster("c1", ("msg_1-1", "같음"), ("msg_2-1", "반대"))]
    assert ids(compute_board(points, clusters, []).split) == ["c1"]
    board = compute_board(points, clusters, [reaction("msg_3", "유진", reply_to="msg_1")])
    assert board.split == []
    assert names(board.common[0].people) == ["채원", "유진"]


def test_agreement_to_message_with_many_offers_counts_for_all():
    points = [
        point("msg_1-1", "메인은 A안", "지민", type="제안"),
        point("msg_1-2", "랜딩은 B안", "지민", type="제안"),
    ]
    board = compute_board(points, [], [reaction("msg_2", "민재", reply_to="msg_1")])
    assert [names(i.people) for i in board.common] == [["지민", "민재"], ["지민", "민재"]]


def test_opposition_to_message_with_many_offers_is_excluded():
    points = [
        point("msg_1-1", "메인은 A안", "지민", type="제안"),
        point("msg_1-2", "랜딩은 B안", "지민", type="제안"),
    ]
    board = compute_board(points, [], [reaction("msg_2", "민재", kind="반대", reply_to="msg_1")])
    assert board.split == []
    assert board.excluded_reactions == [ExcludedReaction("msg_2", "대상 메시지에 포인트 여러 개")]


def test_answer_with_stance_is_counted_and_resolves_the_question():
    """"투표 중이에요, 어느 쪽이세요?" → "B로 갑니다"는 답이면서 B안 찬성이다."""
    points = [
        point("msg_1-1", "B안 선택", "하준"),
        point("msg_2-1", "어느 쪽인지", "시우", type="질문", stance="없음", target="전원"),
        point("msg_3-1", "B안 선택", "민재", answer_to="msg_2-1"),
    ]
    board = compute_board(points, [cluster("c1", ("msg_1-1", "같음"), ("msg_3-1", "같음"))], [])
    assert names(board.common[0].people) == ["하준", "민재"]
    assert board.need_check == []


def model_choice(last_text="1.7B 선택", last_target="모델 크기"):
    points = [
        point("msg_1-1", "4B 선택", "유진", target="모델 크기"),
        point("msg_2-1", last_text, "서연", type="제안", target=last_target),
        point("msg_3-1", "4B 선택", "서연", stance="반대", target="모델 크기"),
    ]
    return points, [cluster("c1", ("msg_1-1", "같음"), ("msg_3-1", "반대"))]


def test_moving_to_the_other_option_settles_the_split():
    points, clusters = model_choice()
    assert ids(compute_board(points, clusters, []).split) == ["c1"]
    board = compute_board(points, clusters, [reaction("msg_4", "유진", reply_to="msg_2")])
    assert board.split == []
    assert {i.text: sorted(names(i.people)) for i in board.common} == {
        "1.7B 선택": ["서연", "유진"], "4B 선택 반대": ["서연", "유진"]}


def test_agreeing_to_decide_later_does_not_settle_the_split():
    points, clusters = model_choice("모델 크기는 다음에 정하기")
    board = compute_board(points, clusters, [reaction("msg_4", "유진", reply_to="msg_2")])
    assert ids(board.split) == ["c1"]


def test_agreeing_on_another_topic_does_not_settle_the_split():
    points, clusters = model_choice("금요일 배포", "배포일")
    board = compute_board(points, clusters, [reaction("msg_4", "유진", reply_to="msg_2")])
    assert ids(board.split) == ["c1"]


def test_split_stays_while_one_supporter_has_not_moved():
    points, clusters = model_choice()
    points.append(point("msg_1-9", "4B 선택", "민재", target="모델 크기"))
    clusters = [cluster("c1", ("msg_1-1", "같음"), ("msg_1-9", "같음"), ("msg_3-1", "반대"))]
    board = compute_board(points, clusters, [reaction("msg_4", "유진", reply_to="msg_2")])
    assert ids(board.split) == ["c1"]
