"""진행 규칙 테스트. 표의 상황마다 하나 이상. 모델 호출 없음."""
from datetime import datetime, timedelta

from app.config import facilitate_settings
from app.schemas.board import BoardRequest, BoardResponse, ClusterIn, ClusterPointIn, PointIn
from app.schemas.common import Member, Message
from app.schemas.facilitate import LastAction, Participation
from app.services.board import compute_board
from app.services.facilitate import Facilitator

MEMBERS = [Member(id="u1", name="지민"), Member(id="u2", name="서연"), Member(id="u3", name="하준")]
T0 = datetime(2026, 11, 24, 21, 0)


def msg(n):
    return Message(id=f"msg_{n}", member_id="u1", sent_at=T0 + timedelta(minutes=10 * n), text="...")


def point(pid, text, speaker, type="의견", stance="찬성"):
    return {"id": pid, "text": text, "type": type, "stance": stance, "speaker": speaker,
            "evidence": [pid.rsplit("-", 1)[0]]}


def cluster(cid, *rows):
    return {"id": cid, "points": [{"id": i, "relation": r} for i, r in rows]}


def decide(n, points=(), clusters=(), stage="의견 수집", open_vote=False, spoke=("u1", "u2", "u3"), done=(),
           vote_closed=False):
    req = BoardRequest.model_validate({"points": list(points), "clusters": list(clusters)})
    board = BoardResponse.from_domain(compute_board(*req.to_domain()))
    # done: (template, item_id) 또는 (template, item_id, 멘트를 한 메시지 ID)
    last = [LastAction(type="message", at=T0, template=d[0], item_id=d[1], message_id=d[2] if len(d) > 2 else None)
            for d in done]
    return Facilitator().decide(
        message=msg(n), agenda_title="MVP 범위 정하기", members=MEMBERS, board=board,
        points=req.points, clusters=req.clusters, stage=stage, open_vote=open_vote,
        participation=[Participation(member_id=m, message_count=1) for m in spoke], last_actions=last,
        vote_closed=vote_closed)


# 일치(c1: 지민, 서연), 불일치(c2: 지민 vs 하준), 신규(혼자인 하준 제안)
P_COMMON = [point("msg_1-1", "MVP 범위 줄이기", "지민", "제안"), point("msg_2-1", "범위 줄이기", "서연")]
P_SPLIT = [point("msg_1-2", "놓친 내용 요약 빼기", "지민", "제안"),
           point("msg_3-1", "놓친 내용 요약 빼기", "하준", stance="반대")]
P_NEW = [point("msg_4-1", "투표는 라이브러리로", "하준", "제안")]
C = [cluster("c1", ("msg_1-1", "같음"), ("msg_2-1", "같음")),
     cluster("c2", ("msg_1-2", "같음"), ("msg_3-1", "반대"))]
ALL = [*P_COMMON, *P_SPLIT, *P_NEW]


def tags(r):
    return [x.tag for x in r.lines]


def test_agenda_start_card_is_not_ours():
    r = decide(1, stage=None)  # 회의 시작 카드는 백엔드가 보냄
    assert (r.type, r.title, r.stage) == ("none", None, "의견 수집")


def test_nothing_new_means_no_action():
    r = decide(2, points=P_COMMON, clusters=C[:1])
    assert (r.type, r.stage) == ("none", "의견 수집")


def test_first_full_board_summarizes_and_nudges_silent_members():
    r = decide(5, points=ALL, clusters=C, spoke=("u1", "u2"))
    assert (r.type, r.template, r.targets, r.stage) == ("nudge", "midpoint", ["u3"], "정리 중")
    assert r.title == "지금까지의 의견을 정리했어요." and r.note == "하준님 의견도 궁금해요."
    assert tags(r) == ["일치", "불일치", "신규"]  # 빈 칸(확인 필요)은 줄이 없음
    assert (r.lines[0].text, r.lines[0].item_id) == ("MVP 범위 줄이기", "c1")


def test_card_line_shows_top_item_and_rest_count():
    more = [point("msg_5-1", "회의록은 노션에", "지민")]
    r = decide(6, points=[*ALL, *more], clusters=C)
    new = next(x for x in r.lines if x.tag == "신규")
    assert new.text.endswith(" 외 1개") and new.item_id in {"solo:msg_4-1", "solo:msg_5-1"}


def test_midpoint_is_said_once():
    r = decide(6, points=ALL, clusters=C, stage="정리 중", done=[("midpoint", None)])
    assert r.template != "midpoint"


def test_new_idea_without_reaction_gets_asked_after_wait():
    quiet = dict(points=P_NEW, spoke=("u3",))  # 전원 참여가 아니라 칸별 정리는 안 나옴
    assert decide(10, **quiet).template is None  # msg_4 뒤로 6개뿐
    r = decide(14, **quiet)
    assert (r.template, r.item_id) == ("new_idea", "solo:msg_4-1")
    assert r.title == "새 아이디어에 대한 의견을 확인해 주세요." and r.lines[0].text == "투표는 라이브러리로"
    assert [(b.label, b.action, b.item_id) for b in r.buttons] == [("의견 확인", "view_item", "solo:msg_4-1")]
    named = [{**P_NEW[0], "target": "투표 구현"}]  # 대상이 있으면 제목에 씀
    assert decide(14, points=named, spoke=("u3",)).title == "투표 구현에 대한 의견을 확인해 주세요."
    assert decide(15, **quiet, done=[("new_idea", "solo:msg_4-1")]).template is None


def test_repeated_claim_in_split_is_deadlock():
    repeat = point("msg_5-1", "놓친 내용 요약 빼기", "하준", stance="반대")
    clusters = [cluster("c2", ("msg_1-2", "같음"), ("msg_3-1", "반대"), ("msg_5-1", "반대"))]
    r = decide(6, points=[*P_SPLIT, repeat], clusters=clusters)
    assert (r.template, r.item_id, r.stage) == ("deadlock", "c2", "교착")
    assert tags(r) == ["불일치", "다음 단계"] and r.lines[0].item_id == "c2"


def test_two_options_and_no_new_option_suggests_vote_once():
    pts = [point("msg_1-1", "Qwen 1.7B", "지민", "제안"), point("msg_2-1", "Qwen 4B", "서연", "제안")]
    assert decide(8, points=pts, spoke=("u1", "u2")).template != "vote"  # msg_2 뒤로 6개뿐
    r = decide(12, points=pts, spoke=("u1", "u2"))
    assert (r.type, r.template, r.stage) == ("vote_suggest", "vote", "수렴")
    assert [(b.label, b.action) for b in r.buttons] == [("투표 만들기", "open_vote")]
    assert (r.vote.question, r.vote.options) == ("MVP 범위 정하기", ["Qwen 1.7B", "Qwen 4B"])  # 공통 대상이 없으면 안건 이름
    assert decide(12, points=pts, spoke=("u1", "u2"), open_vote=True).template != "vote"
    assert decide(13, points=pts, spoke=("u1", "u2"), done=[("vote", None)]).template != "vote"


def test_everyone_spoke_and_quiet_sweeps():
    r = decide(9, points=P_COMMON, clusters=C[:1])  # 마지막 포인트 msg_2, 7개 지남
    assert (r.template, r.stage) == ("sweep", "결론 준비") and tags(r) == ["일치", "다음 단계"]
    assert decide(9, points=P_COMMON, clusters=C[:1], spoke=("u1", "u2")).template != "sweep"


def test_sweep_guides_remaining_columns_in_order():
    ask = {**point("msg_5-1", "시안은 언제 나오나", "지민", "질문", "없음")}
    r = decide(12, points=[*ALL, ask], clusters=C, stage="정리 중", done=[("midpoint", None), ("vote", None)])
    assert r.template == "sweep" and tags(r) == ["일치", "불일치", "다음 단계"]
    assert r.lines[-1].text == "확인 필요, 신규, 불일치 순서로 하나씩 정리해 주세요."


def test_end_after_sweep_when_no_split():
    r = decide(10, points=P_COMMON, clusters=C[:1], stage="결론 준비", done=[("sweep", None)])
    assert (r.template, r.title) == ("end", "회의를 마무리할까요?")
    assert [(b.label, b.action) for b in r.buttons] == [("종료", "end")]
    assert r.lines[0].text == "일치 1개가 있어요."


def test_end_waits_for_vote_while_split_remains():
    args = dict(points=[*P_COMMON, *P_SPLIT], clusters=C, stage="결론 준비")
    voted = [("sweep", None), ("vote", None), ("midpoint", None)]
    assert decide(10, **args, done=[("sweep", None), ("midpoint", None)], open_vote=True).template != "end"
    assert decide(10, **args, done=voted, open_vote=True).template != "end"  # 투표 진행 중
    assert decide(10, **args, done=voted, vote_closed=True).template == "end"  # 투표 마감


def test_suggested_but_unopened_vote_is_not_over():
    # 투표를 제안만 하고 아무도 안 열었으면(status none) 불일치가 남아 있는 동안 마무리 안내를 하지 않음
    args = dict(points=[*P_COMMON, *P_SPLIT], clusters=C, stage="수렴")
    assert decide(10, **args, done=[("sweep", None), ("vote", None), ("midpoint", None)]).template != "end"


def test_actions_wait_for_message_gap():
    # 단톡방처럼 메시지 사이가 길어서 시간 쉬기는 안 걸려도, 반응 없는 신규가 여러 개면 연달아 묻지 않음
    pts = [point("msg_1-1", "투표는 라이브러리로", "하준"), point("msg_2-1", "회의록은 노션에", "지민")]
    kw = dict(points=pts, spoke=("u1", "u2"))  # 전원 참여 전이라 칸별 정리는 안 나옴
    first = decide(12, **kw)
    assert first.template == "new_idea"
    asked = [("new_idea", first.item_id, "msg_12")]
    assert decide(14, **kw, done=asked).type == "none"  # 멘트 뒤로 메시지 2개
    second = decide(17, **kw, done=asked)  # 메시지 5개 지남
    assert second.template == "new_idea" and second.item_id != first.item_id


def test_old_last_actions_without_message_id_use_time_only():
    # 저장돼 있던 state의 last_actions에는 message_id가 없음 → 지금처럼 시간만 봄
    pts = [point("msg_1-1", "투표는 라이브러리로", "하준"), point("msg_2-1", "회의록은 노션에", "지민")]
    first = decide(12, points=pts, spoke=("u1", "u2"))
    r = decide(13, points=pts, spoke=("u1", "u2"), done=[("new_idea", first.item_id)])
    assert r.template == "new_idea" and r.item_id != first.item_id


def test_no_new_idea_nudge_after_wrap_up():
    pts = [point("msg_1-1", "투표는 라이브러리로", "하준")]
    assert decide(12, points=pts, spoke=("u1", "u2")).template == "new_idea"
    # 칸별 정리와 마무리 안내를 한 뒤에는 반응 없는 신규가 있어도 묻지 않음
    assert decide(12, points=pts, spoke=("u1", "u2"), done=[("sweep", None), ("end", None)]).type == "none"
    assert decide(12, points=pts, spoke=("u1", "u2"), done=[("sweep", None)]).template != "new_idea"


def test_cooldown_after_recent_action():
    recent = [LastAction(type="message", at=msg(14).sent_at - timedelta(minutes=2), template="midpoint")]
    req = BoardRequest.model_validate({"points": P_NEW})
    board = BoardResponse.from_domain(compute_board(*req.to_domain()))
    r = Facilitator().decide(message=msg(14), agenda_title="안건", members=MEMBERS, board=board, points=req.points,
                             clusters=[], stage="정리 중", open_vote=False,
                             participation=[Participation(member_id="u1", message_count=1)], last_actions=recent)
    assert (r.type, r.stage) == ("none", "정리 중")


def test_vote_options_only_same_target():
    """성격이 다른 제안은 한 투표에 섞지 않는다 (대상이 비슷한 것끼리만, 가장 큰 무리)."""
    from app.services.facilitate import _options

    pts = [PointIn(id="msg_1-1", text="회의 시간 오후 1시 고정", type="제안", stance="찬성", target="회의 시간", evidence=["msg_1"], speaker="u1"),
           PointIn(id="msg_2-1", text="오후 3시로 고정", type="제안", stance="찬성", target="회의 시간대", evidence=["msg_2"], speaker="u2"),
           PointIn(id="msg_3-1", text="불참 시 벌금 5천원", type="제안", stance="찬성", target="불참 벌금", evidence=["msg_3"], speaker="u3")]
    board = _board(pts, [], [])
    assert [i.text for i in _options(board, pts, [])] == ["회의 시간 오후 1시 고정", "오후 3시로 고정"]


def test_vote_question_is_shared_target():
    """질문은 선택지들이 공통으로 가리키는 대상 이름. 글이 같은 선택지는 하나로."""
    menu = lambda n, text, who: {**point(f"msg_{n}-1", text, who, "제안"), "target": "점심 메뉴"}
    r = decide(14, points=[menu(1, "피자", "지민"), menu(2, "치킨", "서연"), menu(3, "치킨", "하준")], spoke=("u1", "u2"))
    assert (r.vote.question, r.vote.options) == ("점심 메뉴", ["피자", "치킨"])
    assert [(x.tag, x.text) for x in r.lines] == [("요약", "점심 메뉴"), ("투표", "피자, 치킨")]


def test_vote_option_drops_opposing_mark():
    """현황판의 "피자 반대"는 선택지에서 "피자"로."""
    pts = [{**point("msg_1-1", "피자", "지민", "제안", "반대"), "target": "점심 메뉴"},
           {**point("msg_2-1", "치킨", "서연", "제안"), "target": "점심 메뉴"}]
    assert decide(14, points=pts, spoke=("u1", "u2")).vote.options == ["피자", "치킨"]


def test_card_as_text():
    r = decide(10, points=P_COMMON, clusters=C[:1], stage="결론 준비", done=[("sweep", None)])
    assert r.as_text() == "회의를 마무리할까요?\n요약: 일치 1개가 있어요.\n종료하면 결론을 정리할게요."


def test_vote_options_capped_by_people():
    """선택지가 많으면 인원이 많은 순으로 vote_max_options개까지 (순서는 현황판 순서)."""
    from dataclasses import replace

    from app.services.facilitate import _options

    pts = [PointIn(id=f"msg_{k}-1", text=f"{k}안", type="제안", stance="찬성", target="장소", evidence=[f"msg_{k}"], speaker=f"u{k}")
           for k in range(1, 5)]
    pts.append(PointIn(id="msg_5-1", text="2안", type="의견", stance="찬성", target="장소", evidence=["msg_5"], speaker="u5"))
    cl = [ClusterIn(id="c1", points=[ClusterPointIn(id="msg_2-1", relation="같음"), ClusterPointIn(id="msg_5-1", relation="같음")])]
    board = _board(pts, cl, [])
    got = _options(board, pts, cl, replace(facilitate_settings, vote_max_options=2))
    assert len(got) == 2 and got[0].text == "2안"


def _board(points, clusters, reactions):
    req = BoardRequest(points=points, clusters=clusters, reactions=reactions)
    return BoardResponse.from_domain(compute_board(*req.to_domain()))

