"""메시지 하나를 받아 반응 분류 → 구조화 → 관계 판단 → 현황판 → 진행을 순서대로 이어 부른다.

안건 상태(state)는 요청으로 받아서 이번 메시지를 반영한 뒤 응답으로 통째로 돌려준다.
백엔드는 안을 보지 않고 저장했다가 다음 요청에 넣는다.

반응 분류(ReactionClassifier), 관계 판단(Relater), 진행(Facilitator)은 연 담당 코드를 그대로 받아 쓴다.
없이 만든 Processor(테스트용)는 그 단계를 건너뛰고 steps에 not_ready로 표시한다.
- 반응 분류 없음: 모든 메시지를 '내용 있음'으로 보고 구조화로 보냄 (반응 저장 없음)
- 관계 판단 없음: 묶음을 그대로 둠 (현황판은 묶음 없는 포인트를 혼자 항목으로 계산)
- 진행 없음: action none, stage는 그대로

한 단계가 실패해도 멈추지 않고 다음 단계를 계속한다. 실패는 steps에 남는다.
"""
import logging
from datetime import date

from app.schemas.board import BoardRequest, BoardResponse, ClusterIn, PointIn, ReactionIn
from app.schemas.common import WriteStatus
from app.schemas.facilitate import LastAction, Participation
from app.schemas.common import Message
from app.schemas.process import (
    Action, Button, ConclusionIn, NewPoint, ProcessRequest, ProcessResponse, ReactionOut, State, Steps, SummaryIn,
)
from app.schemas.relate import RelatePoint
from app.schemas.write import ConclusionRequest, OpenItem, StructureRequest, SummaryRequest
from app.services.board import compute_board
from app.services.facilitate import Facilitator
from app.services.reaction import ReactionClassifier
from app.services.relate import Relater
from app.services.writer import Writer

log = logging.getLogger(__name__)

_STRUCTURE_STEP = {WriteStatus.ok: "ok", WriteStatus.skipped: "skipped", WriteStatus.failed: "failed"}
_KEEP_ACTIONS = 20  # last_actions는 최근 것만 (같은 멘트 반복 방지에 충분)
_BUTTON_ACTIONS = {"투표 열기": "open_vote", "종료": "end"}  # 진행 규칙의 버튼 글자 → 백엔드가 분기할 값


class Processor:
    def __init__(self, writer: Writer, classifier: ReactionClassifier | None = None,
                 relater: Relater | None = None, facilitator: Facilitator | None = None):
        self.writer = writer
        self.classifier = classifier
        self.relater = relater
        self.facilitator = facilitator

    async def process(self, req: ProcessRequest) -> ProcessResponse:
        steps = Steps()
        st = req.state or State()
        msg = req.message
        open_items = _open_items(st)  # 답 안 달린 질문·요청 (이번 메시지가 답인지 구조화가 판단)

        # ① 반응 분류 (실패하면 분류기가 '내용 있음' + failed로 돌려줌)
        reaction: ReactionOut | None = None
        if self.classifier:
            try:
                r = await self.classifier.classify(msg, req.recent_messages, req.members)
                reaction = ReactionOut(reaction=r.reaction, reply_to=r.reply_to, reply_confidence=r.reply_confidence)
                steps.reaction = r.status
            except Exception:
                log.exception("반응 분류 실패: %s", msg.id)
                steps.reaction = "failed"
        content = reaction is None or reaction.reaction == "내용 있음"

        # ② 구조화 (내용 있음일 때만). 기준 날짜는 메시지 보낸 날
        new_points: list[NewPoint] = []
        if content:
            res = await self.writer.structure(StructureRequest(
                project_id=req.project_id, chat_room_id=req.chat_room_id, agenda_id=req.agenda_id,
                agenda_title=req.agenda_title, agenda_form=req.agenda_form, members=req.members,
                message=msg, recent_messages=req.recent_messages, open_items=open_items, now=msg.sent_at.date(),
            ))
            steps.structure = _STRUCTURE_STEP.get(res.status, "failed")
            new_points = [NewPoint(**p.model_dump(), speaker=msg.member_id) for p in res.points]

        # ③ 관계 판단 (새 포인트가 있을 때만). 관계 판단은 바뀐 묶음만 돌려주므로 기존 묶음에 합친다
        clusters = list(st.clusters)
        if self.relater:
            if new_points:
                try:
                    rel = await self.relater.relate(
                        [_relate_point(p) for p in new_points], clusters, [_relate_point(p) for p in st.points])
                    clusters = _merge_clusters(clusters, rel.clusters)
                    steps.relate = rel.status
                except Exception:
                    log.exception("관계 판단 실패: %s", msg.id)
                    steps.relate = "failed"
            else:
                steps.relate = "skipped"

        # ④ 현황판 (규칙): 기존 상태 + 이번에 생긴 것
        points = [*st.points, *map(_to_point_in, new_points)]
        reactions = list(st.reactions)
        if reaction and reaction.reaction in ("동의", "반대", "확인"):
            reactions.append(ReactionIn(id=msg.id, speaker=msg.member_id, reaction=reaction.reaction,
                                        reply_to=reaction.reply_to, reply_confidence=reaction.reply_confidence))
        try:
            board = _board(points, clusters, reactions)
        except Exception:
            log.exception("현황판 계산 실패: %s", msg.id)
            steps.board = "failed"
            board = _EMPTY_BOARD

        # ⑤ 진행 (이번 메시지까지 반영된 포인트, 묶음, 참여로 판단)
        participation = _count(st.participation, req)
        action, stage, last_actions = Action(), st.stage, list(st.last_actions)
        if self.facilitator and steps.board == "ok":
            try:
                f = self.facilitator.decide(
                    message=msg, agenda_title=req.agenda_title, members=req.members, board=board,
                    points=points, clusters=clusters, stage=st.stage, open_vote=req.vote.status == "open",
                    participation=participation, last_actions=st.last_actions,
                    vote_closed=req.vote.status == "closed",
                )
                action = Action(type=f.type, text=f.text, targets=f.targets,
                                buttons=[Button(label=b, action=_BUTTON_ACTIONS.get(b, b)) for b in f.buttons])
                stage = f.stage
                if f.type != "none":
                    last_actions.append(LastAction(type=f.type, at=msg.sent_at, targets=f.targets,
                                                   template=f.template, item_id=f.item_id, message_id=msg.id))
                steps.facilitate = "ok"
            except Exception:
                log.exception("진행 판단 실패: %s", msg.id)
                steps.facilitate = "failed"

        # 결론의 근거로 쓸 메시지: 포인트나 반응이 나온 것만 보관
        messages = list(st.messages)
        if new_points or len(reactions) > len(st.reactions):
            messages.append(msg)
        state = State(messages=messages, points=points, clusters=clusters, reactions=reactions,
                      participation=participation, stage=stage, last_actions=last_actions[-_KEEP_ACTIONS:])
        return ProcessResponse(board=board, action=action, state=state, steps=steps)

    # ---------- 요약, 결론: state로 현황판을 다시 계산해서 글쓰기에 넘김 ----------
    async def summary(self, req: SummaryIn):
        st = req.state or State()
        return await self.writer.summary(SummaryRequest(
            project_id=req.project_id, chat_room_id=req.chat_room_id, agenda_id=req.agenda_id,
            agenda_title=req.agenda_title, members=req.members, board=board_of(st), messages=st.messages))

    async def conclusion(self, req: ConclusionIn):
        st = req.state or State()
        return await self.writer.conclusion(ConclusionRequest(
            project_id=req.project_id, chat_room_id=req.chat_room_id, agenda_id=req.agenda_id,
            agenda_title=req.agenda_title, members=req.members, board=board_of(st),
            evidence_messages=st.messages, base_date=_last_date(st.messages), existing_todos=req.existing_todos,
            vote_result=req.vote.result if req.vote.status == "closed" else None,
            previous_draft=req.previous_draft, revision_request=req.revision_request))


_EMPTY_BOARD = BoardResponse(common=[], split=[], new=[], need_check=[], todos=[])


def _board(points, clusters, reactions) -> BoardResponse:
    req = BoardRequest(points=points, clusters=clusters, reactions=reactions)
    return BoardResponse.from_domain(compute_board(*req.to_domain()))


def board_of(st: State) -> BoardResponse:
    """state로 현황판 계산. 비었거나 실패하면 빈 현황판 (요약, 결론은 skipped)."""
    if not st.points:
        return _EMPTY_BOARD
    try:
        return _board(st.points, st.clusters, st.reactions)
    except Exception:
        log.exception("현황판 계산 실패 (state)")
        return _EMPTY_BOARD


def _last_date(messages: list[Message]) -> date:
    """결론의 기준 날짜: 마지막 근거 메시지 날짜 (없으면 오늘)."""
    return max(m.sent_at for m in messages).date() if messages else date.today()


def _open_items(st: State) -> list[OpenItem]:
    """이번 메시지 전 현황판의 확인 필요 칸."""
    if not st.points:
        return []
    try:
        board = _board(st.points, st.clusters, st.reactions)
    except Exception:
        log.exception("확인 필요 칸 계산 실패")
        return []
    return [OpenItem(id=i.id, text=i.text, speaker=i.people[0].name if i.people else "") for i in board.need_check]


def _relate_point(p: PointIn | NewPoint) -> RelatePoint:
    return RelatePoint(id=p.id, text=p.text, type=p.type, stance=p.stance, speaker=p.speaker)


def _merge_clusters(old: list[ClusterIn], changed: list[ClusterIn]) -> list[ClusterIn]:
    """바뀐 묶음은 같은 ID 자리에 바꿔 넣고, 새 묶음은 뒤에 붙인다."""
    by_id = {c.id: c for c in changed}
    merged = [by_id.pop(c.id, c) for c in old]
    return [*merged, *by_id.values()]


def _count(participation: list[Participation], req: ProcessRequest) -> list[Participation]:
    """이번 메시지를 보낸 사람의 메시지 수를 1 늘린다."""
    out, found = [], False
    for p in participation:
        if p.member_id == req.message.member_id:
            found = True
            p = p.model_copy(update={"message_count": p.message_count + 1, "last_spoke_at": req.message.sent_at})
        out.append(p)
    if not found:
        out.append(Participation(member_id=req.message.member_id, message_count=1, last_spoke_at=req.message.sent_at))
    return out


def _to_point_in(p: NewPoint) -> PointIn:
    return PointIn(id=p.id, text=p.text, type=p.type, stance=p.stance, reason=p.reason, target=p.target,
                   answer_to=p.answer_to, owner=p.owner, due=p.due.isoformat() if p.due else None,
                   evidence=p.evidence, speaker=p.speaker)
