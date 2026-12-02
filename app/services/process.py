"""메시지 하나를 받아 반응 분류 → 구조화 → 관계 판단 → 현황판 → 진행을 순서대로 이어 부른다.

연 담당 단계(반응 분류, 관계 판단, 진행)는 코드가 들어오면 Processor에 함수로 끼운다.
없으면 그 단계는 건너뛰고 steps에 not_ready로 표시한다.
- 반응 분류 없음: 모든 메시지를 '내용 있음'으로 보고 구조화로 보냄 (반응 저장 없음)
- 관계 판단 없음: 묶음을 그대로 둠 (현황판은 묶음 없는 포인트를 혼자 항목으로 계산)
- 진행 없음: action none

한 단계가 실패해도 멈추지 않고 다음 단계를 계속한다. 실패는 steps에 남는다.
"""
import logging
from collections.abc import Awaitable, Callable

from app.schemas.board import BoardRequest, BoardResponse, ClusterIn, PointIn, ReactionIn
from app.schemas.common import WriteStatus
from app.schemas.process import Action, NewPoint, ProcessRequest, ProcessResponse, ReactionOut, Steps
from app.schemas.write import StructureRequest
from app.services.board import compute_board
from app.services.writer import Writer

log = logging.getLogger(__name__)

Classify = Callable[[ProcessRequest], Awaitable[ReactionOut]]
Relate = Callable[[list[NewPoint], list[ClusterIn]], Awaitable[list[ClusterIn]]]
Facilitate = Callable[[ProcessRequest, BoardResponse], Awaitable[Action]]

_STRUCTURE_STEP = {WriteStatus.ok: "ok", WriteStatus.skipped: "skipped", WriteStatus.failed: "failed"}


class Processor:
    def __init__(self, writer: Writer, classify: Classify | None = None, relate: Relate | None = None,
                 facilitate: Facilitate | None = None):
        self.writer = writer
        self.classify = classify
        self.relate = relate
        self.facilitate = facilitate

    async def process(self, req: ProcessRequest) -> ProcessResponse:
        steps = Steps()
        st = req.state

        # ① 반응 분류
        reaction: ReactionOut | None = None
        if self.classify:
            try:
                reaction = await self.classify(req)
                steps.reaction = "ok"
            except Exception:
                log.exception("반응 분류 실패: %s", req.message.id)
                steps.reaction = "failed"
        content = reaction is None or reaction.reaction == "내용 있음"

        # ② 구조화 (내용 있음일 때만)
        new_points: list[NewPoint] = []
        if content:
            res = await self.writer.structure(StructureRequest(
                project_id=req.project_id, chat_room_id=req.chat_room_id, agenda_id=req.agenda_id,
                agenda_title=req.agenda_title, agenda_form=req.agenda_form, members=req.members,
                message=req.message, recent_messages=req.recent_messages, open_items=st.open_items, now=req.now,
            ))
            steps.structure = _STRUCTURE_STEP.get(res.status, "failed")
            new_points = [NewPoint(**p.model_dump(), speaker=req.message.member_id) for p in res.points]

        # ③ 관계 판단 (새 포인트가 있을 때만)
        clusters = list(st.clusters)
        if new_points and self.relate:
            try:
                clusters = await self.relate(new_points, clusters)
                steps.relate = "ok"
            except Exception:
                log.exception("관계 판단 실패: %s", req.message.id)
                steps.relate = "failed"
        elif self.relate:
            steps.relate = "skipped"

        # ④ 현황판 (규칙): 기존 상태 + 이번에 생긴 것
        reactions = list(st.reactions)
        if reaction and reaction.reaction in ("동의", "반대", "확인"):
            reactions.append(ReactionIn(id=req.message.id, speaker=req.message.member_id, reaction=reaction.reaction,
                                        reply_to=reaction.reply_to, reply_confidence=reaction.reply_confidence))
        try:
            board_req = BoardRequest(points=[*st.points, *map(_to_point_in, new_points)],
                                     clusters=clusters, reactions=reactions)
            board = BoardResponse.from_domain(compute_board(*board_req.to_domain()))
        except Exception:
            log.exception("현황판 계산 실패: %s", req.message.id)
            steps.board = "failed"
            board = BoardResponse(common=[], split=[], new=[], need_check=[], todos=[])

        # ⑤ 진행
        action = Action()
        if self.facilitate and steps.board == "ok":
            try:
                action = await self.facilitate(req, board)
                steps.facilitate = "ok"
            except Exception:
                log.exception("진행 판단 실패: %s", req.message.id)
                steps.facilitate = "failed"

        return ProcessResponse(reaction=reaction, new_points=new_points, clusters=clusters,
                               board=board, action=action, steps=steps)


def _to_point_in(p: NewPoint) -> PointIn:
    return PointIn(id=p.id, text=p.text, type=p.type, stance=p.stance, reason=p.reason, target=p.target,
                   answer_to=p.answer_to, owner=p.owner, due=p.due.isoformat() if p.due else None,
                   evidence=p.evidence, speaker=p.speaker)
