"""POST /process-message 요청과 응답.

백엔드는 메시지마다 이 주소 하나만 부른다. AI 서버가 안에서
반응 분류 → 구조화 → 관계 판단 → 현황판 → 진행을 이어서 처리한다.
AI 서버는 아무것도 저장하지 않으므로 지금 상태(state)를 매번 전부 받는다.
"""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.board import BoardResponse, ClusterIn, PointIn, ReactionIn
from app.schemas.common import Member, Message, Scope
from app.schemas.write import AgendaForm, OpenItem, Point

StepStatus = Literal["ok", "skipped", "failed", "not_ready"]


class Participation(BaseModel):
    member_id: str
    message_count: int = 0
    last_spoke_at: datetime | None = None


class LastAction(BaseModel):
    type: str
    at: datetime
    targets: list[str] = Field(default_factory=list)


class State(BaseModel):
    """백엔드가 저장해둔 지금 안건의 상태. 새 안건이면 전부 비어 있음."""

    points: list[PointIn] = Field(default_factory=list, description="지금까지 포인트 (speaker 포함)")
    clusters: list[ClusterIn] = Field(default_factory=list)
    reactions: list[ReactionIn] = Field(default_factory=list)
    open_items: list[OpenItem] = Field(default_factory=list, description="현황판 확인 필요 칸 항목")
    participation: list[Participation] = Field(default_factory=list)
    stage: str | None = Field(None, description="직전 단계")
    open_vote: bool = False
    last_actions: list[LastAction] = Field(default_factory=list)


class ProcessRequest(Scope):
    message: Message
    recent_messages: list[Message] = Field(default_factory=list, description="앞 메시지 3~5개 (답장 대상 포함)")
    agenda_title: str
    agenda_form: AgendaForm | None = None
    members: list[Member]
    now: date
    state: State = Field(default_factory=State)


class ReactionOut(BaseModel):
    reaction: Literal["내용 있음", "동의", "반대", "확인", "잡담"]
    reply_to: str | None = None
    reply_confidence: float | None = None


class NewPoint(Point):
    speaker: str = Field(description="말한 사람 member_id. 백엔드가 저장했다가 다음 state.points에 다시 보냄")


class Action(BaseModel):
    type: Literal["none", "message", "vote_suggest", "nudge"] = "none"
    text: str | None = None
    buttons: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)


class Steps(BaseModel):
    """단계별 결과. not_ready는 아직 코드가 없는 단계 (연 담당, 들어오면 채움)."""

    reaction: StepStatus = "not_ready"
    structure: StepStatus = "skipped"
    relate: StepStatus = "not_ready"
    board: StepStatus = "ok"
    facilitate: StepStatus = "not_ready"


class ProcessResponse(BaseModel):
    reaction: ReactionOut | None = None
    new_points: list[NewPoint] = Field(default_factory=list)
    clusters: list[ClusterIn] = Field(default_factory=list, description="바뀐 뒤 묶음 전체")
    board: BoardResponse
    action: Action = Field(default_factory=Action)
    steps: Steps = Field(default_factory=Steps)
