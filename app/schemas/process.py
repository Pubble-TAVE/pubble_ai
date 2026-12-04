"""POST /process-message 요청과 응답.

백엔드는 메시지마다 이 주소 하나만 부른다. AI 서버가 안에서
반응 분류 → 구조화 → 관계 판단 → 현황판 → 진행을 이어서 처리한다.

AI 서버는 아무것도 저장하지 않는다. 대신 안건 상태(state)를 응답에 통째로 돌려주고,
백엔드는 그걸 안건마다 저장했다가 다음 요청에 그대로 넣는다 (안을 볼 필요 없음).
"""
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.board import BoardResponse, ClusterIn, PointIn, ReactionIn
from app.schemas.common import Member, Message, Scope
from app.schemas.facilitate import ActionType, LastAction, Participation, Stage
from app.schemas.write import AgendaForm, Point

StepStatus = Literal["ok", "skipped", "failed", "not_ready"]


class State(BaseModel):
    """AI가 만들고 고치는 안건 상태. 백엔드는 읽거나 고치지 않고 저장했다가 그대로 다시 보낸다."""

    points: list[PointIn] = Field(default_factory=list, description="지금까지 포인트 (말한 사람 포함)")
    clusters: list[ClusterIn] = Field(default_factory=list, description="포인트 묶음")
    reactions: list[ReactionIn] = Field(default_factory=list, description="동의, 반대, 확인 반응")
    participation: list[Participation] = Field(default_factory=list, description="팀원별 메시지 수")
    stage: Stage | None = Field(None, description="회의 단계 (진행 규칙이 씀)")
    last_actions: list[LastAction] = Field(default_factory=list, description="AI가 한 진행 멘트 (같은 멘트 반복 방지)")


class ProcessRequest(Scope):
    message: Message
    recent_messages: list[Message] = Field(default_factory=list, description="앞 메시지 3~5개 (답장 대상 포함)")
    agenda_title: str
    agenda_form: AgendaForm | None = None
    members: list[Member]
    open_vote: bool = Field(False, description="이 안건에 진행 중인 투표가 있으면 true")
    state: State | None = Field(None, description="직전 응답의 state 그대로. 안건의 첫 메시지면 null")


class ReactionOut(BaseModel):
    reaction: Literal["내용 있음", "동의", "반대", "확인", "잡담"]
    reply_to: str | None = None
    reply_confidence: float | None = None


class NewPoint(Point):
    speaker: str = Field(description="말한 사람 member_id")


class Action(BaseModel):
    type: ActionType = "none"
    text: str | None = Field(None, description="채팅방에 Pubble 메시지로 올릴 멘트")
    buttons: list[str] = Field(default_factory=list, description='"투표 열기" 또는 "종료"')
    targets: list[str] = Field(default_factory=list, description="지목한 팀원 member_id")


class Steps(BaseModel):
    """단계별 결과. not_ready는 그 단계 없이 만든 Processor (테스트용)."""

    reaction: StepStatus = "not_ready"
    structure: StepStatus = "skipped"
    relate: StepStatus = "not_ready"
    board: StepStatus = "ok"
    facilitate: StepStatus = "not_ready"


class ProcessResponse(BaseModel):
    board: BoardResponse
    action: Action = Field(default_factory=Action)
    state: State = Field(description="다음 요청에 그대로 넣을 안건 상태")
    steps: Steps = Field(default_factory=Steps)
