"""POST /process-message 요청과 응답.

백엔드는 메시지마다 이 주소 하나만 부른다. AI 서버가 안에서
반응 분류 → 구조화 → 관계 판단 → 현황판 → 진행을 이어서 처리한다.

AI 서버는 아무것도 저장하지 않는다. 대신 안건 상태(state)를 응답에 통째로 돌려주고,
백엔드는 그걸 안건마다 저장했다가 다음 요청에 그대로 넣는다 (안을 볼 필요 없음).
요약(/write/summary)과 결론(/write/conclusion)도 같은 state를 받는다.

백엔드와 약속한 형식은 이 파일의 요청·응답뿐이다. state 안은 AI가 마음대로 바꿔도 되고,
바꾸면 STATE_VERSION을 올리고 State에서 옛 형식을 변환한다 (저장돼 있던 state가 계속 들어오므로).
"""
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.board import BoardResponse, ClusterIn, PointIn, ReactionIn
from app.schemas.common import AssignedTodo, Member, Message, Scope
from app.schemas.facilitate import ActionType, LastAction, Participation, Stage
from app.schemas.write import AgendaForm, ConclusionDraft, Point

StepStatus = Literal["ok", "skipped", "failed", "not_ready"]
STATE_VERSION = 1


class State(BaseModel):
    """AI가 만들고 고치는 안건 상태. 백엔드는 읽거나 고치지 않고 저장했다가 그대로 다시 보낸다."""

    version: int = STATE_VERSION
    messages: list[Message] = Field(default_factory=list, description="포인트나 반응이 나온 메시지 (결론의 근거)")
    points: list[PointIn] = Field(default_factory=list, description="지금까지 포인트 (말한 사람 포함)")
    clusters: list[ClusterIn] = Field(default_factory=list, description="포인트 묶음")
    reactions: list[ReactionIn] = Field(default_factory=list, description="동의, 반대, 확인 반응")
    participation: list[Participation] = Field(default_factory=list, description="팀원별 메시지 수")
    stage: Stage | None = Field(None, description="회의 단계 (진행 규칙이 씀)")
    last_actions: list[LastAction] = Field(default_factory=list, description="AI가 한 진행 멘트 (같은 멘트 반복 방지)")


class Vote(BaseModel):
    status: Literal["none", "open", "closed"] = Field("none", description="이 안건의 투표 상태")
    result: dict[str, int] | None = Field(None, description="마감된 투표의 선택지별 표 수 (없어도 됨)")


class ProcessRequest(Scope):
    message: Message
    recent_messages: list[Message] = Field(default_factory=list, description="앞 메시지 3~5개 (답장 대상 포함)")
    agenda_title: str
    agenda_form: AgendaForm | None = None
    members: list[Member]
    vote: Vote = Field(default_factory=Vote)
    state: State | None = Field(None, description="직전 응답의 state 그대로. 안건의 첫 메시지면 null")


class ReactionOut(BaseModel):
    reaction: Literal["내용 있음", "동의", "반대", "확인", "잡담"]
    reply_to: str | None = None
    reply_confidence: float | None = None


class NewPoint(Point):
    speaker: str = Field(description="말한 사람 member_id")


class Button(BaseModel):
    label: str = Field(description="화면에 보일 글자")
    action: str = Field(description="백엔드가 분기할 값: open_vote(투표 만들기), end([종료]와 같음)")


class Action(BaseModel):
    type: ActionType = Field("none", description="모르는 type이 와도 text가 있으면 채팅에 올리면 됨")
    text: str | None = Field(None, description="채팅방에 Pubble 메시지로 올릴 멘트")
    buttons: list[Button] = Field(default_factory=list)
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


# ---------- 요약, 결론: 저장된 state를 그대로 보냄 ----------
class SummaryIn(Scope):
    agenda_title: str
    members: list[Member]
    state: State | None = Field(None, description="이 안건의 마지막 /process-message 응답 state")


class ConclusionIn(SummaryIn):
    existing_todos: list[AssignedTodo] = Field(default_factory=list, description="이미 할당된 할 일 (다시 만들지 않음)")
    vote: Vote = Field(default_factory=Vote, description="이 안건의 투표. 마감(closed)이고 result가 있으면 결론에 반영")
    previous_draft: ConclusionDraft | None = Field(None, description="수정 요청 때: 직전 결론 초안 그대로")
    revision_request: str | None = Field(None, description="수정 요청 때: 사람이 쓴 수정 요청 글")
