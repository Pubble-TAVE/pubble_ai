"""글 쓰기 3개 task(구조화, 상황 요약, 결론)의 요청/응답.

기준 문서: 노션 '구조화 출력 JSON 스키마 확정' 카드, '합성 대화 데이터 생성 기준 (v2)',
'[백엔드 전달] 바뀐 기능 + AI 서버 API 초안'
"""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.board import BoardResponse
from app.schemas.common import AssignedTodo, Evidenced, Member, Message, Scope, TodoItem, WriteMeta

PointType = Literal["제안", "의견", "질문", "요청", "정보", "할 일"]
Stance = Literal["찬성", "반대", "조건부", "없음"]
AgendaForm = Literal["아이디어 모으기", "선택", "진행 공유", "문제 해결"]


# ---------- 구조화: 메시지 → 포인트 ----------
class OpenItem(BaseModel):
    """지금 현황판 확인 필요 칸에 있는 질문·요청."""

    id: str  # 포인트 ID (msg_N-순번)
    text: str
    speaker: str


class StructureRequest(Scope):
    agenda_title: str
    agenda_form: AgendaForm | None = None
    members: list[Member]
    message: Message = Field(description="반응 분류가 '내용 있음'으로 본 메시지")
    recent_messages: list[Message] = Field(
        default_factory=list, description="같은 안건의 앞 메시지 3~5개. 답장 대상 메시지가 없으면 추가해서 보냄"
    )
    open_items: list[OpenItem] = Field(default_factory=list)
    now: date = Field(description="기준 날짜 ('담주까지' 같은 상대 날짜 계산용)")


class Point(BaseModel):
    """필드 순서 고정 (학습 데이터 형식과 같음)."""

    id: str = Field(description="코드가 붙임: 메시지 ID + 순번 (msg_4-1)")
    text: str
    type: PointType
    stance: Stance
    reason: str | None = None
    target: str | None = Field(None, description="무엇에 대한 말인지 주제 텍스트. 질문·요청은 받는 사람 member_id 또는 '전원'")
    owner: str | None = Field(None, description="할 일의 담당자 팀원 ID")
    due: date | None = None
    answer_to: str | None = Field(None, description="이 포인트가 답한 질문·요청의 포인트 ID (open_items 중)")
    evidence: list[str]
    verify_score: float | None = None


class StructureResponse(WriteMeta):
    points: list[Point] = []


# ---------- 상황 요약: 현황판 → 2~3문장 ----------
class SummaryRequest(Scope):
    agenda_title: str
    members: list[Member] = Field(default_factory=list, description="현황판의 팀원 ID를 이름으로 보여주는 데 씀")
    board: BoardResponse = Field(description="/board 응답 그대로")
    messages: list[Message] = Field(default_factory=list, description="근거 메시지 (문장별 시각 계산에만 씀)")


class SummarySentence(Evidenced):
    last_at: datetime | None = Field(
        None, description="이 문장 근거(현황판 항목)의 메시지 중 마지막 시각. 그 주제가 마지막으로 나온 때")


class SummaryResponse(WriteMeta):
    sentences: list[SummarySentence] = Field(
        [], description="2~3문장, last_at 순서. evidence는 현황판 항목 ID (화면에는 안 보임)")


# ---------- 결론: [종료] 뒤 결론 초안 ----------
class Decision(BaseModel):
    title: str = Field(description="결정 한 줄 (\"OO으로 결정\")")
    summary: str = Field(description="결정을 설명하는 한 문장")
    evidence: list[str]
    verified: bool | None = None
    verify_score: float | None = None


class Quoted(BaseModel):
    """인용: AI는 메시지 ID만 고르고 원문과 말한 사람은 코드가 메시지에서 복사한다."""

    quote_id: str | None = Field(None, description="인용한 메시지 ID")
    quote: str | None = Field(None, description="그 메시지 원문 그대로")
    speaker: str | None = Field(None, description="그 메시지 보낸 사람 member_id")


class Reason(Quoted):
    text: str = Field(description="이렇게 정한 이유 한 문장")
    tag: str | None = Field(None, description="이유 분류 짧은 말 (일정, 비용 등)")
    evidence: list[str]
    verified: bool | None = None
    verify_score: float | None = None


class OtherOpinion(Quoted):
    title: str = Field(description="결정과 다른 의견 한 줄")
    evidence: list[str]
    verified: bool | None = None
    verify_score: float | None = None


class Phase(BaseModel):
    title: str = Field(description="논의 단계 이름 (문제 정의, 조사 설계 등)")
    start_at: datetime | None = Field(None, description="이 단계 근거 메시지 중 가장 이른 시각 (코드가 계산)")
    evidence: list[str]


NextAgendaTag = Literal["확인 필요", "불일치", "신규"]


class NextAgenda(BaseModel):
    title: str = Field(description="다음 안건 질문 문장 (\"~할까?\")")
    description: str | None = Field(None, description="왜 다음 안건인지 한 문장")
    tag: NextAgendaTag
    evidence: list[str]


class ConclusionDraft(BaseModel):
    decision: Decision | None = Field(None, description="합의가 없으면 null (결론 없음)")
    reasons: list[Reason] = Field([], description="이렇게 정한 이유 1~3개 (결정이 없으면 빈 목록)")
    other_opinions: list[OtherOpinion] = Field([], description="결정과 다른 의견")
    todos: list[TodoItem] = []
    open_issues: list[Evidenced] = Field([], description="정하지 못한 것 (결론 초안 카드의 미결정 줄)")
    phases: list[Phase] = Field([], description="결정 과정. start_at 순서. 투표, 결론 정리 시각은 백엔드가 붙임")
    next_agendas: list[NextAgenda] = Field([], description="다음 안건 추천 최대 3개")
    brief: str | None = Field(None, description="회의록 카드 한 줄 (주요 논의: ... 결정 사항: ...)")


class ConclusionRequest(Scope):
    agenda_title: str
    members: list[Member]
    board: BoardResponse
    evidence_messages: list[Message] = Field(description="현황판 항목의 근거 메시지")
    base_date: date
    existing_todos: list[AssignedTodo] = []
    vote_result: dict[str, int] | None = Field(None, description="마감된 투표의 선택지별 표 수 (투표가 없거나 안 끝났으면 null)")
    previous_draft: ConclusionDraft | None = Field(None, description="수정 요청 때: 직전 결론 초안")
    revision_request: str | None = Field(None, description="수정 요청 때: 사람이 쓴 수정 요청 글")


class ConclusionResponse(WriteMeta):
    draft: ConclusionDraft | None = None
