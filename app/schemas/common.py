"""여러 task가 같이 쓰는 형식.

필드 이름은 백엔드와 맞추면 여기만 바꾸면 된다 (키 이름은 snake_case).
"""
from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, Field, model_validator


class Member(BaseModel):
    id: str
    name: str


class Message(BaseModel):
    id: str  # msg_N
    member_id: str
    sent_at: datetime
    text: str
    user_reply_to: str | None = Field(None, description="답장 기능으로 지정한 대상 메시지 ID (답장이 아니면 null)")


class Scope(BaseModel):
    project_id: str
    chat_room_id: str
    agenda_id: str | None = Field(None, description="진행 중인 안건이 없으면 비움")


class Evidenced(BaseModel):
    """화면에 보일 문장 하나 + 근거 ID."""

    text: str
    evidence: list[str]
    verified: bool | None = Field(None, description="검증 결과. 응답에는 통과한 문장만 담김")
    verify_score: float | None = Field(None, description="검증 점수 (0~1). 통과 기준 조정용")


class TodoItem(BaseModel):
    task: str
    owner_ids: list[str] = Field(description="담당자 팀원 ID (여러 명 가능)")
    due: date | None = None
    evidence: list[str]
    existing_todo_id: str | None = Field(
        None, description="이미 할당된 할 일이면 그 ID (결론에 보이기만 하고 새로 등록하지 않음)"
    )
    verified: bool | None = None
    verify_score: float | None = None


class AssignedTodo(BaseModel):
    """이미 할당된 할 일 (진행 중, 완료). 옛 형식 owner_id(한 명)도 받는다."""

    id: str
    task: str
    owner_ids: list[str]
    due: date | None = None

    @model_validator(mode="before")
    @classmethod
    def _one_owner(cls, v):
        if isinstance(v, dict) and "owner_ids" not in v and v.get("owner_id"):
            v = {**v, "owner_ids": [v["owner_id"]]}
        return v


class WriteStatus(str, Enum):
    ok = "ok"  # 결론은 합의가 없으면 ok + decision null
    template = "template"  # 상황 요약, 결론: 재시도 후에도 못 만들거나 전부 걸러져서 현황판으로 템플릿 대체
    skipped = "skipped"  # 구조화: 전부 걸러짐 / 상황 요약, 결론: 입력(현황판)이 비어서 만들 게 없음
    failed = "failed"  # 구조화: 재시도, 대체까지 실패


class Source(str, Enum):
    local = "local"  # 자체 모델 (Qwen3-1.7B)
    api = "api"  # Claude Haiku 5.5
    none = "none"


class WriteMeta(BaseModel):
    status: WriteStatus
    source: Source = Source.none
    attempts: int = 0
