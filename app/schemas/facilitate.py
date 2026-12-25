"""진행 규칙 입출력 형식. 멘트는 피그마의 Pubble 카드 모양이다: 제목 + 태그 붙은 줄 + 안내 한 줄 + 버튼.

state 필드(stage, open_vote, participation, last_actions)는 필드 형식 문서(11/30)의 /process-message state와 같다.
LastAction에는 template, item_id를 더 받는다 (같은 멘트를 다시 하지 않으려고. 백엔드는 응답 그대로 저장).
"""
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

Stage = Literal["의견 수집", "정리 중", "교착", "수렴", "결론 준비", "이탈"]  # 합성 대화 기준 v2와 같음 (이탈은 MVP에서 안 씀)
ActionType = Literal["none", "message", "vote_suggest", "nudge"]
CardTag = Literal["일치", "불일치", "신규", "확인 필요", "다음 단계", "요약", "투표"]
ButtonAction = Literal["open_vote", "view_item", "end"]


class CardLine(BaseModel):
    tag: CardTag
    text: str
    item_id: Optional[str] = Field(None, description="이 줄이 가리키는 현황판 항목 ID (없으면 null)")


class Button(BaseModel):
    label: str = Field(description="화면에 보일 글자")
    action: ButtonAction = Field(
        description="백엔드가 분기할 값: open_vote(투표 만들기), view_item(item_id 항목의 원문 보기), end([종료]와 같음)")
    item_id: Optional[str] = Field(None, description="view_item일 때 현황판 항목 ID")


class VoteDraft(BaseModel):
    """투표 등록 화면을 미리 채울 값. 투표는 사람이 만든다."""

    question: str
    options: list[str]


class Card(BaseModel):
    title: Optional[str] = Field(None, description="카드 제목")
    lines: list[CardLine] = Field(default_factory=list, description="태그 붙은 줄 (위에서 아래 순서)")
    note: Optional[str] = Field(None, description="줄 아래 안내 한 줄")
    buttons: list[Button] = Field(default_factory=list)
    vote: Optional[VoteDraft] = Field(None, description="vote_suggest일 때만: 투표 질문과 선택지")

    def as_text(self) -> Optional[str]:
        """카드를 못 그리는 곳에서 쓸 글."""
        if not self.title:
            return None
        return "\n".join([self.title, *(f"{x.tag}: {x.text}" for x in self.lines), *([self.note] if self.note else [])])


class Participation(BaseModel):
    member_id: str
    message_count: int = 0
    last_spoke_at: Optional[datetime] = None


class LastAction(BaseModel):
    type: ActionType
    at: datetime
    targets: list[str] = Field(default_factory=list)
    template: Optional[str] = Field(None, description="어떤 멘트였는지 (FacilitateResult.template 그대로)")
    item_id: Optional[str] = Field(None, description="멘트가 가리킨 현황판 항목 (FacilitateResult.item_id 그대로)")
    message_id: Optional[str] = Field(None, description="멘트를 한 메시지 ID (메시지 수 간격 계산용. 없으면 시간만 봄)")


class FacilitateResult(Card):
    type: ActionType = "none"
    targets: list[str] = Field(default_factory=list, description="지목한 팀원 member_id")
    template: Optional[str] = Field(None, description="멘트 종류. 백엔드가 last_actions에 저장해서 다시 보냄")
    item_id: Optional[str] = Field(None, description="멘트가 가리킨 현황판 항목 ID")
    stage: Stage = Field("의견 수집", description="이번 메시지 뒤의 단계. 백엔드가 state.stage로 다시 보냄")
