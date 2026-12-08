"""진행 규칙 입출력 형식.

state 필드(stage, open_vote, participation, last_actions)는 필드 형식 문서(11/30)의 /process-message state와 같다.
LastAction에는 template, item_id를 더 받는다 (같은 멘트를 다시 하지 않으려고. 백엔드는 응답 그대로 저장).
"""
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

Stage = Literal["의견 수집", "정리 중", "교착", "수렴", "결론 준비", "이탈"]  # 합성 대화 기준 v2와 같음 (이탈은 MVP에서 안 씀)
ActionType = Literal["none", "message", "vote_suggest", "nudge"]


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


class FacilitateResult(BaseModel):
    type: ActionType = "none"
    text: Optional[str] = None
    buttons: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list, description="지목한 팀원 member_id")
    template: Optional[str] = Field(None, description="멘트 종류. 백엔드가 last_actions에 저장해서 다시 보냄")
    item_id: Optional[str] = Field(None, description="멘트가 가리킨 현황판 항목 ID")
    stage: Stage = Field("의견 수집", description="이번 메시지 뒤의 단계. 백엔드가 state.stage로 다시 보냄")
