"""반응 분류 입출력 형식. 필드 이름은 필드 형식 문서(11/30)의 /process-message reaction 행과 같다."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

ReactionKind = Literal["내용 있음", "동의", "반대", "확인", "잡담"]
REPLY_KINDS = ("동의", "반대", "확인")  # 대상 메시지(reply_to)가 있는 반응


class ReactionResult(BaseModel):
    reaction: ReactionKind
    reply_to: Optional[str] = Field(None, description="동의, 반대, 확인의 대상 메시지 ID. 모를 때만 null")
    reply_confidence: Optional[float] = Field(None, description="대상이 맞을 확신 (0~1). 답장 기능이면 1.0")
    status: Literal["ok", "failed"] = Field(
        "ok", description="failed: 분류 실패. reaction은 '내용 있음'으로 두어 구조화가 판단하게 함"
    )
