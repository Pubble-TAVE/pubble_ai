"""관계 판단 입출력 형식. 묶음 형식은 현황판 요청(app/schemas/board.py)의 ClusterIn과 같다."""
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.board import ClusterIn


class RelatePoint(BaseModel):
    """관계 판단에 필요한 포인트 필드만 (구조화 출력 + speaker)."""

    id: str
    text: str
    type: str
    stance: str
    speaker: str


class RelateResult(BaseModel):
    clusters: list[ClusterIn] = Field(default_factory=list, description="바뀐 묶음과 새 묶음만 (바뀐 게 없으면 빈 목록)")
    status: Literal["ok", "failed"] = Field(
        "ok", description="failed: 묶지 못함. 새 포인트는 묶음 없이 남고, 현황판이 혼자인 포인트로 처리"
    )
