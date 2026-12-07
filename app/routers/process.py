"""메시지 처리 엔드포인트: 백엔드는 메시지마다 이것 하나만 부른다."""
from fastapi import APIRouter, Request

from app.schemas.process import ProcessRequest, ProcessResponse
from app.services.process import Processor

router = APIRouter(tags=["메시지 처리"])


def _processor(request: Request) -> Processor:
    # main.py가 연 담당 단계까지 끼운 Processor를 둔다. 테스트처럼 없으면 구조화 + 현황판만
    return getattr(request.app.state, "processor", None) or Processor(request.app.state.writer)


@router.post("/process-message", response_model=ProcessResponse,
             summary="메시지 하나 처리: 반응 분류 → 구조화 → 관계 판단 → 현황판 → 진행")
async def process_message(body: ProcessRequest, request: Request):
    return await _processor(request).process(body)
