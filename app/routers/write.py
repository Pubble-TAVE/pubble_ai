"""글 쓰기 엔드포인트 (가은 담당): 상황 요약, 결론. 백엔드는 저장해둔 안건 state를 그대로 보낸다.

/write/structure는 개발·확인용 (백엔드는 /process-message만 부름).
"""
from fastapi import APIRouter, Request

from app.schemas.process import ConclusionIn, SummaryIn
from app.schemas.write import ConclusionResponse, StructureRequest, StructureResponse, SummaryResponse
from app.services.process import Processor

router = APIRouter(prefix="/write", tags=["글 쓰기"])


def _processor(request: Request) -> Processor:
    return getattr(request.app.state, "processor", None) or Processor(request.app.state.writer)


@router.post("/structure", response_model=StructureResponse, summary="(개발용) 구조화: 메시지 → 포인트")
async def structure(body: StructureRequest, request: Request):
    return await request.app.state.writer.structure(body)


@router.post("/summary", response_model=SummaryResponse, summary="상황 요약 (요약 버튼): 안건 state → 2~3문장")
async def summary(body: SummaryIn, request: Request):
    return await _processor(request).summary(body)


@router.post("/conclusion", response_model=ConclusionResponse, summary="결론 초안 ([종료]): 안건 state → 결론, 할 일, 미결, 흐름")
async def conclusion(body: ConclusionIn, request: Request):
    return await _processor(request).conclusion(body)
