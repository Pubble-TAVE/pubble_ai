"""Pubble AI 서버.

AI 서버는 아무것도 저장하지 않는다. 백엔드가 필요한 데이터를 담아 부르면 결과만 돌려준다.
백엔드가 부르는 주소 (안건 state를 받고, /process-message는 새 state를 돌려줌):
- /process-message : 메시지마다. 반응 분류 → 구조화 → 관계 판단 → 현황판 → 진행 (가은)
  반응 분류, 관계 판단, 진행(연)은 엔드포인트 없이 이 안에서 부름. 반응 분류와 관계 판단은 Claude
- /write/summary, /write/conclusion : 요약 버튼, [종료] (가은)
개발·확인용: /write/structure, /board (연, 현황판 규칙 계산)
- 검증은 /write/* 안에서 내부 호출 (엔드포인트 없음)
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import Settings, build_clients
from app.routers import board, process, write
from app.services.facilitate import Facilitator
from app.services.process import Processor
from app.services.reaction import ReactionClassifier
from app.services.relate import Relater
from app.services.verifier import build_verifier
from app.services.writer import Writer


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "writer"):  # 테스트에서는 가짜 LLM을 미리 넣어둠
        s = Settings()
        primary, fallback, claude = build_clients(s)
        app.state.writer = Writer(
            primary, fallback, max_retries=s.max_retries, verify_timeout=s.verify_timeout,
            conclusion_client=claude, todo_context=s.verify_todo_context,
            verifier=build_verifier(s.verifier, s.verify_model, s.verify_threshold, s.verify_check_numbers),
        )
        app.state.processor = Processor(
            app.state.writer,
            classifier=ReactionClassifier(claude, max_retries=s.max_retries),
            relater=Relater(claude, max_retries=s.max_retries),
            facilitator=Facilitator(),
        )
    yield


app = FastAPI(title="Pubble AI Server", version="0.2.0", lifespan=lifespan)
app.include_router(write.router)
app.include_router(board.router)
app.include_router(process.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
