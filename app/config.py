"""환경 변수로 어떤 LLM을 쓸지 정한다.

LLM_PRIMARY=api    : 지금 (자체 모델 학습 전까지 Claude Haiku 5.5로)
LLM_PRIMARY=local  : 자체 모델 (Qwen3-1.7B, llama-server), 실패하면 Claude로 대체
결론은 항상 Claude (자체 모델로 바꾸지 않음).
"""
import os
from dataclasses import dataclass

from app.schemas.common import Source
from dotenv import load_dotenv

load_dotenv()  # 프로젝트 폴더의 .env를 읽음. 이미 set으로 넣은 값이 있으면 그게 우선


@dataclass
class Settings:
    llm_primary: str = os.getenv("LLM_PRIMARY", "api")  # api | local
    llm_fallback: str = os.getenv("LLM_FALLBACK", "api")  # api | none (local일 때 대체)
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    claude_model: str = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
    claude_effort: str = os.getenv("CLAUDE_EFFORT", "medium")  # low/medium 비교 후 medium으로 결정
    local_base_url: str = os.getenv("LOCAL_BASE_URL", "http://localhost:8080/v1")
    local_model: str = os.getenv("LOCAL_MODEL", "qwen3-1.7b-pubble")
    max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "1"))  # 같은 모델로 다시 쓰는 횟수
    verify_timeout: float = float(os.getenv("VERIFY_TIMEOUT", "10"))  # 검증기 시간 초과 (초) → 실패
    verifier: str = os.getenv("VERIFIER", "nli")  # nli | pass (pass: 근거만 있으면 통과)
    verify_model: str = os.getenv("VERIFY_MODEL", "deliciouscat/kf-deberta-base-cross-nli")  # 12/5 세 모델 비교로 고름
    verify_threshold: float = float(os.getenv("VERIFY_THRESHOLD", "0.5"))  # 함의 확률 기준값 (임시. 50개로 조정)
    verify_check_numbers: bool = os.getenv("VERIFY_CHECK_NUMBERS", "1") == "1"  # 근거에 없는 숫자면 실패
    # 구조화 포인트와 결론의 할 일을 검증할 때 근거 앞 메시지를 몇 개 같이 넣을지.
    # "15장 정도요", "넵 할게요"만 근거면 무슨 얘기인지 안 보여서. 시험지 48개로 0, 2, 5개 비교 후 2개로 정함 (2027-01-02)
    verify_context: int = int(os.getenv("VERIFY_CONTEXT", "2"))


def build_clients(s: Settings):
    """(primary, fallback, claude) 클라이언트. fallback은 없을 수 있다. claude는 결론, 반응 분류, 관계 판단에 씀."""
    from app.llm.anthropic_client import AnthropicClient
    from app.llm.openai_compat import OpenAICompatClient

    def claude():
        return AnthropicClient(model=s.claude_model, effort=s.claude_effort, api_key=s.anthropic_api_key)

    def local():
        return OpenAICompatClient(
            model=s.local_model, source=Source.local, base_url=s.local_base_url, disable_thinking=True
        )

    primary = local() if s.llm_primary == "local" else claude()
    fallback = claude() if s.llm_primary == "local" and s.llm_fallback == "api" else None
    return primary, fallback, claude()


@dataclass(frozen=True)
class BoardSettings:
    """현황판 5칸 계산 설정."""

    # 반응의 대상 확신도가 이 값보다 낮으면 인원수에서 제외한다.
    # 임시값이다. 반응 분류 모델 평가 후 조정한다.
    reaction_confidence_min: float = 0.5

    # 익명 의견을 현황판에 넣을지. 가은 안: 넣고 "익명 N"으로 표시한다.
    # False면 익명 포인트와 익명 반응을 계산에서 아예 뺀다.
    count_anonymous: bool = True


board_settings = BoardSettings()


@dataclass(frozen=True)
class FacilitateSettings:
    """진행 규칙 설정. 임시값이다. 가상 대화로 돌려 보며 조정한다 (딥러닝 기능 정리 문서의 진행 규칙 표)."""

    new_idea_wait: int = 10  # 신규 항목 뒤로 메시지 몇 개 동안 반응이 없으면 의견 요청
    option_wait: int = 10  # 메시지 몇 개 동안 새 선택지(제안)가 없으면 투표 제안
    quiet_wait: int = 5  # 전원 참여 후 메시지 몇 개 동안 새 포인트가 없으면 칸별 정리
    repeat_min: int = 2  # 같은 사람이 같은 묶음에 몇 번 말하면 반복(교착)
    cooldown_minutes: int = 5  # 바로 전 멘트에서 이만큼 안 지났으면 말하지 않음
    # 바로 전 멘트 뒤로 메시지가 이만큼 오기 전에는 말하지 않음.
    # 단톡방은 메시지 사이가 몇십 분씩 벌어져서 시간(cooldown_minutes)만으로는 멘트가 연달아 나옴
    action_gap_messages: int = 5
    # 투표 선택지: 같은 대상(target)의 제안끼리만 묶고 최대 이만큼 (12-17: 시험지에서 한 투표에 성격이 다른 안이 최대 17개 섞임)
    vote_max_options: int = 5
    target_similarity: float = 0.4  # 대상 글자 두 개씩 겹치는 비율이 이 이상이면 같은 대상 ("발표 툴" = "발표 자료 툴")


facilitate_settings = FacilitateSettings()
