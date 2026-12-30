"""반응 분류 (연 담당): 메시지 하나 → 내용 있음 / 동의 / 반대 / 확인 / 잡담 + 반응 대상.

/process-message 안에서 부른다 (엔드포인트 없음).
지금은 LLM(Claude) 프롬프트로 분류한다. 학습한 분류 모델이 생기면 classify() 안의 LLM 호출만 바꾼다.
입출력은 그대로 둔다.

규칙 (합성 대화 데이터 생성 기준 v2와 같음)
- 답장 기능을 쓴 메시지(user_reply_to)가 동의, 반대, 확인이면 그 메시지가 대상, 확신 1.0.
  라벨 자체(동의인지 반대인지)는 답장 여부와 상관없이 내용으로 판단한다.
- 대상은 최근 메시지 안에서만 고른다. 어느 메시지인지 모를 때만 null.
- 내용 있음, 잡담은 대상이 없다.
- 끝까지 분류하지 못하면 status failed, reaction은 '내용 있음'으로 넘긴다.
  구조화가 포인트가 없다고 판단하면 아무것도 생기지 않으므로, 잡담으로 버리는 것보다 안전하다.
"""
import json
import logging

from pydantic import ValidationError

from app.llm.base import LLMClient
from app.schemas.common import Member, Message
from app.schemas.reaction import REPLY_KINDS, ReactionResult
from app.services import prompts

log = logging.getLogger(__name__)

GUIDE = """[reaction 분류 기준]
reaction은 아래 다섯 중 하나.
- 내용 있음: 안건에 대한 의견, 제안, 질문, 요청, 정보, 할 일이 들어 있음. 짧아도 입장이 있으면 내용 있음
  예: "ㅋㅋ 또 기능 추가요?" (기능 추가에 반대하는 입장), "누가 자료 좀 찾아봐 주세요" (실제로 일을 시킴),
      "Qwen 4B는 어때요?" (새 안), "넵 제가 할게요" (할 일을 맡음)
- 동의: 앞 메시지에 찬성만 함. 예: "저도요", "ㅇㅋ", "좋아요", "+1"
- 반대: 앞 메시지에 반대만 함. 예: "ㄴㄴ", "그건 좀.."
  "무리예요", "빡세요", "별로예요"처럼 판정만 하는 말도 반대
  제안이나 부탁을 거절하기만 하는 말도 반대. 예: "그거 귀찮은데..", "전 패스요"
- 동의나 반대에 말이 덧붙으면: 앞 말을 되풀이하거나 감탄만 하면 동의/반대, 새 이유나 새 안이 있으면 내용 있음
  예: "그러게요 양이 많네요" (되풀이 → 동의), "맞아요 조절이 필요해 보여요" (새 안 → 내용 있음),
      "ㄴㄴ 준비 기간이 너무 짧아요" (새 이유 → 내용 있음),
      "너무 길어요", "좀 이르지 않나요?" (짧아도 왜 안 되는지가 있음 → 내용 있음)
- 남의 반대에 맞장구치는 말("저도 반대요", "저도요"): 그 반대에 왜 안 되는지가 있으면 그 메시지에 동의,
  "ㄴㄴ", "그건 좀.."처럼 거절만 한 말이면 원래 제안에 반대 (reply_to도 원래 제안)
  예: "저는 반대요. 다시 빌드해야 하잖아요" → "저도 반대요" (그 메시지에 동의), "그건 좀.." → "저도요" (원래 제안에 반대)
- 여러 안 중 어느 안인지 이름을 말하면 짧아도 내용 있음 (어느 안에 대한 입장인지 있음)
  예: "1번이 좋네요", "B안 한 표" (앞 메시지에 안이 여러 개). 앞 메시지에 안이 하나뿐이면 이름을 말해도 동의/반대
- 확인: 앞 메시지가 할 일, 일정이나 공지, 결정을 알리는 정리글일 때 받았다는 표시. 예: "넵", "알겠습니다"
  예: "정리하면 A안으로 갑니다" → "넵" (결정을 알리는 정리글 → 확인)
  ("넵", "알겠습니다"도 앞 메시지가 제안이나 의견이면 동의)
  (정리글이 "이걸로 할까요?"처럼 결정을 물으며 끝나면 동의)
  요청이나 질문을 받은 사람의 수락("넵", "네", "ㅇㅋ")은 동의 (확인 아님). 수락에 내용이 있으면 내용 있음 ("넵 제가 볼게요")
- 잡담: 현황판에 올릴 안건 내용이 없음. 농담, 웃음, 밥 얘기, 진행 발언("자유롭게 의견 주세요",
  "다른 분들도 의견 주세요", 사람을 지목해도 의견만 구하면 잡담), 여러 줄로 나눠 보낸 말의 내용 없는 꼬리 줄("하고요", "해서"),
  인사만 한 말("안녕하세요", "수고하셨습니다"), 거절 없이 투덜대기만 하는 말("제 주말은요ㅠㅠ"),
  아직 입장을 못 정했다는 말("잘 모르겠어요")

reply_to (동의, 반대, 확인일 때만)
- 가리키는 메시지 ID. 최근 메시지에 있는 ID만 쓴다.
- 대상 메시지에 포인트가 여러 개여도 그 메시지 ID를 쓴다.
- 앞 메시지 여러 개 중 어디에 대한 건지 모를 때만 null.
- 답장 표시(↩)가 있으면 그 메시지가 대상이다. 그래도 동의인지 반대인지 확인인지는 내용으로 판단한다.
- 내용 있음, 잡담이면 null.

reply_confidence: reply_to가 맞을 확신 0~1 (null이면 0).

출력: {"reaction": "...", "reply_to": "msg_N" 또는 null, "reply_confidence": 0.0~1.0}"""


class Unusable(ValueError):
    """형식은 맞지만 쓸 수 없는 결과 (다시 요청)."""


def build_prompt(message: Message, recent: list[Message], members: list[Member]) -> str:
    """task 이름을 첫 줄에 둔다 (다른 task와 같은 형식)."""
    return (
        "[task] reaction\n"
        f"최근 메시지 (오래된 것부터):\n{prompts.fmt_messages(recent, members)}\n\n"
        f"분류할 메시지:\n{prompts.fmt_messages([message], members)}"
    )


def parse(raw: str, message: Message, recent: list[Message]) -> ReactionResult:
    """LLM 답을 규칙에 맞게 정리한다. 쓸 수 없으면 예외."""
    d = json.loads(raw)
    if not isinstance(d, dict):
        raise Unusable("JSON 객체가 아님")
    reaction = d.get("reaction")
    if reaction not in ("내용 있음", "잡담", *REPLY_KINDS):
        raise Unusable(f"reaction 값 {reaction}")
    if reaction not in REPLY_KINDS:
        return ReactionResult(reaction=reaction)

    if message.user_reply_to:  # 답장 기능: 사용자가 대상을 직접 지정
        return ReactionResult(reaction=reaction, reply_to=message.user_reply_to, reply_confidence=1.0)

    reply_to = d.get("reply_to")
    if reply_to not in {m.id for m in recent}:  # 없는 ID, 뒤 메시지, null
        return ReactionResult(reaction=reaction, reply_to=None, reply_confidence=0.0)
    try:
        conf = float(d.get("reply_confidence"))
    except (TypeError, ValueError):
        raise Unusable(f"reply_confidence 값 {d.get('reply_confidence')}")
    return ReactionResult(reaction=reaction, reply_to=reply_to, reply_confidence=min(max(conf, 0.0), 1.0))


class ReactionClassifier:
    """client는 Claude (자체 모델 Qwen은 반응 분류를 학습하지 않음)."""

    def __init__(self, client: LLMClient, max_retries: int = 1):
        self.client = client
        self.max_retries = max_retries

    async def classify(self, message: Message, recent: list[Message], members: list[Member]) -> ReactionResult:
        prompt = build_prompt(message, recent, members)
        system = f"{prompts.SYSTEM}\n\n{GUIDE}"
        for attempt in range(1, self.max_retries + 2):
            try:
                raw = await self.client.complete(system, prompt)
                return parse(raw, message, recent)
            except (json.JSONDecodeError, ValidationError, Unusable) as e:
                log.warning("반응 분류 결과를 쓸 수 없음 (%d번째): %s", attempt, e)
            except Exception as e:  # 네트워크, 타임아웃 등
                log.warning("반응 분류 LLM 호출 실패 (%d번째): %s", attempt, e)
        return ReactionResult(reaction="내용 있음", status="failed")
