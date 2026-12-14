"""근거 검증기 연결 지점 (검증기 모델은 연 담당).

AI 서버 안에서 글 쓰기 결과의 문장마다 (task, 문장, 근거 메시지)를 넘겨
근거가 맞는지 확인한다. 연의 NLIVerifier가 기본 (아래), PassThroughVerifier는 근거가 있으면 통과시키는 대체용.

- task: structure / summary / conclusion. 글마다 추가로 확인할 규칙이 달라서 받음 (예: 할 일은 담당자와 마감 확인)
- summary의 근거는 메시지가 아니라 현황판 항목 (message_id에 항목 ID, text에 항목 내용)
- evidence: 메시지 ID, 보낸 사람 이름, 내용 (문장에 이름이 자주 나와서 말한 사람이 필요)
- 결과: passed, score(0~1), reason (통과 기준 조정과 막힌 이유 확인용)
- 근거가 비었거나 검증기 오류(예외, 시간 초과)는 writer.py에서 실패로 처리
"""
import asyncio
import logging
import re
from typing import Callable, Protocol

from pydantic import BaseModel

log = logging.getLogger(__name__)


class Evidence(BaseModel):
    message_id: str
    speaker: str  # 익명 메시지는 "익명"
    text: str


class VerifyResult(BaseModel):
    passed: bool
    score: float
    reason: str | None = None


class Verifier(Protocol):
    async def verify(self, task: str, sentence: str, evidence: list[Evidence]) -> VerifyResult: ...


class PassThroughVerifier:
    async def verify(self, task: str, sentence: str, evidence: list[Evidence]) -> VerifyResult:
        if not evidence:
            return VerifyResult(passed=False, score=0.0, reason="근거 없음")
        return VerifyResult(passed=True, score=1.0)


# ---------- NLI 검증기 (연) ----------
# 근거 메시지를 전제, 문장을 가설로 넣고 함의(근거 있음) 확률이 기준값 이상이면 통과.
# 떨어지면 reason에 모순(근거와 반대) / 근거 없음(근거에 없는 내용)을 남긴다.
# 숫자(마감, 시간, 금액, 표 수)는 모델 대신 코드가 비교: 근거에 없는 숫자가 있으면 실패.
# 상황 요약은 문장에 개수("의견 3개")가 들어갈 수 있어서 숫자 비교를 하지 않는다.
# 모델 고른 기록: 실험 기록 (12/5, kf-deberta / klue-roberta / mDeBERTa 비교, scripts/compare_nli.py)

Scores = dict[str, float]  # {"entailment": .., "neutral": .., "contradiction": ..}
_NUM = re.compile(r"\d+")
NO_NUMBER_CHECK = {"summary"}


def owner_in_evidence(owner_name: str, evidence: list[Evidence]) -> bool:
    """할 일 담당자 규칙 (코드): 근거 중 담당자가 보낸 메시지가 있거나, 근거 안에 담당자 이름이 나오면 통과.

    NLI 모델은 담당자만 바꾼 문장을 가끔 통과시켜서 코드로 한 번 더 본다
    (12/8 비교: 담당자 바꾼 할 일 6개 중 1개를 모델이 0.64로 통과, 이 규칙은 6개 모두 거름).
    익명 메시지는 보낸 사람이 "익명"이라 이름이 직접 나와야 통과.

    주의: 이름이 글에 들어 있는지를 부분 문자열로 본다. 이름이 한 글자면(예: "현") "현재", "현황판"처럼
    다른 단어에 들어 있어도 통과할 수 있다. 지금 팀원 이름은 두 글자 이상이라 그대로 둔다.
    걸러지지 않는 쪽(통과)으로만 틀려서, 틀려도 NLI 검증은 그대로 받는다.
    """
    return any(e.speaker == owner_name or owner_name in e.text for e in evidence)


def premise_of(evidence: list[Evidence]) -> str:
    """근거를 한 줄씩 '말한 사람: 내용'으로 잇는다 (문장에 이름이 자주 나와서)."""
    return "\n".join(f"{e.speaker}: {e.text}" for e in evidence)


def missing_numbers(sentence: str, evidence: list[Evidence]) -> list[str]:
    """문장에 있는데 근거에 없는 숫자."""
    have = set(_NUM.findall(" ".join(e.text for e in evidence)))
    return [n for n in dict.fromkeys(_NUM.findall(sentence)) if n not in have]


class NLIVerifier:
    """scorer는 (전제, 가설) → 라벨별 확률. 테스트에서는 가짜 scorer를 넣는다."""

    def __init__(self, scorer: Callable[[str, str], Scores], threshold: float = 0.5, check_numbers: bool = True):
        self.scorer = scorer
        self.threshold = threshold
        self.check_numbers = check_numbers

    async def verify(self, task: str, sentence: str, evidence: list[Evidence]) -> VerifyResult:
        if not evidence:
            return VerifyResult(passed=False, score=0.0, reason="근거 없음")
        if self.check_numbers and task not in NO_NUMBER_CHECK:
            missing = missing_numbers(sentence, evidence)
            if missing:
                return VerifyResult(passed=False, score=0.0, reason=f"근거에 없는 숫자: {', '.join(missing)}")
        # 모델 계산은 CPU를 오래 써서 스레드로 (writer의 시간 초과가 동작하게)
        p = await asyncio.to_thread(self.scorer, premise_of(evidence), sentence)
        score = p.get("entailment", 0.0)
        if score >= self.threshold:
            return VerifyResult(passed=True, score=score)
        reason = "모순" if p.get("contradiction", 0.0) > p.get("neutral", 0.0) else "근거 없음"
        return VerifyResult(passed=False, score=score, reason=reason)


def load_scorer(model_name: str, max_length: int = 512) -> Callable[[str, str], Scores]:
    """허깅페이스 NLI 모델을 불러와 scorer를 만든다. torch, transformers가 필요하다."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    names = {int(i): str(n).lower() for i, n in model.config.id2label.items()}
    # 라벨 이름이 LABEL_0처럼 없으면 KLUE-NLI, KorNLI 순서 (함의, 중립, 모순)
    index = {
        "entailment": next((i for i, n in names.items() if "entail" in n), 0),
        "neutral": next((i for i, n in names.items() if "neutral" in n), 1),
        "contradiction": next((i for i, n in names.items() if "contra" in n), 2),
    }
    drop_type_ids = getattr(model.config, "type_vocab_size", 2) == 1  # RoBERTa는 문장 구분 번호를 안 씀

    def score(premise: str, hypothesis: str) -> Scores:
        enc = tok(premise, hypothesis, return_tensors="pt", truncation="only_first", max_length=max_length)
        if drop_type_ids:
            enc.pop("token_type_ids", None)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits[0], dim=-1)
        return {k: float(probs[i]) for k, i in index.items()}

    return score


def build_verifier(kind: str, model_name: str, threshold: float, check_numbers: bool = True) -> Verifier:
    """kind=nli면 NLI 검증기. 모델을 못 불러오면 PassThrough로 대신한다
    (검증기가 없다고 요약, 결론이 통째로 비면 안 되므로). 서버 시작할 때 한 번 부른다."""
    if kind != "nli":
        return PassThroughVerifier()
    try:
        return NLIVerifier(load_scorer(model_name), threshold=threshold, check_numbers=check_numbers)
    except Exception as e:  # 패키지 없음, 다운로드 실패 등
        log.warning("NLI 검증기를 불러오지 못해 PassThrough로 대신함 (%s): %s", model_name, e)
        return PassThroughVerifier()
