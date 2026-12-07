"""NLI 검증기를 진짜 모델로 한 번 돌려 보기 (연).

실행: python -m scripts.try_verifier
할 일 문장("○○ 담당: …")처럼 글쓰기가 실제로 넘기는 형식이 잘 판정되는지 본다.
"""
import asyncio

from app.config import Settings
from app.services.verifier import Evidence, NLIVerifier, build_verifier

EV = [Evidence(message_id="msg_37", speaker="현우", text="연사 리스트는 오늘 밤까지 제가 뽑아볼게요.")]
CASES = [
    ("현우 담당: 연사 리스트 뽑기 (마감: 오늘 밤까지)", True),
    ("현우 담당: 연사 리스트 뽑기 (마감: 내일 아침까지)", False),
    ("현우가 연사 비용으로 50만 원을 쓰기로 함", False),
]


async def main():
    s = Settings()
    v = build_verifier("nli", s.verify_model, s.verify_threshold, s.verify_check_numbers)
    if not isinstance(v, NLIVerifier):
        print("모델을 불러오지 못해 PassThrough로 대신함 (위 경고 확인)")
        return
    for sentence, expected in CASES:
        r = await v.verify("conclusion", sentence, EV)
        mark = "맞음" if r.passed == expected else "틀림"
        print(f"[{mark}] 통과={r.passed} 점수={r.score:.2f} 이유={r.reason} | {sentence}")


if __name__ == "__main__":
    asyncio.run(main())
