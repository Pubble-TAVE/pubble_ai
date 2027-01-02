"""관계 판단 (연 담당): 새 포인트를 기존 묶음에 넣거나 새 묶음을 만든다.

/process-message 안에서 부른다 (엔드포인트 없음).
지금은 LLM(Claude) 프롬프트로 판단한다. 데이터가 나오면 임베딩(후보 묶음 찾기) + NLI(같음, 반대 판정)로
바꾸고 점수를 비교한다. 입출력은 그대로 둔다.

규칙 (합성 대화 데이터 생성 기준 v2의 묶음 기준과 같음)
- 제안, 의견, 정보만 묶는다. 질문, 요청, 할 일은 묶지 않는다.
- relation은 묶음의 기준 안(같음 포인트들)과 같은 편이면 같음, 같은 안에 반대 입장이면 반대. 조건부는 같음.
- 같은 사람이 같은 말을 다시 하면 같은 묶음 (반복 횟수는 진행 규칙의 교착 판단에 씀).
- 다른 안을 내면 반대가 아니라 새 묶음 ("2시"에 "3시는 어때?"). 반대는 그 안 자체를 안 된다고 할 때만 (12-17, 가은 묶음 기준과 같음).
  반대로 묶으면 선택지가 하나로 줄어 투표 제안이 안 뜬다.
- 한 묶음에는 같은 안 하나에 대한 말만 넣는다. 주제가 같아도 안이 다르면 다른 묶음 (주제는 target으로 따로 있음).
- 어느 묶음과도 다른 안이면 새 묶음. 새 묶음 ID는 이 함수가 만든다 (기존 c번호 다음).
- 현황판은 relation으로 편을 나누므로, 새 묶음에는 같음 포인트가 하나는 있어야 한다.
- 끝까지 판단하지 못하면 status failed, 바뀐 묶음 없음. 새 포인트는 현황판에서 혼자인 포인트로 처리된다.
"""
import json
import logging
import re

from pydantic import ValidationError

from app.llm.base import LLMClient
from app.schemas.board import ClusterIn, ClusterPointIn
from app.schemas.relate import RelatePoint, RelateResult
from app.services import prompts

log = logging.getLogger(__name__)

CLAIM_TYPES = {"제안", "의견", "정보"}  # 묶는 유형 (현황판의 주장 포인트와 같음)
RELATIONS = {"같음", "반대"}
_NEW = re.compile(r"^new\d+$")

GUIDE = """[relate 판단 기준]
새 포인트마다 들어갈 묶음과 관계를 정한다.
- 같은 안(다른 표현 포함)에 대한 말이면 그 묶음. 예: "부산 가기" / "부산으로 떠나자"
- relation: 묶음의 기준 안(같음 포인트들)과 같은 편이면 같음, 같은 안에 반대 입장이면 반대
  예: 묶음에 "놓친 내용 요약 빼기"(찬성)가 같음으로 있을 때 "놓친 내용 요약 빼기"(반대)는 반대
- 조건부는 같음 (반대가 아님)
- 다른 안을 내면 반대가 아니라 새 묶음. 반대는 그 안 자체를 안 된다고 할 때만
  예: 묶음에 "수요일 2시"가 있을 때 "3시는 어때요?"는 새 묶음, "2시는 안 돼요"는 그 묶음에 반대
- 같은 사람이 같은 말을 다시 하면 새 묶음이 아니라 같은 묶음
- 주제가 같아도 고르는 안이 다르면 다른 묶음. 한 묶음에는 똑같은 안 하나에 대한 말만 넣는다
  예: 여행지 얘기라도 "부산 가기"와 "제주 가기"는 묶음 두 개
- 주제만 꺼낸 말, 정하는 방법이나 시기에 대한 말은 구체적인 안과 다른 묶음
  예: "여행지 정하기", "여행지 내일 다시 논의", "부산 가기"는 묶음 세 개
- 정보는 같은 사실을 말할 때만 같은 묶음. 비슷한 단어가 있거나 같은 일의 진행 상황이 바뀐 것이면 새 묶음
- 같은 안에 대한 말은 이유나 표현이 달라도 나누지 않는다
  예: "부산 가기", "부산이 교통이 편함"은 한 묶음
- 어느 묶음과도 다른 안이면 새 묶음: cluster에 new1, new2처럼 쓴다. 새 포인트끼리 같은 안이면 같은 new 이름

출력: {"assignments": [{"point_id": "...", "cluster": "c1 또는 new1", "relation": "같음 또는 반대"}]}
새 포인트마다 하나씩."""


class Unusable(ValueError):
    """형식은 맞지만 쓸 수 없는 결과 (다시 요청)."""


def _fmt(p: RelatePoint) -> str:
    return f"{p.id}: {p.text} [{p.stance}, {p.speaker}]"


def build_prompt(claims: list[RelatePoint], clusters: list[ClusterIn], points: list[RelatePoint]) -> str:
    by_id = {p.id: p for p in points}
    lines = []
    for c in clusters:
        lines.append(f"- {c.id}")
        for cp in c.points:
            p = by_id.get(cp.id)
            if p is not None:
                lines.append(f"  - ({cp.relation}) {_fmt(p)}")
    existing = "\n".join(lines) if lines else "(없음)"
    new = "\n".join(f"- {_fmt(p)}" for p in claims)
    return f"[task] relate\n기존 묶음:\n{existing}\n\n새 포인트:\n{new}"


def _next_ids(existing: list[str]):
    """기존 c번호 다음부터 새 묶음 ID를 낸다 (겹치지 않게)."""
    used = set(existing)
    n = max([int(i[1:]) for i in existing if re.fullmatch(r"c\d+", i)] or [0])
    while True:
        n += 1
        if f"c{n}" not in used:
            used.add(f"c{n}")
            yield f"c{n}"


def parse(raw: str, claims: list[RelatePoint], clusters: list[ClusterIn]) -> list[ClusterIn]:
    """LLM 답 → 바뀐 묶음 목록. 쓸 수 없으면 예외."""
    d = json.loads(raw)
    items = d.get("assignments") if isinstance(d, dict) else None
    if not isinstance(items, list):
        raise Unusable("assignments가 목록이 아님")

    claim_ids = [p.id for p in claims]
    existing = {c.id: c for c in clusters}
    chosen: dict[str, tuple[str, str]] = {}
    for a in items:
        if not isinstance(a, dict) or a.get("point_id") not in claim_ids:
            continue  # 새 포인트가 아닌 ID는 무시
        pid, cid, rel = a["point_id"], a.get("cluster"), a.get("relation")
        if pid in chosen:
            raise Unusable(f"포인트 중복 {pid}")
        if cid not in existing and not (isinstance(cid, str) and _NEW.match(cid)):
            raise Unusable(f"없는 묶음 {cid}")
        if rel not in RELATIONS:
            raise Unusable(f"relation 값 {rel}")
        chosen[pid] = (cid, rel)

    new_id = _next_ids(list(existing))
    named: dict[str, str] = {}  # new1 → c5
    out: dict[str, list[ClusterPointIn]] = {}
    for pid in claim_ids:
        if pid in chosen:
            cid, rel = chosen[pid]
        else:  # 답에 빠진 포인트는 혼자 새 묶음
            cid, rel = f"_solo_{pid}", "같음"
        if cid not in existing:
            if cid not in named:
                named[cid] = next(new_id)
            cid = named[cid]
        if cid not in out:
            out[cid] = list(existing[cid].points) if cid in existing else []
        out[cid].append(ClusterPointIn(id=pid, relation=rel))

    result = []
    for cid, pts in out.items():
        if cid not in existing and all(p.relation == "반대" for p in pts):
            # 새 묶음에 기준(같음)이 없으면 편을 뒤집는다. 서로의 관계(같은 편, 반대편)는 그대로
            pts = [ClusterPointIn(id=p.id, relation="같음") for p in pts]
        result.append(ClusterIn(id=cid, points=pts))
    return result


class Relater:
    """client는 Claude."""

    def __init__(self, client: LLMClient, max_retries: int = 1):
        self.client = client
        self.max_retries = max_retries

    async def relate(
        self, new_points: list[RelatePoint], clusters: list[ClusterIn], points: list[RelatePoint]
    ) -> RelateResult:
        """new_points: 이번 메시지에서 나온 포인트, clusters: 지금까지의 묶음, points: 지금까지의 포인트."""
        claims = [p for p in new_points if p.type in CLAIM_TYPES]
        if not claims:
            return RelateResult()  # 묶을 게 없음 (LLM 안 부름)
        prompt = build_prompt(claims, clusters, points)
        system = f"{prompts.SYSTEM}\n\n{GUIDE}"
        for attempt in range(1, self.max_retries + 2):
            try:
                raw = await self.client.complete(system, prompt)
                return RelateResult(clusters=parse(raw, claims, clusters))
            except (json.JSONDecodeError, ValidationError, Unusable) as e:
                log.warning("관계 판단 결과를 쓸 수 없음 (%d번째): %s", attempt, e)
            except Exception as e:  # 네트워크, 타임아웃 등
                log.warning("관계 판단 LLM 호출 실패 (%d번째): %s", attempt, e)
        return RelateResult(status="failed")
