"""글 쓰기 3개 task 실행: 구조화, 상황 요약, 결론.

공통 흐름:
  프롬프트 → LLM → JSON 읽기 → 형식 확인 (입력에 없는 ID는 버림) → 검증(내부 호출) → 결과
  쓸 수 없는 결과면 같은 모델로 한 번 더 → 그래도 안 되면 대체 모델(Claude) → 그래도 안 되면 failed
  구조화: 쓴 결과가 검증에서 전부 걸러지면 skipped, 끝까지 못 쓰면 failed
  상황 요약, 결론: 현황판이 비면 skipped (LLM 안 부름), 못 쓰거나 전부 걸러지면 현황판으로 템플릿 대체(template)
"""
import asyncio
import json
import logging
from datetime import date, datetime
from typing import Awaitable, Callable

from pydantic import ValidationError

from app.llm.base import LLMClient
from app.schemas.board import BoardResponse
from app.schemas.common import Evidenced, Member, Message, Source, TodoItem, WriteStatus
from app.schemas.write import (
    ConclusionDraft,
    ConclusionRequest,
    ConclusionResponse,
    Decision,
    NextAgenda,
    OtherOpinion,
    Phase,
    Point,
    Reason,
    StructureRequest,
    StructureResponse,
    SummaryRequest,
    SummaryResponse,
    SummarySentence,
)
from app.services import prompts
from app.services.dates import resolve_due
from app.services.teacher_guides import teacher_system
from app.services.verifier import Evidence, PassThroughVerifier, Verifier, VerifyResult, owner_in_evidence

log = logging.getLogger("pubble.writer")

_TYPES = {"제안", "의견", "질문", "요청", "정보", "할 일"}
_STANCES = {"찬성", "반대", "조건부", "없음"}


class Unusable(Exception):
    """LLM 결과를 쓸 수 없음 → 다시 쓰기."""


def _evidence_map(messages: list[Message], members: list[Member]) -> dict[str, Evidence]:
    """메시지 ID → 근거 (ID, 보낸 사람 이름, 내용)."""
    names = {m.id: m.name for m in members}
    return {
        m.id: Evidence(message_id=m.id, speaker=names.get(m.member_id, "알 수 없음"), text=m.text)
        for m in messages
    }


def _board_evidence(board: BoardResponse) -> dict[str, Evidence]:
    """현황판 항목 ID → 근거 (상황 요약 검증용). 내용은 항목 문장 + 사람 + 이유."""
    out: dict[str, Evidence] = {}
    for key in ("common", "split", "new", "need_check", "todos"):
        for i in getattr(board, key):
            people = ", ".join(p.name for p in i.people)
            parts = [i.text, f"({people})"]
            if i.opponents:
                parts.append(f"반대: {', '.join(p.name for p in i.opponents)}")
            if i.owner:
                parts.append(f"담당 {i.owner}" + (f", 마감 {i.due}" if i.due else ""))
            out[i.id] = Evidence(message_id=i.id, speaker=people or "알 수 없음", text=" ".join(parts))
    return out


def _context_ids(evidence_ids: list[str], order: list[str], n: int) -> list[str]:
    """검증에 같이 넣을 앞 메시지: 근거 중 가장 앞선 메시지 바로 앞 n개 (이미 근거인 것은 뺌).

    "15장 정도요"나 "넵 할게요"만 근거면 무슨 얘기인지 안 보여서 앞 메시지를 같이 보게 한다.
    시험지 48개 비교 (기준값 0.5, 근거만 → 앞 2개): 맞는 포인트 통과 67.8% → 78.5%, 같은 대화의 가짜 차단 90.6% → 84.2%.
    검증에만 쓰고 응답의 evidence에는 넣지 않는다.
    """
    pos = [order.index(i) for i in evidence_ids if i in order]
    if not pos or n <= 0:
        return []
    first = min(pos)
    return [i for i in order[max(0, first - n):first] if i not in evidence_ids]


def _todo_sentence(task: str, owner_name: str, due_text: str | None) -> str:
    """할 일 검증용 문장. 검증기가 담당자와 마감까지 확인할 수 있게."""
    return f"{owner_name} 담당: {task}" + (f" (마감: {due_text})" if due_text else "")


def _parse_date(s) -> date | None:
    try:
        return date.fromisoformat(s) if s else None
    except (TypeError, ValueError):
        return None


def _item_messages(board: BoardResponse) -> dict[str, list[str]]:
    """현황판 항목 ID → 그 항목의 근거 메시지 ID (항목, 사람, 반대 사람 근거 전부)."""
    out: dict[str, list[str]] = {}
    for key in ("common", "split", "new", "need_check", "todos"):
        for i in getattr(board, key):
            ids = list(i.evidence)
            for p in [*i.people, *i.opponents]:
                ids += p.evidence
            out[i.id] = ids
    return out


def with_last_at(sentences: list[Evidenced], board: BoardResponse, messages: list[Message]) -> list[SummarySentence]:
    """요약 문장마다 근거 메시지 중 마지막 시각을 붙이고 그 순서로 정렬 (시각을 모르는 문장은 뒤로).

    요약 근거는 현황판 항목 ID라서 항목 → 메시지 → 보낸 시각으로 찾아간다.
    """
    at = {m.id: m.sent_at for m in messages}
    by_item = _item_messages(board)
    out = []
    for s in sentences:
        times = [at[mid] for iid in s.evidence for mid in by_item.get(iid, []) if mid in at]
        out.append(SummarySentence(**s.model_dump(), last_at=max(times) if times else None))
    return sorted(out, key=lambda x: (x.last_at is None, x.last_at or datetime.min))


def _quote(quote_id, messages: dict[str, Message], evidence: list[str]) -> dict:
    """인용: 그 항목의 근거 메시지 중 하나면 원문과 보낸 사람을 그대로 복사 (LLM이 말을 바꾸지 않게)."""
    m = messages.get(quote_id) if isinstance(quote_id, str) and quote_id in evidence else None
    return {"quote_id": m.id, "quote": m.text, "speaker": m.member_id} if m else {}


class Writer:
    def __init__(
        self,
        primary: LLMClient,
        fallback: LLMClient | None = None,
        verifier: Verifier | None = None,
        max_retries: int = 1,
        verify_timeout: float = 10.0,
        conclusion_client: LLMClient | None = None,
        verify_context: int = 2,
    ):
        self.primary = primary
        self.fallback = fallback
        self.conclusion_client = conclusion_client or primary  # 결론은 항상 Claude
        self.verifier = verifier or PassThroughVerifier()
        self.max_retries = max_retries
        self.verify_timeout = verify_timeout
        self.verify_context = verify_context  # 포인트와 할 일 검증에 같이 넣을 앞 메시지 수

    # ---------- 공통 ----------
    async def _run(self, task: str, prompt: str, post: Callable[[dict], Awaitable[object]], plan=None):
        """(결과, 출처, 시도 횟수). 끝까지 실패하면 결과는 None.

        선생 LLM(API)에는 task별 작성 기준과 예시를 system에 더 붙인다 (teacher_guides.py).
        """
        if plan is None:
            plan = [(self.primary, 1 + self.max_retries)]
            if self.fallback is not None:
                plan.append((self.fallback, 1))
        attempts = 0
        for client, tries in plan:
            for _ in range(tries):
                attempts += 1
                try:
                    system = (
                        teacher_system(prompts.SYSTEM, task) if client.source is Source.api else prompts.SYSTEM
                    )
                    raw = await client.complete(system, prompt)
                    return await post(json.loads(raw)), client.source, attempts
                except (json.JSONDecodeError, ValidationError, Unusable, KeyError, TypeError, AttributeError) as e:
                    log.warning("쓸 수 없는 결과 (%s, %d번째): %s", client.source, attempts, e)
                except Exception as e:  # 네트워크, 타임아웃 등
                    log.warning("LLM 호출 실패 (%s, %d번째): %s", client.source, attempts, e)
        return None, Source.none, attempts

    async def _verify(self, task: str, sentence: str, evidence: list[Evidence]) -> VerifyResult:
        """검증기 호출. 근거가 없거나 검증기 오류(예외, 시간 초과)면 통과가 아니라 실패."""
        if not evidence:
            return VerifyResult(passed=False, score=0.0, reason="근거 없음")
        try:
            return await asyncio.wait_for(self.verifier.verify(task, sentence, evidence), self.verify_timeout)
        except asyncio.TimeoutError:
            return VerifyResult(passed=False, score=0.0, reason="검증기 시간 초과")
        except Exception as e:
            return VerifyResult(passed=False, score=0.0, reason=f"검증기 오류: {e}")

    async def _clean(self, task: str, items, valid: dict[str, Evidence]) -> tuple[list[Evidenced], int]:
        """근거 ID 확인 + 검증. (남은 문장, 버린 개수).

        item에 '_verify_text'가 있으면 그 문장으로 검증한다 (할 일: 담당자, 마감 포함).
        item에 '_context'(메시지 ID 목록)가 있으면 근거 앞에 붙여서 검증한다 (할 일: 앞 메시지).
        """
        kept, dropped = [], 0
        for it in items or []:
            verify_text = it.get("_verify_text") if isinstance(it, dict) else None
            context = it.get("_context", []) if isinstance(it, dict) else []
            e = Evidenced.model_validate(it)
            e.evidence = [i for i in e.evidence if i in valid]
            if not e.text.strip() or not e.evidence:
                dropped += 1
                continue
            premise = [valid[i] for i in context if i in valid] + [valid[i] for i in e.evidence]
            r = await self._verify(task, verify_text or e.text, premise)
            if not r.passed:
                log.info("검증 탈락 (%s, score=%.2f, %s): %s", task, r.score, r.reason, e.text)
                dropped += 1
                continue
            e.verified, e.verify_score = True, r.score
            kept.append(e)
        return kept, dropped

    # ---------- 구조화 ----------
    async def structure(self, req: StructureRequest) -> StructureResponse:
        msgs = [*req.recent_messages, req.message]
        order = [m.id for m in msgs]
        valid = _evidence_map(msgs, req.members)
        names = {m.id: m.name for m in req.members}
        ids_by_name = {m.name: m.id for m in req.members}
        open_ids = {o.id for o in req.open_items}
        prompt = prompts.structure(
            req.agenda_title, req.agenda_form, req.members, req.message, req.recent_messages, req.open_items, req.now
        )

        async def post(d):
            raw_points = d["points"]
            if not isinstance(raw_points, list):
                raise Unusable("points가 목록이 아님")
            points, dropped = [], 0
            for p in raw_points:
                if p.get("type") not in _TYPES or p.get("stance") not in _STANCES:
                    raise Unusable(f"정해진 값 밖: {p.get('type')}, {p.get('stance')}")
                text = (p.get("text") or "").strip()
                evidence = [i for i in p.get("evidence") or [req.message.id] if i in valid]
                if not text or not evidence:
                    dropped += 1
                    continue
                kind, owner, due = p["type"], p.get("owner"), None
                if kind == "할 일":
                    if owner not in names:  # 맡은 사람이 없으면 할 일이 아니라 요청
                        kind, owner = "요청", None
                    else:
                        due = resolve_due(p.get("due_text"), req.now) or _parse_date(p.get("due"))
                else:
                    owner = None
                verify_text = _todo_sentence(text, names[owner], p.get("due_text")) if owner else text
                # 앞 메시지를 같이 봄 (검증에만 쓰고 응답의 evidence는 그대로)
                premise = [valid[i] for i in [*_context_ids(evidence, order, self.verify_context), *evidence]]
                if owner and not owner_in_evidence(names[owner], premise):  # 할 일: 담당자는 코드로 한 번 더
                    # 내용은 맞고 담당자만 틀렸을 수 있어서 버리지 않고 맡은 사람이 없는 할 일처럼 요청으로
                    log.info("담당자 근거 없음 → 요청으로 (structure): %s", text)
                    kind, owner, due, verify_text = "요청", None, None, text
                r = await self._verify("structure", verify_text, premise)
                if not r.passed:
                    log.info("검증 탈락 (structure, score=%.2f, %s): %s", r.score, r.reason, text)
                    dropped += 1
                    continue
                answer_to = p.get("answer_to")
                target = p.get("target")
                if kind in ("질문", "요청"):  # 받는 사람은 모델이 이름으로 씀 → member_id로 ("전원"은 그대로)
                    target = ids_by_name.get(target, target)
                points.append(Point(
                    id=f"{req.message.id}-{len(points) + 1}",  # 포인트 ID는 코드가 붙임
                    text=text, type=kind, stance=p["stance"], reason=p.get("reason"), target=target,
                    owner=owner, due=due, answer_to=answer_to if answer_to in open_ids else None,
                    evidence=evidence, verify_score=r.score,
                ))
            return points, dropped

        res, src, n = await self._run("structure", prompt, post)
        if res is None:
            return StructureResponse(status=WriteStatus.failed, attempts=n)
        points, dropped = res
        status = WriteStatus.skipped if dropped and not points else WriteStatus.ok
        return StructureResponse(status=status, source=src, attempts=n, points=points)

    # ---------- 상황 요약 ----------
    async def summary(self, req: SummaryRequest) -> SummaryResponse:
        if _board_empty(req.board):
            return SummaryResponse(status=WriteStatus.skipped)
        valid = _board_evidence(req.board)
        prompt = prompts.summary(req.agenda_title, req.board, req.members)

        async def post(d):
            return await self._clean("summary", d["sentences"], valid)

        res, src, n = await self._run("summary", prompt, post)
        sentences = res[0] if res else []
        if not sentences:  # 못 썼거나 전부 걸러짐 → 템플릿
            return SummaryResponse(status=WriteStatus.template, attempts=n,
                                   sentences=with_last_at(summary_template(req.board), req.board, req.messages))
        return SummaryResponse(status=WriteStatus.ok, source=src, attempts=n,
                               sentences=with_last_at(sentences, req.board, req.messages))

    # ---------- 결론 ----------
    async def conclusion(self, req: ConclusionRequest) -> ConclusionResponse:
        if _board_empty(req.board):
            return ConclusionResponse(status=WriteStatus.skipped)
        valid = _evidence_map(req.evidence_messages, req.members)
        if req.vote_result:  # 투표 결과도 근거로 씀 (검증은 "투표 결과: A 4표, B 1표" 문장 기준)
            valid[prompts.VOTE_ID] = Evidence(message_id=prompts.VOTE_ID, speaker="투표",
                                              text="투표 결과: " + prompts.vote_counts(req.vote_result))
        by_id = {m.id: m for m in req.evidence_messages}
        order = [m.id for m in req.evidence_messages]
        names = {m.id: m.name for m in req.members}
        existing = {t.id for t in req.existing_todos}
        prompt = prompts.conclusion(
            req.agenda_title, req.members, req.board, req.evidence_messages, req.base_date, req.existing_todos,
            req.vote_result,
            previous_draft=req.previous_draft.model_dump(mode="json") if req.previous_draft else None,
            revision_request=req.revision_request,
        )

        async def checked(items, text_key: str):
            """근거 ID 확인 + 검증을 통과한 것만 (원래 dict, 검증 결과)."""
            out = []
            for it in items or []:
                if not isinstance(it, dict):
                    continue
                kept, _ = await self._clean("conclusion", [{"text": it.get(text_key) or "",
                                                            "evidence": it.get("evidence", [])}], valid)
                if kept:
                    out.append((it, kept[0]))
            return out

        def ids_only(evidence) -> list[str]:
            return [i for i in evidence or [] if i in valid]

        async def post(d):
            decision = None
            if d.get("decision"):
                dec = d["decision"]
                title, summary = (dec.get("title") or "").strip(), (dec.get("summary") or "").strip()
                kept, _ = await self._clean(
                    "conclusion", [{"text": f"{title}. {summary}" if summary else title,
                                    "evidence": dec.get("evidence", [])}], valid)
                if kept and title:  # 근거가 안 맞으면 결론 없음으로
                    decision = Decision(title=title, summary=summary, evidence=kept[0].evidence,
                                        verified=True, verify_score=kept[0].verify_score)

            reasons = []
            if decision:
                for it, e in await checked(d.get("reasons"), "text"):
                    reasons.append(Reason(text=e.text, tag=it.get("tag"), evidence=e.evidence, verified=True,
                                          verify_score=e.verify_score,
                                          **_quote(it.get("quote_id"), by_id, e.evidence)))
            other_opinions = [
                OtherOpinion(title=e.text, evidence=e.evidence, verified=True, verify_score=e.verify_score,
                             **_quote(it.get("quote_id"), by_id, e.evidence))
                for it, e in await checked(d.get("other_opinions"), "title")
            ]

            todos, moved = [], []
            for t in d.get("todos") or []:
                raw = t.get("owner_ids") or ([t["owner_id"]] if t.get("owner_id") else [])
                owners = [o for o in dict.fromkeys(raw) if o in names]
                ev = [i for i in t.get("evidence", []) if i in valid]
                context = _context_ids(ev, order, self.verify_context)  # 할 일: 앞 메시지를 같이 봄
                premise = [valid[i] for i in context + ev]
                owners = [o for o in owners if owner_in_evidence(names[o], premise)]
                if not owners:  # 담당자가 없거나 근거에 안 나오면 미결 사항으로 (내용까지 버리지 않음)
                    log.info("담당자 근거 없음 → 미결 사항으로 (conclusion): %s", t.get("task"))
                    moved.append({"text": t.get("task", ""), "evidence": t.get("evidence", [])})
                    continue
                item = {"text": t["task"], "evidence": t.get("evidence", []), "_context": context,
                        "_verify_text": _todo_sentence(t["task"], ", ".join(names[o] for o in owners),
                                                       t.get("due_text"))}
                kept, _ = await self._clean("conclusion", [item], valid)
                if not kept:
                    continue
                todos.append(TodoItem(
                    task=t["task"], owner_ids=owners,
                    due=resolve_due(t.get("due_text"), req.base_date) or _parse_date(t.get("due")),
                    evidence=kept[0].evidence,
                    existing_todo_id=t.get("existing_todo_id") if t.get("existing_todo_id") in existing else None,
                    verified=True, verify_score=kept[0].verify_score,
                ))
            open_issues, _ = await self._clean("conclusion", (d.get("open_issues") or []) + moved, valid)

            # 단계 이름과 다음 안건 질문은 사실 주장이 아니라서 검증 없이 근거 ID만 확인
            phases = []
            for p in d.get("phases") or []:
                ev = ids_only(p.get("evidence"))
                if (p.get("title") or "").strip() and ev:
                    times = [by_id[i].sent_at for i in ev if i in by_id]
                    phases.append(Phase(title=p["title"].strip(), start_at=min(times) if times else None,
                                        evidence=ev))
            phases.sort(key=lambda x: (x.start_at is None, x.start_at or datetime.min))
            next_agendas = []
            for a in d.get("next_agendas") or []:
                ev = ids_only(a.get("evidence"))
                if (a.get("title") or "").strip() and ev and a.get("tag") in ("확인 필요", "불일치", "신규"):
                    next_agendas.append(NextAgenda(title=a["title"].strip(), description=a.get("description"),
                                                   tag=a["tag"], evidence=ev))
            return ConclusionDraft(decision=decision, reasons=reasons, other_opinions=other_opinions, todos=todos,
                                   open_issues=open_issues, phases=phases, next_agendas=next_agendas[:3],
                                   brief=brief(req.agenda_title, decision))

        draft, src, n = await self._run("conclusion", prompt, post,
                                        plan=[(self.conclusion_client, 1 + self.max_retries)])
        if draft is None or not (draft.decision or draft.todos or draft.open_issues or draft.phases):
            return ConclusionResponse(status=WriteStatus.template, attempts=n,
                                      draft=conclusion_template(req.agenda_title, req.board, req.members))
        return ConclusionResponse(status=WriteStatus.ok, source=src, attempts=n, draft=draft)


def brief(agenda_title: str, decision: Decision | None) -> str:
    """회의록 카드 한 줄. LLM 없이 안건 제목과 결정으로 만든다."""
    return f"주요 논의: {agenda_title} 결정 사항: {decision.title if decision else '결론 없음'}"


# ---------- 템플릿 대체 (LLM이 못 썼을 때 현황판 그대로) ----------
def _board_empty(board: BoardResponse) -> bool:
    return not any(getattr(board, k) for k in ("common", "split", "new", "need_check", "todos"))


def summary_template(board: BoardResponse) -> list[Evidenced]:
    """칸별 첫 항목으로 최대 3문장. 근거는 현황판 항목 ID."""
    lines = [("common", "일치"), ("split", "불일치"), ("need_check", "확인 필요"),
             ("new", "신규"), ("todos", "할 일")]
    out = []
    for key, label in lines:
        items = getattr(board, key)
        if items:
            extra = f" 외 {len(items) - 1}개" if len(items) > 1 else ""
            out.append(Evidenced(text=f"{label}: {items[0].text}{extra}", evidence=[items[0].id]))
        if len(out) == 3:
            break
    return out


def conclusion_template(agenda_title: str, board: BoardResponse, members: list[Member]) -> ConclusionDraft:
    """결정은 비우고, 현황판 할 일 → 할 일, 불일치·확인 필요·신규 → 미결 사항. 근거는 원문 메시지 ID."""
    ids = {m.name: m.id for m in members} | {m.id: m.id for m in members}  # 현황판 owner는 member_id (이름도 받음)
    todos = [TodoItem(task=i.text, owner_ids=[ids[i.owner]], due=_parse_date(i.due), evidence=i.evidence)
             for i in board.todos if i.owner in ids]
    open_issues = [Evidenced(text=i.text, evidence=i.evidence) for k in ("split", "need_check", "new")
                   for i in getattr(board, k)]
    return ConclusionDraft(decision=None, todos=todos, open_issues=open_issues, brief=brief(agenda_title, None))
