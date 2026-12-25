"""진행 규칙 (연 담당): 현황판과 지금 상태를 보고 AI 진행자가 지금 말할지, 뭐라고 말할지 정한다. 모델 호출 없음.

/process-message 안에서 현황판 계산 다음에 부른다 (엔드포인트 없음).
규칙은 딥러닝 기능 정리 문서의 진행 규칙 표와 같다. 숫자는 app/config.py의 FacilitateSettings에 모아 둔 임시값이다.

- 표의 상황이 새로 생길 때만 말한다. 같은 멘트(template, 항목)는 다시 하지 않는다 (last_actions로 판단).
- 바로 전 멘트에서 cooldown_minutes가 안 지났거나, 메시지가 action_gap_messages개 오기 전이면 말하지 않는다.
- 여러 상황이 겹치면 PRIORITY 순서로 하나만.
- 멘트는 피그마의 Pubble 카드 모양으로 만든다 (제목, 태그 붙은 줄, 안내, 버튼). 문구는 아래 카드 함수에 모아 둔다.
- 안건 시작 카드는 백엔드가 보낸다 (여기서는 안 함).
- 마감 독촉, 확인 필요에 답 없음 지목은 백엔드 스케줄러가 한다 (여기서는 안 함).
- 메시지 순서는 메시지 ID의 숫자(msg_12 → 12)로 센다.
"""
from __future__ import annotations

import re
from datetime import timedelta
from typing import Optional, Sequence

from app.config import FacilitateSettings, facilitate_settings
from app.schemas.board import BoardResponse, ClusterIn, ItemOut, PointIn
from app.schemas.common import Member, Message
from app.schemas.facilitate import (
    Button, CardLine, CardTag, FacilitateResult, LastAction, Participation, VoteDraft,
)

# 겹치면 앞에 있는 것 하나만
PRIORITY = ("end", "sweep", "vote", "deadlock", "midpoint", "new_idea")
NEXT_STAGE = {"midpoint": "정리 중", "new_idea": None, "deadlock": "교착",
              "vote": "수렴", "sweep": "결론 준비", "end": "결론 준비"}


# ---------------------------------------------------------------- 카드 문구

def _line(tag: CardTag, items: Sequence[ItemOut]) -> list[CardLine]:
    """칸마다 한 줄: 인원이 가장 많은 항목 (같으면 최근 것). 나머지는 개수만."""
    if not items:
        return []
    top = max(items, key=lambda i: (len(i.people) + len(i.opponents), _last_order(i.evidence)))
    more = f" 외 {len(items) - 1}개" if len(items) > 1 else ""
    return [CardLine(tag=tag, text=top.text + more, item_id=top.id)]


def _midpoint_card(board: BoardResponse, silent: list[Member]) -> FacilitateResult:
    """실시간 요약 카드."""
    return FacilitateResult(
        type="nudge" if silent else "message", template="midpoint", targets=[m.id for m in silent],
        title="지금까지의 의견을 정리했어요.",
        lines=[*_line("일치", board.common), *_line("불일치", board.split), *_line("신규", board.new),
               *_line("확인 필요", board.need_check)],
        note=f"{', '.join(m.name for m in silent)}님 의견도 궁금해요." if silent else None)


def _deadlock_card(board: BoardResponse, item: ItemOut) -> FacilitateResult:
    """논의 진행 카드 (같은 주장 반복)."""
    return FacilitateResult(
        type="message", template="deadlock", item_id=item.id, title="다음 쟁점을 논의해 주세요.",
        lines=[*_line("일치", board.common), *_line("불일치", [item]),
               CardLine(tag="다음 단계", text="같은 주장이 반복되고 있어요. 어떤 기준으로 정할지 이야기해 주세요.")])


def _sweep_card(board: BoardResponse) -> FacilitateResult:
    """논의 진행 카드 (칸별 정리). 남은 칸을 확인 필요 → 신규 → 불일치 순서로 안내한다."""
    left = [name for name, items in
            (("확인 필요", board.need_check), ("신규", board.new), ("불일치", board.split)) if items]
    if len(left) > 1:
        step = f"{', '.join(left)} 순서로 하나씩 정리해 주세요."
    elif left:
        step = f"{left[0]} 의견을 정리해 주세요."
    else:
        step = "더 나눌 의견이 있으면 남겨 주세요."
    return FacilitateResult(
        type="message", template="sweep", title="다음 쟁점을 논의해 주세요.",
        lines=[*_line("일치", board.common), *_line("불일치", board.split), CardLine(tag="다음 단계", text=step)])


def _vote_card(question: str, options: list[str]) -> FacilitateResult:
    """투표 제안 카드. 질문과 선택지는 vote에도 따로 준다 (투표 등록 화면을 미리 채움)."""
    return FacilitateResult(
        type="vote_suggest", template="vote", title="투표로 결론을 정해 보세요.",
        lines=[CardLine(tag="요약", text=question), CardLine(tag="투표", text=", ".join(options))],
        note="투표를 만들기 전에 선택지를 확인해 주세요.",
        buttons=[Button(label="투표 만들기", action="open_vote")],
        vote=VoteDraft(question=question, options=options))


def _new_idea_card(item: ItemOut, topic: Optional[str]) -> FacilitateResult:
    """의견 확인 카드. 버튼은 그 항목의 원문 보기."""
    return FacilitateResult(
        type="message", template="new_idea", item_id=item.id,
        title=f"{topic or '새 아이디어'}에 대한 의견을 확인해 주세요.",
        lines=[CardLine(tag="요약", text=item.text, item_id=item.id),
               CardLine(tag="확인 필요", text="아직 반응이 없어요. 어떻게 생각하는지 남겨 주세요.")],
        buttons=[Button(label="의견 확인", action="view_item", item_id=item.id)])


def _end_card(board: BoardResponse) -> FacilitateResult:
    """종료 제안 카드."""
    counts = [f"{name} {len(items)}개" for name, items in
              (("일치", board.common), ("불일치", board.split), ("신규", board.new),
               ("확인 필요", board.need_check)) if items]
    return FacilitateResult(
        type="message", template="end", title="회의를 마무리할까요?",
        lines=[CardLine(tag="요약", text=f"{', '.join(counts)}가 있어요.")] if counts else [],
        note="종료하면 결론을 정리할게요.", buttons=[Button(label="종료", action="end")])


# ---------------------------------------------------------------- 규칙

def order_of(message_id: str) -> int:
    """msg_12 → 12, msg_4-1 → 4. 숫자가 없으면 0."""
    m = re.search(r"\d+", message_id)
    return int(m.group()) if m else 0


def _last_order(ids: Sequence[str]) -> int:
    return max((order_of(i) for i in ids), default=0)


class Facilitator:
    def __init__(self, settings: FacilitateSettings = facilitate_settings):
        self.s = settings

    def decide(
        self,
        *,
        message: Message,
        agenda_title: str,
        members: list[Member],
        board: BoardResponse,
        points: list[PointIn],
        clusters: list[ClusterIn],
        stage: Optional[str],
        open_vote: bool,
        participation: list[Participation],
        last_actions: list[LastAction],
        vote_closed: bool = False,
    ) -> FacilitateResult:
        """points, clusters는 이번 메시지까지 반영된 것 (현황판 계산에 넣은 것과 같음).
        vote_closed: 이 안건의 투표가 마감됨 (요청의 vote.status == "closed")."""
        now_order = order_of(message.id)
        done = {(a.template, a.item_id) for a in last_actions}
        keep_stage = stage or "의견 수집"

        def said(template: str, item_id: Optional[str] = None) -> bool:
            return (template, item_id) in done

        if last_actions and stage is not None:
            latest = max(a.at for a in last_actions)
            if message.sent_at - latest < timedelta(minutes=self.s.cooldown_minutes):
                return FacilitateResult(stage=keep_stage)
            said_at = [order_of(a.message_id) for a in last_actions if a.message_id]
            if said_at and now_order - max(said_at) < self.s.action_gap_messages:
                return FacilitateResult(stage=keep_stage)

        candidates: dict[str, FacilitateResult] = {}

        # 일치, 불일치, 신규가 처음 다 채워짐 → 중간 정리 + 미참여자 지목
        if board.common and board.split and board.new and not said("midpoint"):
            candidates["midpoint"] = _midpoint_card(board, _silent_members(members, participation))

        # 신규에 반응 없음 (가장 오래된 것 하나). 칸별 정리나 마무리 안내를 한 뒤에는 묻지 않음
        # (정리 단계에서 새 아이디어 반응을 계속 물으면 흐름이 거꾸로 감. 12/12 dlg_0001 실행에서 마무리 안내 뒤 5번 나옴)
        wrapping_up = said("sweep") or said("end")
        for item in ([] if wrapping_up else sorted(board.new, key=lambda i: _last_order(i.evidence))):
            if now_order - _last_order(item.evidence) >= self.s.new_idea_wait and not said("new_idea", item.id):
                topic = next((p.target for p in _item_points(item, points, clusters) if p.target), None)
                candidates["new_idea"] = _new_idea_card(item, topic)
                break

        # 같은 주장 반복 (불일치 항목에서 같은 사람이 repeat_min번 이상)
        split_ids = {i.id: i for i in board.split}
        by_point = {p.id: p for p in points}
        for c in clusters:
            if c.id not in split_ids or said("deadlock", c.id):
                continue
            counts: dict[str, int] = {}
            for cp in c.points:
                p = by_point.get(cp.id)
                if p is not None:
                    counts[p.speaker] = counts.get(p.speaker, 0) + 1
            if counts and max(counts.values()) >= self.s.repeat_min:
                candidates["deadlock"] = _deadlock_card(board, split_ids[c.id])
                break

        # 선택지 2개 이상 + 한동안 새 선택지 없음 → 투표 제안 (안건마다 한 번, 열린 투표가 없을 때)
        chosen = _options(board, points, clusters, self.s)
        options = list(dict.fromkeys(_option_text(i, points, clusters) for i in chosen))  # 투표 결과를 선택지 글자로 받으므로 같은 글은 하나로
        last_option = _last_order([p.id for p in points if p.type == "제안"])
        if (len(options) >= 2 and not open_vote and not said("vote")
                and now_order - last_option >= self.s.option_wait):
            question = _vote_question(chosen, points, clusters, self.s) or agenda_title
            candidates["vote"] = _vote_card(question, options)

        # 전원 참여 + 한동안 새 포인트 없음 → 칸별 정리
        last_point = _last_order([p.id for p in points])
        if (members and not _silent_members(members, participation) and points and not said("sweep")
                and now_order - last_point >= self.s.quiet_wait):
            candidates["sweep"] = _sweep_card(board)

        # 정리 끝: 칸별 정리 뒤 불일치가 없거나, 투표가 마감됨 → [종료] 안내
        # (투표를 제안만 하고 안 열었으면 끝난 게 아님. 마감(closed)일 때만)
        vote_over = said("vote") and vote_closed
        if said("sweep") and not said("end") and (not board.split or vote_over):
            candidates["end"] = _end_card(board)

        for key in PRIORITY:
            if key in candidates:
                result = candidates[key]
                result.stage = NEXT_STAGE[key] or keep_stage
                return result
        return FacilitateResult(stage=keep_stage)


def _silent_members(members: list[Member], participation: list[Participation]) -> list[Member]:
    spoke = {p.member_id for p in participation if p.message_count > 0}
    return [m for m in members if m.id not in spoke]


def _item_points(item: ItemOut, points: list[PointIn], clusters: list[ClusterIn]) -> list[PointIn]:
    """현황판 항목에 들어 있는 포인트 (묶음이면 묶음의 포인트, 아니면 자기 자신)."""
    ids = next(([cp.id for cp in c.points] for c in clusters if c.id == item.id), None) or [item.id.removeprefix("solo:")]
    return [p for p in points if p.id in ids]


def _option_text(item: ItemOut, points: list[PointIn], clusters: list[ClusterIn]) -> str:
    """선택지 글. 대표가 반대 입장이면 현황판이 글 뒤에 "반대"를 붙이는데("피자 반대"), 선택지에는 안 이름만 쓴다."""
    plain = item.text.removesuffix(" 반대")
    return plain if any(p.text == plain for p in _item_points(item, points, clusters)) else item.text


def _vote_question(options: list[ItemOut], points: list[PointIn], clusters: list[ClusterIn],
                   s: FacilitateSettings = facilitate_settings) -> Optional[str]:
    """투표 질문 = 선택지들이 공통으로 가리키는 대상 이름 (예: 점심 메뉴). 공통된 대상이 없으면 None."""
    targets = [[p.target for p in _item_points(i, points, clusters) if p.type == "제안" and _norm(p.target)]
               for i in options]
    every = [t for ts in targets for t in ts]
    shared = [t for t in every
              if all(any(_similar(_norm(t), _norm(x), s.target_similarity) for x in ts) for ts in targets)]
    # 가장 많이 나온 이름, 같으면 짧은 이름
    return min(shared, key=lambda t: (-every.count(t), len(t))) if shared else None


def _options(board: BoardResponse, points: list[PointIn], clusters: list[ClusterIn],
             s: FacilitateSettings = facilitate_settings) -> list[ItemOut]:
    """투표 선택지 = 제안 포인트가 들어 있는 현황판 항목 (일치, 불일치, 신규) 중 같은 대상끼리.

    한 안건 안에서도 성격이 다른 제안이 섞이므로 ("벌금 도입"과 "안건 사전 배포") 제안의 대상(target)이
    비슷한 항목끼리 묶고, 가장 큰 묶음만 쓴다 (두 개 이상 모인 무리가 없으면 전체). 많으면 인원이 많은 순으로 vote_max_options개까지.
    """
    by_id = {p.id: p for p in points}
    in_cluster = {c.id: [cp.id for cp in c.points] for c in clusters}
    items, targets = [], []
    for item in [*board.common, *board.split, *board.new]:
        ids = in_cluster.get(item.id) or [item.id.removeprefix("solo:")]
        props = [by_id[i] for i in ids if i in by_id and by_id[i].type == "제안"]
        if props:
            items.append(item)
            targets.append([_norm(p.target) for p in props if _norm(p.target)])
    if not items:
        return []
    # 대상이 비슷한 항목끼리 이어서 무리를 만든다
    group = list(range(len(items)))

    def find(k: int) -> int:
        while group[k] != k:
            group[k] = group[group[k]]
            k = group[k]
        return k

    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            # 대상이 없는 제안끼리는 한 무리 (구분할 근거가 없음)
            if (not targets[a] and not targets[b]) or any(
                    _similar(x, y, s.target_similarity) for x in targets[a] for y in targets[b]):
                group[find(a)] = find(b)
    teams: dict[int, list[int]] = {}
    for k in range(len(items)):
        teams.setdefault(find(k), []).append(k)

    def people(k: int) -> int:
        return len(items[k].people) + len(items[k].opponents)

    best = max(teams.values(), key=lambda t: (len(t), sum(people(k) for k in t)))
    if len(best) < 2:
        # 대상이 다 제각각이면 (주제 후보처럼 안 이름이 곧 대상) 나눌 근거가 없으므로 전체에서 고른다
        best = list(range(len(items)))
    keep = sorted(best, key=lambda k: -people(k))[: s.vote_max_options]
    return [items[k] for k in sorted(keep)]


def _norm(text: Optional[str]) -> str:
    return re.sub(r"\s+", "", text or "")


def _similar(a: str, b: str, threshold: float) -> bool:
    """대상 두 개가 같은 대상인지: 한쪽이 다른 쪽을 포함하거나, 글자 두 개씩 겹치는 비율이 threshold 이상."""
    if a in b or b in a:
        return True
    pa = {a[i:i + 2] for i in range(len(a) - 1)} or {a}
    pb = {b[i:i + 2] for i in range(len(b) - 1)} or {b}
    return len(pa & pb) / len(pa | pb) >= threshold
