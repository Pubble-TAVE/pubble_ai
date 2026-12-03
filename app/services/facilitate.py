"""진행 규칙 (연 담당): 현황판과 지금 상태를 보고 AI 진행자가 지금 말할지, 뭐라고 말할지 정한다. 모델 호출 없음.

/process-message 안에서 현황판 계산 다음에 부른다 (엔드포인트 없음).
규칙은 딥러닝 기능 정리 문서의 진행 규칙 표와 같다. 숫자는 FacilitateSettings에 모아 둔 임시값이다.

- 표의 상황이 새로 생길 때만 말한다. 같은 멘트(template, 항목)는 다시 하지 않는다 (last_actions로 판단).
- 바로 전 멘트에서 cooldown_minutes가 안 지났으면 말하지 않는다.
- 여러 상황이 겹치면 PRIORITY 순서로 하나만.
- 마감 독촉, 확인 필요에 답 없음 지목은 백엔드 스케줄러가 한다 (여기서는 안 함).
- 메시지 순서는 메시지 ID의 숫자(msg_12 → 12)로 센다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timedelta
from typing import Optional, Sequence

from app.schemas.board import BoardResponse, ClusterIn, ItemOut, PointIn
from app.schemas.common import Member, Message
from app.schemas.facilitate import FacilitateResult, LastAction, Participation


@dataclass(frozen=True)
class FacilitateSettings:
    """임시값. 가상 대화로 돌려 보며 조정한다."""

    new_idea_wait: int = 10  # 신규 항목 뒤로 메시지 몇 개 동안 반응이 없으면 의견 요청
    option_wait: int = 10  # 메시지 몇 개 동안 새 선택지(제안)가 없으면 투표 제안
    quiet_wait: int = 5  # 전원 참여 후 메시지 몇 개 동안 새 포인트가 없으면 칸별 정리
    repeat_min: int = 2  # 같은 사람이 같은 묶음에 몇 번 말하면 반복(교착)
    cooldown_minutes: int = 5  # 바로 전 멘트에서 이만큼 안 지났으면 말하지 않음


facilitate_settings = FacilitateSettings()

TEMPLATES = {
    "start": "'{agenda}' 의견을 모아요. 생각나는 걸 자유롭게 남겨 주세요.",
    "midpoint": "지금까지 정리해 볼게요. 일치 {common}개, 불일치 {split}개, 신규 {new}개가 나왔어요.",
    "midpoint_ask": " {names}님 의견도 궁금해요.",
    "new_idea": "'{text}' 아이디어에 아직 반응이 없어요. 어떻게 생각하세요?",
    "deadlock": "'{text}'에서 같은 주장이 반복되고 있어요. 어떤 기준으로 정하면 좋을까요?",
    "vote": "선택지가 {n}개 나왔어요: {options}. 투표로 정해 볼까요?",
    "sweep": "의견이 충분히 모인 것 같아요. 일치 → 확인 필요 → 신규 → 불일치 순서로 정리해 볼까요?",
    "end": "정리가 끝났어요. 회의를 마무리할까요?",
}
# 겹치면 앞에 있는 것 하나만
PRIORITY = ("start", "end", "sweep", "vote", "deadlock", "midpoint", "new_idea")
NEXT_STAGE = {"start": "의견 수집", "midpoint": "정리 중", "new_idea": None, "deadlock": "교착",
              "vote": "수렴", "sweep": "결론 준비", "end": "결론 준비"}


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
    ) -> FacilitateResult:
        """points, clusters는 이번 메시지까지 반영된 것 (현황판 계산에 넣은 것과 같음)."""
        now_order = order_of(message.id)
        done = {(a.template, a.item_id) for a in last_actions}
        keep_stage = stage or "의견 수집"

        def said(template: str, item_id: Optional[str] = None) -> bool:
            return (template, item_id) in done

        if last_actions and stage is not None:
            latest = max(a.at for a in last_actions)
            if message.sent_at - latest < timedelta(minutes=self.s.cooldown_minutes):
                return FacilitateResult(stage=keep_stage)

        candidates: dict[str, FacilitateResult] = {}

        # 안건 시작: 처음 불린 메시지
        if stage is None and not said("start"):
            candidates["start"] = FacilitateResult(
                type="message", template="start", text=TEMPLATES["start"].format(agenda=agenda_title))

        # 일치, 불일치, 신규가 처음 다 채워짐 → 중간 정리 + 미참여자 지목
        if board.common and board.split and board.new and not said("midpoint"):
            silent = _silent_members(members, participation)
            text = TEMPLATES["midpoint"].format(common=len(board.common), split=len(board.split), new=len(board.new))
            if silent:
                text += TEMPLATES["midpoint_ask"].format(names=", ".join(m.name for m in silent))
            candidates["midpoint"] = FacilitateResult(
                type="nudge" if silent else "message", template="midpoint", text=text,
                targets=[m.id for m in silent])

        # 신규에 반응 없음 (가장 오래된 것 하나)
        for item in sorted(board.new, key=lambda i: _last_order(i.evidence)):
            if now_order - _last_order(item.evidence) >= self.s.new_idea_wait and not said("new_idea", item.id):
                candidates["new_idea"] = FacilitateResult(
                    type="message", template="new_idea", item_id=item.id,
                    text=TEMPLATES["new_idea"].format(text=item.text))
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
                candidates["deadlock"] = FacilitateResult(
                    type="message", template="deadlock", item_id=c.id,
                    text=TEMPLATES["deadlock"].format(text=split_ids[c.id].text))
                break

        # 선택지 2개 이상 + 한동안 새 선택지 없음 → 투표 제안 (안건마다 한 번, 열린 투표가 없을 때)
        options = _options(board, points, clusters)
        last_option = _last_order([p.id for p in points if p.type == "제안"])
        if (len(options) >= 2 and not open_vote and not said("vote")
                and now_order - last_option >= self.s.option_wait):
            candidates["vote"] = FacilitateResult(
                type="vote_suggest", template="vote", buttons=["투표 열기"],
                text=TEMPLATES["vote"].format(n=len(options), options=", ".join(i.text for i in options)))

        # 전원 참여 + 한동안 새 포인트 없음 → 칸별 정리
        last_point = _last_order([p.id for p in points])
        if (members and not _silent_members(members, participation) and points and not said("sweep")
                and now_order - last_point >= self.s.quiet_wait):
            candidates["sweep"] = FacilitateResult(type="message", template="sweep", text=TEMPLATES["sweep"])

        # 정리 끝: 칸별 정리 뒤 불일치가 없거나, 투표가 끝남 → [종료] 안내
        vote_over = said("vote") and not open_vote
        if said("sweep") and not said("end") and (not board.split or vote_over):
            candidates["end"] = FacilitateResult(
                type="message", template="end", buttons=["종료"], text=TEMPLATES["end"])

        for key in PRIORITY:
            if key in candidates:
                result = candidates[key]
                result.stage = NEXT_STAGE[key] or keep_stage
                return result
        return FacilitateResult(stage=keep_stage)


def _silent_members(members: list[Member], participation: list[Participation]) -> list[Member]:
    spoke = {p.member_id for p in participation if p.message_count > 0}
    return [m for m in members if m.id not in spoke]


def _options(board: BoardResponse, points: list[PointIn], clusters: list[ClusterIn]) -> list[ItemOut]:
    """선택지 = 제안 포인트가 들어 있는 현황판 항목 (일치, 불일치, 신규)."""
    proposals = {p.id for p in points if p.type == "제안"}
    in_cluster = {c.id: {cp.id for cp in c.points} for c in clusters}
    out = []
    for item in [*board.common, *board.split, *board.new]:
        ids = in_cluster.get(item.id) or {item.id.removeprefix("solo:")}
        if ids & proposals:
            out.append(item)
    return out
