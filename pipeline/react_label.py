"""반응 라벨을 Claude가 다시 붙인다 (생성 LLM이 대화와 같이 붙인 반응은 틀린 게 많아서, 12-15 검수).

- 기준은 서비스 반응 분류와 같은 GUIDE (app/services/reaction.py, 12-14 가은: GUIDE가 정답 기준)
- 서비스는 메시지 하나씩 최근 메시지만 보지만, 여기서는 대화 전체를 한 번에 본다 (선생이라 더 넓게 봄)
- 생성 LLM의 원래 라벨은 gen_reaction, gen_reply_to로 남긴다 (비교용)
- 답장 기능(user_reply_to)은 실제 입력이라 그대로. 동의·반대·확인이면 reply_to도 그 값
"""
import json

from app.schemas.common import Member
from app.services import prompts
from app.services.reaction import GUIDE
from pipeline.clients import UsageLog

REACTIONS = {"내용 있음", "동의", "반대", "확인", "잡담"}
REPLY = {"동의", "반대", "확인"}

SYSTEM = prompts.SYSTEM + "\n\n" + GUIDE.split("\n출력:")[0] + """

[task] reaction_all
대화 전체의 메시지마다 reaction과 reply_to를 붙인다. 메시지 하나씩 위 기준으로 판단하되, 앞뒤 흐름을 보고 정한다.
- 앞 메시지가 제안·의견이면 "넵", "좋아요"는 동의. 할 일이나 공지를 받았다는 표시일 때만 확인
- 결정을 선언하는 말("세미나실로 정했어요", "그럼 B안으로 갈게요")은 내용 있음
- reply_to는 그 메시지보다 앞에 있는 메시지 ID만
출력: {"labels": [{"id": "msg_1", "reaction": "...", "reply_to": "msg_N" 또는 null}, ...]} (모든 메시지, 순서대로)"""


def build_user(order: dict, dialog: dict) -> str:
    from pipeline.label import to_messages
    members = [Member(id=m["id"], name=m["name"]) for m in order["members"]]
    return f"안건: {order['agenda']}\n대화:\n{prompts.fmt_messages(to_messages(dialog), members)}"


def apply(dialog: dict, raw: str) -> tuple[dict, list[str]]:
    """Claude 답을 대화에 적용. 문제가 있으면 (원래 대화, 문제 목록)."""
    try:
        labels = {x["id"]: x for x in json.loads(raw)["labels"]}
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        return dialog, [f"반응 라벨 JSON 문제: {e}"]
    msgs, seen, problems = [], set(), []
    for m in dialog["messages"]:
        x = labels.get(m["id"])
        if not x or x.get("reaction") not in REACTIONS:
            problems.append(f"{m['id']}: 반응 라벨 없음 또는 값 {x and x.get('reaction')}")
            seen.add(m["id"])
            continue
        r = x["reaction"]
        reply_to = None
        if r in REPLY:
            reply_to = m.get("user_reply_to") or (x.get("reply_to") if x.get("reply_to") in seen else None)
        msgs.append({**m, "reaction": r, "reply_to": reply_to,
                     "gen_reaction": m.get("gen_reaction", m.get("reaction")),
                     "gen_reply_to": m.get("gen_reply_to", m.get("reply_to"))})
        seen.add(m["id"])
    if problems:
        return dialog, problems
    return {**dialog, "messages": msgs}, []


async def relabel(order: dict, dialog: dict, claude, log: UsageLog) -> tuple[dict, list[str]]:
    user = build_user(order, dialog)
    problems: list[str] = []
    for _ in range(2):  # 깨지면 한 번 더
        raw = await claude.call("reaction", SYSTEM, user, log)
        new, problems = apply(dialog, raw)
        if not problems:
            return new, []
    return dialog, problems


def changed(dialog: dict) -> int:
    """생성 LLM 라벨과 달라진 메시지 수 (검수용)."""
    return sum(1 for m in dialog["messages"] if m.get("gen_reaction") and m["gen_reaction"] != m["reaction"])
