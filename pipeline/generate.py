"""주문서 → 가상 회의 대화 (Gemini).

Gemini가 같이 내는 것 (주문서를 아는 쪽이 붙여야 정확함):
messages(+ reaction, reply_to, user_reply_to), intended_points, stages, outcome
"""
import json
import random
import re

SYSTEM = """너는 한국 대학생, 직장인 팀의 채팅방 대화를 그대로 재현하는 작가다.
규칙:
- 실제 카카오톡, 슬랙처럼 쓴다. 맞춤법을 일부러 틀리지 않되 구어체, 줄임말, ㅋㅋ, ㅇㅋ를 자연스럽게 섞는다.
- AI로 정리한 긴 글은 AI가 쓴 티가 나게 쓴다 (번호 목록, 소제목, "정리해봤어요!" 같은 시작).
- 주문서의 인원, 메시지 수, 길이 비율, 넣을 상황, 결말을 반드시 지킨다.
- 사람마다 성격(persona)대로 말한다.
- 자기 자신을 "OO님"으로 부르지 않는다. "OO님"은 다른 사람을 부를 때만 쓴다 (speaker와 같은 이름에 님을 붙이지 않음).
- 메시지 시간은 opened_at부터 days 안에서, 몇 분~몇 시간 간격으로 흐른다.
- 규칙에 따옴표로 든 예시 문장은 설명용이다. 대화에 그대로 옮겨 쓰지 않고, 상황에 맞는 자기 말로 쓴다.
- 반드시 지정된 JSON 하나만 출력한다."""

LABEL_RULES = """메시지마다 붙일 라벨:
- reaction: 내용 있음 / 동의 / 반대 / 확인 / 잡담 (이 5개 중 하나만. 질문, 요청도 내용 있음)
  - 잡담 = 현황판에 올릴 안건 내용이 없는 메시지 (농담, 웃음, 진행 발언 "자유롭게 의견 주세요", 쪼개진 꼬리 줄)
  - 진행 발언: "다른 분들도 의견 주세요"처럼 흐름만 넘기는 말. 사람을 지목해도 의견만 구하면 잡담
  - "저도요", "ㅇㅋ", "좋아요", "+1" → 동의. "ㄴㄴ", "그건 좀.." → 반대
  - 동의나 반대에 말이 덧붙으면: 앞 말을 되풀이하거나 감탄만 하면 동의/반대, 새 이유나 새 안이 있으면 내용 있음
    (맞장구에 앞 말을 반복하면 동의, 맞장구 뒤에 해결 방향을 붙이면 내용 있음, 거절 뒤에 이유를 붙이면 내용 있음)
  - "넵", "알겠습니다" → 앞 메시지가 공지나 정보, 이미 정해진 할 일이면 확인. 제안이나 의견이면 동의
  - 요청이나 질문을 받은 사람의 수락·긍정 답("넵", "네", "ㅇㅋ")은 동의 (확인 아님)
  - 수락에 내용이 있으면 내용 있음 ("넵 제가 볼게요", "제가 할게요", "제가 도와드릴까요?")
  - "~하시나요?", "~될까요?", "누가 하죠?" 같은 질문은 짧아도 내용 있음
  - 입장이 들어 있으면 짧아도 내용 있음 (웃으며 툭 던진 짧은 불만이나 비꼼도 입장이 있으면 내용 있음)
  - 실제로 할 일을 시키는 말은 내용 있음 ("누가 자료 좀 찾아봐 주세요")
  - 결정이나 정리를 선언하는 말(어떤 안으로 하자고 못박는 말)은 짧아도 내용 있음
  - 안건 내용 없이 흐름만 말하면 잡담 (결론이 안 난다는 한탄, 다음에 이어서 하자는 말, 확인해 달라는 진행 발언)
  - 여러 안 중 어느 안인지 이름을 말하면 짧아도 내용 있음 ("1번이 좋네요", "B안 한 표", "그럼 그걸로 가죠"처럼 안을 콕 집음).
    앞 메시지에 안이 하나뿐이면 이름을 말해도 동의/반대
  - 반대에 이유가 붙으면 짧아도 내용 있음 (왜 안 되는지, 무엇이 걱정인지가 있으면). 이유 없이 거절만 하면 반대
  - 반대가 나오는 대화에는 이유 없이 짧게 거절만 하는 반대도 섞는다 (반대 중 절반쯤. 이유는 나중에 따로 말하거나 끝까지 안 말함)
- reply_to: 동의, 반대, 확인이면 대상 메시지 ID. 답장 기능을 안 썼어도 대상이 짐작되면 그 ID를 쓴다 (대부분 바로 앞이나 몇 개 앞의 메시지).
  null은 앞 메시지 여러 개 중 어디에 대한 건지 정말 모를 때만 (드물게). 대상 메시지에 포인트가 여러 개여도 그 메시지 ID
  - 대상은 내용 있음 메시지다. 앞 사람의 "ㅇㅋ", "넵"에 이어 "저도요"를 달면 그 반응이 아니라 그 반응이 가리킨 원래 메시지
  - 잡담(인사, 농담, "고생하셨어요")에 맞장구치는 말은 동의·확인이 아니라 잡담
  - 남의 반대에 동조하면("ㄴㄴ"에 "ㅇㅋ") reaction 반대, reply_to는 그 반대가 가리킨 원래 메시지
- user_reply_to: 답장 기능을 쓴 메시지만 대상 메시지 ID, 아니면 null. 동의, 반대, 확인이고 user_reply_to가 있으면 reply_to도 같은 값"""

OUTPUT = """출력 형식:
{"plan": {"decided": ["대화 끝까지 팀이 합의하는 것"], "undecided": ["끝까지 정하지 못하는 것"]},
 "messages": [{"id": "msg_1", "speaker": "u1", "name": "지민", "time": "YYYY-MM-DDTHH:MM", "text": "...",
               "reaction": "내용 있음", "reply_to": null, "user_reply_to": null}],
 "intended_points": [{"speaker": "u1", "point": "의도한 주장 한 줄", "message_ids": ["msg_1"]}],
 "stages": [{"from": "msg_1", "to": "msg_12", "stage": "의견 수집 / 정리 중 / 교착 / 수렴 / 결론 준비 / 이탈 중 하나"}],
 "outcome": {"decision": {"text": "...", "evidence": ["msg_id"]} 또는 null,
             "todos": [{"task": "...", "owner": "u1", "due_text": "...", "evidence": ["msg_id"]}],
             "open_issues": [{"text": "...", "evidence": ["msg_id"]}]}}
메시지 ID는 msg_1부터 순서대로. speaker는 팀원 id, name은 그 팀원의 이름 (text를 쓰기 전에 누가 말하는지 확인용).
text 안에서 "OO님"으로 부르는 사람은 name과 다른 사람이어야 한다.
plan을 맨 먼저 쓴다: 주문서 결말에 맞게 무엇이 합의되고 무엇이 안 되는지 정한다. 메시지와 outcome은 plan대로 쓴다.
- 결말 "결론과 할 일까지": decided에 안건의 결론이 있고, 할 일을 맡는 사람이 있다
- 결말 "미결 사항이 남음": decided는 일부만, undecided가 남는다
- 결말 "결론 없이 끝남": decided는 빈 목록. 대화에서 어떤 안도 합의되지 않는다.
  누구도 "확정", "결정", "~로 하죠"로 정리하지 않고, 정리글에도 확정이라고 쓰지 않는다. 두세 명이 동의해도 다른 사람이 반대하거나 보류한다
outcome은 실제로 쓴 대화 내용 그대로 적는다:
- decision: plan의 decided를 한 문장으로 (대화에서 합의된 것). decided가 비면 null
- todos: 대화에서 누가 맡겠다고 한 일. due_text는 대화에 나온 마감 표현 그대로 ("금요일까지"), 대화에 없으면 null"""


# 규칙에 든 예시 문장 중 대화에 그대로 나오면 베낀 것 (실제로도 흔한 말 "ㅇㅋ", "제가 할게요", "자유롭게 의견 주세요"는 뺌)
TAKES_TASK = re.compile(r"(할게요|올릴게요|올려둘게요|볼게요|드릴게요|하겠습니다|해올게요|맡을게요)")  # 수락에 할 일이 붙음
# 반대에 붙은 이유 (B: "ㄴㄴ 일정이 너무 빠듯해요"는 내용 있음. 반응 분류 GUIDE와 같은 기준)
REASON = re.compile(r"(때문|해서|라서|니까|너무|부족|짧|길어|많아|적어|걱정|힘들|어렵|어려워|안 맞|애매|비싸|늘어|빠듯|촉박|부담|위험|복잡|불편|느려|안 돼서|못 해서|이미|나중에|텐데|낫|나을|말고|바쁘|바쁜|귀찮|무리|번거|빡빡|밀려|느라|떨어|비효율)")
EXAMPLES = ["그러게요 양이 많네요", "맞아요 조절이 필요해 보여요", "준비 기간이 너무 짧아요", "또 기능 추가요?"]


VOTE = """- 투표: 이 대화에는 투표가 나온다. 선택지가 2개 이상 나오고 한동안 새 선택지가 없으면 Pubble이 투표를 제안하고,
  누군가 [투표 열기]를 눌러 투표가 열린다 (Pubble 메시지와 시스템 메시지는 messages에 넣지 않는다. 팀원만 말한다).
  팀원은 "투표 열렸네요", "저는 2번 찍었어요"처럼 자연스럽게 언급한다. 1인 1표, 결과는 마감 뒤에 공개.
  결과는 plan과 맞춘다: 결론이 나는 결말이면 투표가 마감되고(closed_after, result를 채움) 한 선택지가 이김. "결론 없이 끝남"이면 동점이거나 대화가 끝날 때까지 마감되지 않음.
  {split}
  출력에 "vote"를 넣는다: {"options": ["선택지", ...], "opened_after": "투표가 열린 직전 메시지 ID",
  "closed_after": "마감 직전 메시지 ID 또는 null(안 끝남)", "result": {"선택지": 표 수} 또는 null(안 끝남)}
  표 수 합은 팀원 수 이하."""


def vote_text(order: dict) -> str:
    """투표 규칙 + 마감되면 나올 표 수 목표 (목표가 없으면 몰표가 많이 나옴: 8:0, 6:0:0)."""
    if not order.get("vote"):
        return ""
    split = order.get("vote_split")
    if split:
        split = f"마감되면 표는 {':'.join(map(str, split))}처럼 갈린다 (이긴 선택지가 맨 앞. 진 쪽에 투표한 사람도 대화에서 이유를 말한다)."
    else:
        split = "마감되면 표 수는 대화에 맞게."
    return VOTE.replace("{split}", split)


def prompt(order: dict) -> str:
    members = "\n".join(f"- {m['id']} {m['name']}: {m['persona']}" for m in order["members"])
    situations = "\n".join(f"- {s}" for s in order["situations"])
    mix = ", ".join(f"{k} 약 {v}%" for k, v in order["length_mix"].items())
    return f"""주문서
- 안건: {order['agenda']} (형태: {order['form']}, 종류: {order['kind']})
- 팀원 ({len(order['members'])}명):
{members}
- 메시지 수: {order['n_messages']}개 (±5)
- 길이 비율: {mix}
- 기간: {order['days']}일, 시작 {order['opened_at']}, 안건 마감 {order['deadline']}
- 넣을 상황:
{situations}
- 답장 기능 사용: 메시지의 약 {order['reply_ratio']}%만 (나머지는 답장 없이 보냄. 실제 사용자는 답장을 자주 안 씀)
- 익명 메시지, Pubble을 부르는 메시지("@Pubble")는 넣지 않는다 (MVP에 없는 기능)
- 결말: {order['ending']}
{vote_text(order)}
{LABEL_RULES}

{OUTPUT}"""


def continue_prompt(order: dict, dialog: dict) -> str:
    """짧게 끝난 대화를 이어 쓰게 한다. 마무리 라벨은 대화 전체 기준으로 다시 받는다."""
    msgs = dialog["messages"]
    remaining = max(order["n_messages"] - len(msgs), 5)
    so_far = json.dumps(msgs, ensure_ascii=False)
    return f"""{prompt(order)}

지금까지 쓴 대화 (메시지 {len(msgs)}개):
{so_far}

대화가 주문서보다 짧다. msg_{len(msgs) + 1}부터 이어서 메시지 {remaining}개를 더 쓴다.
- 앞 대화와 자연스럽게 이어지고, 주문서의 넣을 상황 중 아직 안 나온 것을 넣고, 결말에 맞게 마무리한다.
- messages에는 새로 쓴 메시지만 넣는다.
- intended_points, stages, outcome은 앞 대화까지 포함한 대화 전체 기준으로 다시 쓴다."""


def merge(dialog: dict, more: dict) -> dict:
    """이어 쓴 메시지를 붙이고, 마무리 라벨은 새 것으로 바꾼다. ID가 겹치면 뒤 번호로 다시 매긴다."""
    msgs = list(dialog["messages"])
    ids = {m["id"] for m in msgs}
    renamed = {}
    for m in more.get("messages") or []:
        new_id = m["id"] if m["id"] not in ids else f"msg_{len(msgs) + 1}"
        renamed[m["id"]] = new_id
        msgs.append({**m, "id": new_id})
        ids.add(new_id)
    for m in msgs[len(dialog["messages"]):]:
        for k in ("reply_to", "user_reply_to"):
            if m.get(k) in renamed and m.get(k) not in {x["id"] for x in dialog["messages"]}:
                m[k] = renamed[m[k]]
    out = {**dialog, "messages": msgs}
    for k in ("intended_points", "stages", "outcome"):
        if more.get(k):
            out[k] = more[k]
    return out


def too_short(order: dict, dialog: dict) -> bool:
    return len(dialog.get("messages") or []) < order["n_messages"] - 15


REPLY_REACTIONS = {"동의", "반대", "확인"}


FOLLOW = {"동의", "확인"}  # 반대는 따라가지 않음 ("ㄴㄴ"에 "ㅇㅋ"를 원래 안에 붙이면 뜻이 뒤집힘)
CONTENT_LIKE = {"질문", "요청", "제안", "의견", "정보", "할 일"}  # Gemini가 가끔 reaction에 넣는 포인트 유형


def tidy(order: dict, dialog: dict) -> dict:
    """생성 결과를 라벨 전에 정리한다 (라벨이 틀리지 않는 범위에서만).
    - reaction에 질문·요청 같은 포인트 유형을 넣었으면 '내용 있음'으로
    - 내용 있음, 잡담은 reply_to를 비움 (reply_to는 동의·반대·확인일 때만)
    - 반응이 다른 반응을 가리키면(ㅇㅋ → ㅇㅋ) 따라가서 원래 내용 메시지로 바꿈. 답장 기능을 안 쓴 경우만
      (생성 LLM이 짐작한 대상이라서. 답장으로 반응 메시지를 직접 고른 건 실제 입력 그대로 둠).
      반대 메시지는 따라가지 않음 (거기에 단 반응은 뜻이 뒤집히고, 생성 LLM이 내용 있는 반대를 반대로 붙인 경우가 많음).
      따라간 끝이 잡담이면 그 반응도 잡담 ("고생하셨습니다" → "ㅇㅋ")
    - 다른 반응이 달린 반대 메시지는 내용 있음으로 (이유가 있는 반대라서 남들이 거기에 반응함.
      생성 LLM이 "~해서 안 될 듯" 같은 이유 있는 반대를 반대로 붙이는 경우가 많음)
    - 할 일을 맡는 동의·확인("넵 제가 할게요")은 내용 있음으로 (TAKES_TASK. 다시 생성해도 같은 실수가 반복돼서 고쳐 씀)
    - 이유가 붙은 반대("ㄴㄴ 일정이 너무 빠듯해요")는 내용 있음으로 (REASON에 걸리는 말. 이유 없이 거절만 하면 반대)
    - 답장(user_reply_to)이 주문서 비율보다 많으면 넘는 만큼 user_reply_to만 지움.
      reply_to(정답 대상)는 그대로라 '답장 기능을 안 쓴 메시지'가 될 뿐 라벨은 맞음
      (답장 줄이기를 먼저 해야 지운 답장의 대상도 아래 반응 따라가기에 들어감)
    """
    msgs = [dict(m) for m in dialog.get("messages") or []]
    for m in msgs:
        if m.get("reaction") in CONTENT_LIKE:
            m["reaction"] = "내용 있음"
        if m.get("reaction") not in REPLY_REACTIONS:
            m["reply_to"] = None
    for m in msgs:
        if m.get("reaction") in ("동의", "확인") and TAKES_TASK.search(m.get("text") or ""):
            m["reaction"], m["reply_to"] = "내용 있음", None
    reacted_to = {m.get("reply_to") for m in msgs if m.get("reaction") in REPLY_REACTIONS}
    for m in msgs:
        if m.get("reaction") == "반대" and (m.get("id") in reacted_to or REASON.search(m.get("text") or "")):
            m["reaction"], m["reply_to"] = "내용 있음", None
    replied = [i for i, m in enumerate(msgs) if m.get("user_reply_to")]
    limit = round(len(msgs) * order.get("reply_ratio", 30) / 100)
    if len(replied) > limit:
        for i in random.Random(order["id"]).sample(replied, len(replied) - limit):
            msgs[i]["user_reply_to"] = None
    by_id = {m.get("id"): m for m in msgs}
    for m in msgs:
        if m.get("reaction") not in REPLY_REACTIONS or m.get("user_reply_to"):
            continue
        target, seen = by_id.get(m.get("reply_to")), {m.get("id")}
        while target is not None and target.get("reaction") in FOLLOW and target.get("id") not in seen:
            seen.add(target.get("id"))
            m["reply_to"] = target.get("reply_to")
            target = by_id.get(m["reply_to"])
        if target is not None and target.get("reaction") == "잡담":
            m["reaction"], m["reply_to"] = "잡담", None
    return {**dialog, "messages": msgs}


def stats(dialog: dict) -> dict:
    """대화별 반응 개수 (검수할 때 한눈에 보기용)."""
    msgs = dialog.get("messages") or []
    replies = [m for m in msgs if m.get("reaction") in REPLY_REACTIONS]
    return {
        **{r: sum(1 for m in replies if m["reaction"] == r) for r in ("동의", "반대", "확인")},
        "답장": sum(1 for m in msgs if m.get("user_reply_to")),
        "대상 없음": sum(1 for m in replies if m.get("reply_to") is None),
    }


def check(order: dict, dialog: dict) -> list[str]:
    """형식 검사. 문제 목록 (비면 통과)."""
    problems = []
    msgs = dialog.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return ["messages 없음"]
    ids = [m.get("id") for m in msgs]
    if len(set(ids)) != len(ids):
        problems.append("메시지 ID 중복")
    members = {m["id"] for m in order["members"]}
    names = {m["id"]: m.get("name") for m in order["members"]}
    reactions = {"내용 있음", "동의", "반대", "확인", "잡담"}
    seen: set = set()  # 지금 메시지보다 앞에 있는 메시지 ID
    for m in msgs:
        if m.get("speaker") not in members:
            problems.append(f"{m.get('id')}: 팀원 아닌 speaker {m.get('speaker')}")
        if m.get("reaction") not in reactions:
            problems.append(f"{m.get('id')}: reaction 값 {m.get('reaction')}")
        for k in ("reply_to", "user_reply_to"):
            if m.get(k) is not None and m.get(k) not in seen:
                where = "뒤에 있는" if m.get(k) in ids else "없는"
                problems.append(f"{m.get('id')}: {k}가 {where} 메시지 {m.get(k)}")
        if m.get("reaction") in REPLY_REACTIONS and m.get("user_reply_to") and m.get("reply_to") != m["user_reply_to"]:
            problems.append(f"{m.get('id')}: 답장({m['user_reply_to']})인데 reply_to가 {m.get('reply_to')}")
        copied = [e for e in EXAMPLES if e in (m.get("text") or "")]
        if copied:
            problems.append(f"{m.get('id')}: 프롬프트 예시 문장을 그대로 씀 ({copied[0]})")
        if m.get("reaction") in ("동의", "확인") and TAKES_TASK.search(m.get("text") or ""):
            problems.append(f"{m.get('id')}: {m['reaction']}인데 할 일을 맡는 말 (내용 있음이어야 함)")
        own = names.get(m.get("speaker"))
        if m.get("name") and own and m["name"] != own:
            problems.append(f"{m.get('id')}: name {m['name']}이 speaker {m.get('speaker')}({own})와 다름")
        if own and f"{own}님" in (m.get("text") or ""):
            problems.append(f"{m.get('id')}: {own}이(가) 자기 이름을 {own}님으로 부름")
        seen.add(m.get("id"))
    problems += check_vote(order, dialog, seen)
    s = stats(dialog)
    n_reply = s["동의"] + s["반대"] + s["확인"]
    if n_reply >= 5 and s["대상 없음"] > n_reply * 0.3:
        problems.append(f"대상 없음이 너무 많음 ({s['대상 없음']}/{n_reply}, reply_to를 비운 반응이 30% 넘음)")
    if too_short(order, dialog) or len(msgs) > order["n_messages"] + 15:
        problems.append(f"메시지 수 {len(msgs)} (주문 {order['n_messages']})")
    return problems


def check_vote(order: dict, dialog: dict, ids: set) -> list[str]:
    """투표가 주문된 대화: vote 형식, 메시지 ID, 결과 선택지, 표 수."""
    if not order.get("vote"):
        return ["주문에 없는 vote"] if dialog.get("vote") else []
    v = dialog.get("vote")
    if not isinstance(v, dict) or len(v.get("options") or []) < 2:
        return ["vote 없음 또는 선택지 2개 미만"]
    problems = []
    for k in ("opened_after", "closed_after"):
        if v.get(k) is not None and v[k] not in ids:
            problems.append(f"vote {k}가 없는 메시지 {v[k]}")
    if v.get("opened_after") is None:
        problems.append("vote opened_after 없음")
    result = v.get("result")
    if result is not None:
        if set(result) - set(v["options"]):
            problems.append(f"vote 결과에 선택지 밖 항목 {sorted(set(result) - set(v['options']))}")
        if sum(result.values()) > len(order["members"]):
            problems.append(f"vote 표 수 {sum(result.values())}가 팀원 수보다 많음")
    return problems


def vote_result(dialog: dict) -> dict | None:
    """마감된 투표 결과 (결론에 넣는 값). 안 끝났으면 None."""
    v = dialog.get("vote") or {}
    return v.get("result") if v.get("closed_after") and v.get("result") else None


def ending_mismatch(dialog: dict, conclusion_raw: str | None) -> str | None:
    """생성할 때 의도한 결정과 결론 결과가 어긋나면 설명 (사람이 보고 버릴지 정함)."""
    try:
        got = (json.loads(conclusion_raw or "null") or {}).get("decision")
    except (json.JSONDecodeError, AttributeError):
        return None
    want = (dialog.get("outcome") or {}).get("decision")
    if bool(got) == bool(want):
        return None
    text = lambda d: d.get("text") if isinstance(d, dict) else d
    return f"의도한 결정 {text(want) or '없음'} / 결론 {text(got) or '없음'}"


def parse(raw: str) -> dict:
    return json.loads(raw)
