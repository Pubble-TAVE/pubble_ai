"""대화 → 선생 라벨 (Claude): 구조화, 묶음, 시점별 상황 요약.

- 구조화 입력은 서버와 같은 프롬프트(app/services/prompts.py) → (user 프롬프트, 선생 답) = 학습 쌍
- open_items(답이 아직 없는 질문·요청)는 앞 메시지의 라벨에서 계산해서 넘긴다
- 상황 요약은 25, 50, 75, 100% 시점에 현황판을 코드(app/services/board.py)로 계산하고 그걸 입력으로
"""
import json
import re
from datetime import datetime

from app.schemas.board import BoardResponse
from app.schemas.common import Member, Message
from app.schemas.write import OpenItem
from app.services import board as board_rules
from app.services import prompts
from app.services.dates import resolve_due
from app.services.teacher_guides import teacher_system
from pipeline.clients import UsageLog
from pipeline.generate import vote_result

TYPES = {"제안", "의견", "질문", "요청", "정보", "할 일"}
STANCES = {"찬성", "반대", "조건부", "없음"}
CHECKPOINTS = (0.25, 0.5, 0.75, 1.0)

CLUSTER_SYSTEM = prompts.SYSTEM + """

[cluster 작성 기준]
- 같은 말(다른 표현 포함)을 한 포인트끼리 묶는다. 묶음마다 기준이 되는 안이 있고, 각 포인트는 그 안에 같음 / 반대.
  예: "놓친 내용 요약 빼기"(찬성)와 "놓친 내용 요약 빼기"(반대)는 같은 묶음, 관계는 같음 / 반대.
- 조건부는 같음으로 묶는다 (반대가 아님).
- 다른 안을 내면 반대가 아니라 새 묶음. 반대는 그 안 자체를 안 된다고 할 때만.
  예: "수요일 2시"가 있을 때 "3시는 어때요?"는 새 묶음(3시), "2시는 안 돼요"는 2시 묶음에 반대.
  "2시는 안 되고 3시 어때요?"처럼 둘 다 있으면 2시 묶음에 반대 + 3시 새 묶음.
  (반대로 묶으면 선택지가 하나로 줄어 투표 제안이 안 뜬다. relate.py 기준과 같음, 12-17)
- 한 사람이 한 메시지에 나열한 할 일, 계획 목록(서로 골라야 하는 안이 아니라 같이 하자는 것)은 한 묶음.
  예: "1. 가이드라인 재정립 / 2. 전수조사 / 3. 재배정 ..."은 한 묶음, option은 "라벨 오류 대응 방안". 각각을 따로 안으로 나누지 않는다.
  다른 사람이 그중 하나에만 찬성, 반대하면 그 묶음에 같음, 반대로 넣는다.
- 같은 안에 찬성하는 의견은 이유나 표현이 달라도 그 안의 묶음에 같음으로 넣는다.
  예: "B안 선택", "B안이 더 깔끔함", "B안 가독성이 유입에 도움"은 한 묶음. "4B 모델 유지"와 "큰 쪽으로 가기"도 한 묶음.
- 먼저 대화에 나온 안을 정리한다. 같은 안을 다르게 부른 이름(약칭, 번호, "큰 쪽", "1번")은 하나의 안이다.
  묶음마다 option에 그 안 이름을 쓰고, 그 안에 대한 포인트만 넣는다.
- 주제(target)가 다른 포인트는 비슷한 단어가 있어도 묶지 않는다. 정보는 같은 사실을 말할 때만 묶는다.
- 묶기 전에 target이 같거나 비슷한 포인트끼리 먼저 비교한다. 혼자인 포인트는 정말 다른 안이나 다른 사실일 때만 자기 묶음 하나로 둔다.
- 안건과 관계없는 포인트는 off_topic.
- 질문, 요청, 할 일은 묶지 않는다 (입력에 없음).
- 같은 일의 진행 상황이 바뀐 정보("보고서 마무리 중" → "보고서 다 됐음")는 같은 묶음에 넣지 않는다. 각자 따로 둔다 (같음으로 묶으면 옛 상태가 대표로 보임).
출력 형식: {"clusters": [{"id": "c1", "option": "안 이름", "points": [{"id": "msg_3-2", "relation": "같음"}]}], "off_topic": ["msg_9-1"]}"""


def to_messages(dialog: dict) -> list[Message]:
    return [
        Message(id=m["id"], member_id=m["speaker"], sent_at=datetime.fromisoformat(m["time"]), text=m["text"],
                anonymous=bool(m.get("anonymous")), user_reply_to=m.get("user_reply_to"))
        for m in dialog["messages"]
    ]


def fix_point(p: dict) -> dict:
    """선생이 자주 하는 형식 실수를 고친다 (12-15 검수).
    - evidence에 포인트 ID(msg_7-3)를 쓰면 메시지 ID(msg_7)로
    - stance 반대인데 text 끝에 "반대"를 붙이면("A안 반대") 떼기 (그대로 두면 반대의 반대로 읽힘)
    """
    if not isinstance(p, dict):
        return p
    p = dict(p)
    if isinstance(p.get("evidence"), list):
        p["evidence"] = list(dict.fromkeys(re.sub(r"^(msg_\d+)-\d+$", r"\1", e) if isinstance(e, str) else e
                                           for e in p["evidence"]))
    text = p.get("text")
    if p.get("stance") == "반대" and isinstance(text, str):
        stripped = re.sub(r"\s*(에\s*)?반대(함|합니다)?$", "", text).strip()
        if stripped and stripped != text:
            p["text"] = stripped
    return p


def check_points(points, valid_ids: set[str], open_ids: set[str], member_ids: set[str] | None = None) -> list[str]:
    """선생 라벨 형식 검사 (스키마 카드 '거르기 기준')."""
    if not isinstance(points, list):
        return ["points가 목록이 아님"]
    problems = []
    for p in points:
        if p.get("type") not in TYPES or p.get("stance") not in STANCES:
            problems.append(f"정해진 값 밖: {p.get('type')}, {p.get('stance')}")
        if not p.get("evidence") or any(e not in valid_ids for e in p["evidence"]):
            problems.append(f"근거 ID 문제: {p.get('evidence')}")
        if p.get("type") == "할 일" and not p.get("owner"):
            problems.append("할 일인데 owner 없음")
        elif p.get("owner") and member_ids is not None and p["owner"] not in member_ids:
            problems.append(f"owner가 팀원 ID 하나가 아님: {p['owner']}")
        if p.get("answer_to") is not None and p["answer_to"] not in open_ids:
            problems.append(f"answer_to가 목록에 없음: {p['answer_to']}")
    return problems


async def label_dialog(order: dict, dialog: dict, claude, log: UsageLog, recent_n: int = 5, cluster_claude=None) -> dict:
    members = [Member(id=m["id"], name=m["name"]) for m in order["members"]]
    names = {m.id: m.name for m in members}
    msgs = to_messages(dialog)
    by_id = {m.id: m for m in msgs}
    reaction_of = {m["id"]: m for m in dialog["messages"]}

    structure: dict[str, dict] = {}
    all_points: list[dict] = []  # 코드가 ID를 붙인 포인트 (speaker 포함)
    open_items: dict[str, OpenItem] = {}

    # 1. 구조화 (메시지 순서대로. open_items가 앞 라벨에 의존)
    system = teacher_system(prompts.SYSTEM, "structure")
    for i, m in enumerate(msgs):
        if reaction_of[m.id].get("reaction") != "내용 있음":
            continue
        recent = msgs[max(0, i - recent_n):i]
        if m.user_reply_to and m.user_reply_to not in {r.id for r in recent} and m.user_reply_to in by_id:
            recent = [by_id[m.user_reply_to], *recent]
        user = prompts.structure(order["agenda"], order["form"], members, m, recent, list(open_items.values()),
                                 m.sent_at.date())
        raw = await claude.call("structure", system, user, log)
        entry = {"user": user, "raw": raw, "points": [], "problems": []}
        try:
            pts = [fix_point(p) for p in json.loads(raw)["points"]]
            # 이 메시지가 근거에 없는 포인트는 앞 메시지 내용을 잘못 붙인 것 (12-15: 링크 묻는 한 줄에 앞 내용 10개) → 뺌
            entry["dropped"] = [p for p in pts if isinstance(p, dict) and m.id not in (p.get("evidence") or [])]
            pts = [p for p in pts if not (isinstance(p, dict) and m.id not in (p.get("evidence") or []))]
            ok_ids = {r.id for r in [*recent, m]} | {k.rsplit("-", 1)[0] for k in open_items}  # 답한 질문·요청 메시지도 근거로 허용
            entry["problems"] = check_points(pts, ok_ids, set(open_items), set(names))
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            pts, entry["problems"] = [], [f"JSON 문제: {e}"]
        if not entry["problems"]:
            for k, p in enumerate(pts, 1):
                pid = f"{m.id}-{k}"
                due = resolve_due(p.get("due_text"), m.sent_at.date()) if p.get("type") == "할 일" else None
                point = {**p, "id": pid, "speaker": m.member_id, "anonymous": m.anonymous,
                         "due": (due.isoformat() if due else p.get("due")), "msg_index": i}
                entry["points"].append(point)
                all_points.append(point)
                if p.get("answer_to") in open_items:
                    open_items.pop(p["answer_to"])
                if p["type"] in ("질문", "요청"):
                    open_items[pid] = OpenItem(id=pid, text=p["text"], speaker=names.get(m.member_id, "익명"))
        structure[m.id] = entry

    # 2. 묶음 (대화 끝 기준, 주장 포인트만)
    claims = [p for p in all_points if p["type"] in ("제안", "의견", "정보")]
    lines = "\n".join(
        f"- {p['id']}: {p['text']} (stance {p['stance']}, target {p.get('target')}, "
        f"{'익명' if p['anonymous'] else names.get(p['speaker'])})" for p in claims
    ) or "(없음)"
    cluster_user = f"[task] cluster\n안건: {order['agenda']}\n포인트:\n{lines}\n\n같은 말끼리 묶는다."
    clusters = await cluster_points(claims, cluster_user, cluster_claude or claude, log)

    # 3. 시점별 상황 요약 (현황판은 코드로 계산)
    summaries = []
    sys_summary = teacher_system(prompts.SYSTEM, "summary")
    for frac in CHECKPOINTS:
        cut = max(0, round(len(msgs) * frac) - 1)
        board = compute_board_at(cut, all_points, clusters, dialog, names)
        user = prompts.summary(order["agenda"], board)
        raw = await claude.call("summary", sys_summary, user, log)
        summaries.append({"at": frac, "until": msgs[cut].id, "board": board.model_dump(mode="json"),
                          "user": user, "raw": raw})

    # 4. 결론 (서비스에서도 항상 Claude로 부르는 단계. 대화 끝 현황판 기준으로 비용, 결과 확인용)
    ev_ids = _evidence_ids(board.model_dump(mode="json"))
    ev_msgs = [m for m in msgs if m.id in ev_ids]
    conclusion_user = prompts.conclusion(order["agenda"], members, board, ev_msgs, msgs[-1].sent_at.date(), [],
                                         vote_result(dialog))
    conclusion_raw = await claude.call("conclusion", teacher_system(prompts.SYSTEM, "conclusion"), conclusion_user, log)

    return {"structure": structure, "clusters": clusters, "cluster_user": cluster_user, "summaries": summaries,
            "conclusion": {"user": conclusion_user, "raw": conclusion_raw}}


async def cluster_points(claims: list[dict], cluster_user: str, claude, log: UsageLog) -> dict:
    """묶음 (Haiku는 같은 일을 시켜도 매번 다르게 묶어서, 이 단계만 더 좋은 모델을 쓸 수 있게 따로 뺌, 12-15)."""
    clusters_raw = '{"clusters": []}'
    for _ in range(2 if claims else 0):  # JSON이 깨지면 한 번 더 (깨진 채로 두면 묶음이 통째로 비어 현황판이 틀어짐)
        clusters_raw = await claude.call("cluster", CLUSTER_SYSTEM, cluster_user, log)
        clusters = check_clusters(clusters_raw, {p["id"] for p in claims})
        if not any(x.startswith("JSON 문제") for x in clusters["problems"]):
            break
    clusters = check_clusters(clusters_raw, {p["id"] for p in claims})
    # 빠뜨린 포인트는 다시 묻지 않고 혼자 묶음으로 (다시 물으면 억지로 비슷한 묶음에 넣어서 오류가 늘었음, 12-16 5개 시험)
    still = missing_points(clusters, claims)
    for pid in still:  # 그래도 빠지면 혼자 묶음으로 (현황판에서 사라지는 것보다 나음)
        clusters["clusters"].append({"id": f"m_{pid}", "points": [{"id": pid, "relation": "같음"}]})
    clusters["missing"] = still
    clusters["raw"] = clusters_raw
    clusters["suspicious"] = suspicious_clusters(clusters, claims)
    clusters["sign_conflicts"] = sign_conflicts(clusters, claims)
    return clusters


def missing_points(clusters: dict, claims: list[dict]) -> list[str]:
    """묶음에도 off_topic에도 없는 포인트 ID."""
    placed = {x["id"] for c in clusters.get("clusters", []) for x in c["points"]} | set(clusters.get("off_topic") or [])
    return [p["id"] for p in claims if p["id"] not in placed]


def sign_conflicts(clusters: dict, claims: list[dict]) -> list[str]:
    """사람이 볼 포인트: 입장과 묶음 관계의 방향이 다름 (찬성인데 반대, 반대인데 같음).
    글이 "빼기"처럼 뒤집힌 말이면 맞을 수도 있어서 고치지 않고 표시만 한다 (12-16: 30개 중 6개가 확실한 오류)."""
    stance = {p["id"]: p["stance"] for p in claims}
    return [x["id"] for c in clusters.get("clusters", []) for x in c["points"]
            if (stance.get(x["id"]), x["relation"]) in (("찬성", "반대"), ("반대", "같음"))]


def suspicious_clusters(clusters: dict, claims: list[dict]) -> list[str]:
    """사람이 볼 묶음: 같음으로 묶인 포인트끼리 text가 다른데 입장이 찬성/반대로 갈림
    (예: "필터링 빼기" 찬성과 "필터링 유지" 찬성이 둘 다 같음 → 한쪽은 반대여야 함. 반대로 같은 text에 찬반이 갈리는 건 정상)."""
    by_id = {p["id"]: p for p in claims}
    out = []
    for c in clusters.get("clusters", []):
        same = [by_id[x["id"]] for x in c["points"] if x["relation"] == "같음" and x["id"] in by_id]
        texts = {p["text"] for p in same}
        stances = {p["stance"] for p in same}
        if len(texts) > 1 and {"찬성", "반대"} <= stances:
            out.append(c["id"])
    return out


def _evidence_ids(obj) -> set[str]:
    """현황판 JSON 안의 evidence ID를 모두 모은다."""
    if isinstance(obj, dict):
        out = set(obj.get("evidence") or []) if isinstance(obj.get("evidence"), list) else set()
        for v in obj.values():
            out |= _evidence_ids(v)
        return out
    if isinstance(obj, list):
        return set().union(*(_evidence_ids(v) for v in obj)) if obj else set()
    return set()


def check_clusters(raw: str, claim_ids: set[str]) -> dict:
    """묶음 라벨 형식 검사. 관계 값이 없거나 이상한 포인트, 없는 포인트 ID는 빼고 problems에 남긴다."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        return {"clusters": [], "off_topic": [], "problems": [f"JSON 문제: {e}"]}
    problems, clean, seen = [], [], set()
    for c in data.get("clusters") or []:
        pts = []
        for x in c.get("points") or []:
            if not isinstance(x, dict) or x.get("id") not in claim_ids:
                problems.append(f"{c.get('id')}: 없는 포인트 {x}")
            elif x.get("relation") not in ("같음", "반대"):
                problems.append(f"{c.get('id')}: relation 값 {x.get('relation')} ({x.get('id')})")
            elif x["id"] in seen:
                problems.append(f"{c.get('id')}: 포인트 중복 {x['id']}")
            else:
                seen.add(x["id"])
                pts.append({"id": x["id"], "relation": x["relation"]})
        if pts:
            clean.append({"id": c.get("id") or f"c{len(clean) + 1}", "points": pts})
    return {"clusters": clean, "off_topic": data.get("off_topic") or [], "problems": problems}


def compute_board_at(cut: int, all_points: list[dict], clusters: dict, dialog: dict, names: dict) -> BoardResponse:
    pts = [p for p in all_points if p["msg_index"] <= cut]
    keep = {p["id"] for p in pts}
    points = [
        board_rules.Point(
            id=p["id"], text=p["text"], type=p["type"], stance=p["stance"], speaker=names.get(p["speaker"], p["speaker"]),
            evidence=tuple(p["evidence"]), anonymous=p["anonymous"], reason=p.get("reason"), target=p.get("target"),
            answer_to=p.get("answer_to"), owner=names.get(p.get("owner"), p.get("owner")), due=p.get("due"),
        )
        for p in pts
    ]
    cl = [
        board_rules.Cluster(c["id"], tuple(board_rules.ClusterPoint(x["id"], x["relation"])
                                           for x in c.get("points", []) if x.get("id") in keep))
        for c in clusters.get("clusters", [])
    ]
    msgs = dialog["messages"][:cut + 1]
    reactions = [
        board_rules.Reaction(id=m["id"], speaker=names.get(m["speaker"], m["speaker"]), reaction=m["reaction"],
                             reply_to=m.get("reply_to"), reply_confidence=1.0, anonymous=bool(m.get("anonymous")))
        for m in msgs if m.get("reaction") in ("동의", "반대", "확인")
    ]
    return BoardResponse.from_domain(board_rules.compute_board(points, [c for c in cl if c.points], reactions))
