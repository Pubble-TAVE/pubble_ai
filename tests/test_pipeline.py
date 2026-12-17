"""데이터 파이프라인: 주문서, 형식 검사, 라벨 흐름(open_items, 시점별 현황판), 비용 계산."""
import json

from pipeline import generate
from pipeline.clients import Usage, UsageLog
from pipeline.cost import cost_of, report
from pipeline.label import check_clusters, label_dialog
from pipeline.orders import make_orders

ORDER = {
    "id": "dlg_0001", "form": "진행 공유", "kind": "프로젝트/개발", "agenda": "이번 주 진행 상황",
    "members": [{"id": "u1", "name": "지민", "persona": ""}, {"id": "u2", "name": "서연", "persona": ""},
                {"id": "u3", "name": "하준", "persona": ""}],
    "n_messages": 4, "anonymous": False,
}
DIALOG = {"messages": [
    {"id": "msg_1", "speaker": "u1", "time": "2026-11-24T21:00", "text": "디자인 시안 언제 나와요?",
     "reaction": "내용 있음", "reply_to": None, "user_reply_to": None},
    {"id": "msg_2", "speaker": "u2", "time": "2026-11-24T21:05", "text": "제가 금요일까지 올릴게요",
     "reaction": "내용 있음", "reply_to": None, "user_reply_to": "msg_1"},
    {"id": "msg_3", "speaker": "u3", "time": "2026-11-24T21:06", "text": "ㅇㅋ",
     "reaction": "동의", "reply_to": "msg_2", "user_reply_to": None},
    {"id": "msg_4", "speaker": "u1", "time": "2026-11-24T21:07", "text": "ㅋㅋ 배고프다",
     "reaction": "잡담", "reply_to": None, "user_reply_to": None},
]}


class FakeClaude:
    def __init__(self):
        self.users = []

    async def call(self, step, system, user, log):
        self.users.append((step, user))
        log.add(Usage(model="claude-haiku-5-5", step=step, input_tokens=1000, output_tokens=200))
        if step == "structure" and "[msg_1]" in user.split("새 메시지:")[1]:
            return json.dumps({"points": [{"text": "디자인 시안 언제 나오나", "type": "질문", "stance": "없음",
                                           "target": "전원", "evidence": ["msg_1"]}]})
        if step == "structure":
            return json.dumps({"points": [{"text": "디자인 시안 1차", "type": "할 일", "stance": "없음",
                                           "owner": "u2", "due_text": "금요일까지", "answer_to": "msg_1-1",
                                           "evidence": ["msg_2"]}]})
        return json.dumps({"sentences": [{"text": "시안은 서연님이 금요일까지 올려요.", "evidence": ["msg_2-1"]}]})


def test_orders_are_reproducible_and_in_range():
    a, b = make_orders(20, seed=1), make_orders(20, seed=1)
    assert a == b
    for o in a:
        assert 4 <= len(o["members"]) <= 8 and 50 <= o["n_messages"] <= 100
        assert 2 <= len(o["situations"]) <= 4
        assert "주문서" in generate.prompt(o)


def test_generate_check_finds_problems():
    bad = {"messages": [{"id": "msg_1", "speaker": "u9", "reaction": "좋음", "reply_to": "msg_7"}]}
    problems = generate.check(ORDER, bad)
    assert any("speaker" in p for p in problems) and any("reaction" in p for p in problems)
    assert any("reply_to" in p for p in problems)
    assert generate.check(ORDER, DIALOG) == []


async def test_label_flow():
    claude, log = FakeClaude(), UsageLog()
    labels = await label_dialog(ORDER, DIALOG, claude, log)
    s = labels["structure"]
    assert set(s) == {"msg_1", "msg_2"}  # 내용 있음만 구조화
    assert all(not e["problems"] for e in s.values())
    second = [u for step, u in claude.users if step == "structure"][1]
    assert "msg_1-1: 디자인 시안 언제 나오나 (지민)" in second  # 앞 라벨의 질문이 open_items로
    assert "(↩ msg_1에 답장)" in second
    todo = s["msg_2"]["points"][0]
    assert todo["id"] == "msg_2-1" and todo["due"] == "2026-11-27"  # 금요일까지
    last = labels["summaries"][-1]["board"]
    assert last["need_check"] == []  # 답이 달려서 확인 필요에서 빠짐 (현황판 규칙은 PR #4 기준)
    assert [t["owner"] for t in last["todos"]] == ["서연"]
    assert len(labels["summaries"]) == 4


def test_cost():
    u = Usage(model="claude-haiku-5-5", step="structure", input_tokens=1_000_000, output_tokens=1_000_000)
    assert round(cost_of(u), 2) == 0.60
    text = report([u], n_dialogs=1, target=300)
    assert "300개 예상" in text and "Batch" in text


def test_cluster_check_drops_bad_relation():
    raw = json.dumps({"clusters": [{"id": "c1", "points": [{"id": "msg_1-1", "relation": "같음"}, {"id": "msg_2-1"},
                                                        {"id": "msg_9-9", "relation": "같음"}]}]})
    out = check_clusters(raw, {"msg_1-1", "msg_2-1"})
    assert out["clusters"] == [{"id": "c1", "points": [{"id": "msg_1-1", "relation": "같음"}]}]
    assert len(out["problems"]) == 2


def test_continue_short_dialog():
    order = {**make_orders(1)[0], "n_messages": 60}
    assert generate.too_short(order, DIALOG)
    assert "msg_5부터 이어서" in generate.continue_prompt(order, DIALOG)
    more = {"messages": [{"id": "msg_5", "speaker": "u2", "time": "2026-11-24T21:10", "text": "좋아요",
                          "reaction": "동의", "reply_to": "msg_2", "user_reply_to": None},
                         {"id": "msg_2", "speaker": "u3", "time": "2026-11-24T21:11", "text": "ㅇㅋ",
                          "reaction": "잡담", "reply_to": None, "user_reply_to": None}],
            "outcome": {"decision": None, "todos": [], "open_issues": []}}
    merged = generate.merge(DIALOG, more)
    assert [m["id"] for m in merged["messages"]] == ["msg_1", "msg_2", "msg_3", "msg_4", "msg_5", "msg_6"]
    assert merged["messages"][4]["reply_to"] == "msg_2"  # 앞 대화를 가리키는 건 그대로
    assert merged["outcome"] == more["outcome"]


async def test_label_flow_ends_with_conclusion():
    claude, log = FakeClaude(), UsageLog()
    labels = await label_dialog(ORDER, DIALOG, claude, log)
    steps = [step for step, _ in claude.users]
    assert steps[-1] == "conclusion"
    user = claude.users[-1][1]
    assert "[task] conclusion" in user and "[msg_2]" in user  # 할 일 근거 메시지가 들어감
    assert "raw" in labels["conclusion"]


def test_check_reply_must_point_backward_and_match():
    msgs = [{"id": "msg_1", "speaker": "u1", "reaction": "내용 있음", "reply_to": "msg_2", "user_reply_to": None},
            {"id": "msg_2", "speaker": "u2", "reaction": "동의", "reply_to": "msg_1", "user_reply_to": "msg_1"},
            {"id": "msg_3", "speaker": "u2", "reaction": "동의", "reply_to": None, "user_reply_to": "msg_1"}]
    problems = generate.check(ORDER, {"messages": msgs})
    assert any("msg_1: reply_to가 뒤에 있는 메시지 msg_2" in p for p in problems)
    assert any("msg_3: 답장(msg_1)인데 reply_to가 None" in p for p in problems)
    assert not any(p.startswith("msg_2") for p in problems)
    assert generate.stats({"messages": msgs}) == {"동의": 2, "반대": 0, "확인": 0, "답장": 2, "대상 없음": 1}


def test_tidy_fixes_reaction_and_trims_replies():
    order = {"id": "dlg_x", "reply_ratio": 25}
    msgs = [{"id": f"msg_{i}", "reaction": "동의", "reply_to": "msg_0", "user_reply_to": "msg_0"} for i in range(1, 9)]
    msgs[0] = {"id": "msg_1", "reaction": "질문", "reply_to": "msg_0", "user_reply_to": None}
    out = generate.tidy(order, {"messages": msgs})["messages"]
    assert out[0]["reaction"] == "내용 있음" and out[0]["reply_to"] is None
    assert sum(1 for m in out if m["user_reply_to"]) == 2  # 8개 중 25%
    assert all(m["reply_to"] == "msg_0" for m in out[1:])  # 정답 대상은 그대로
    assert generate.tidy(order, {"messages": msgs}) == generate.tidy(order, {"messages": msgs})  # 다시 돌려도 같음


def test_check_flags_too_many_unknown_targets():
    msgs = [{"id": "msg_1", "speaker": "u1", "reaction": "내용 있음", "reply_to": None, "user_reply_to": None}]
    msgs += [{"id": f"msg_{i}", "speaker": "u2", "reaction": "동의", "reply_to": None if i % 2 else "msg_1",
              "user_reply_to": None} for i in range(2, 12)]
    assert any("대상 없음이 너무 많음" in p for p in generate.check(ORDER, {"messages": msgs}))


def test_check_points_owner_must_be_one_member():
    from pipeline.label import check_points
    p = {"text": "PPT 디자인", "type": "할 일", "stance": "없음", "owner": "u1, u3", "evidence": ["msg_1"]}
    assert any("owner가 팀원 ID 하나가 아님" in x for x in check_points([p], {"msg_1"}, set(), {"u1", "u3"}))
    assert check_points([{**p, "owner": "u1"}], {"msg_1"}, set(), {"u1", "u3"}) == []


def test_label_rules_match_reaction_guide_on_addons():
    """동의, 반대에 말이 덧붙은 경우: 데이터 라벨 규칙은 반응 분류 프롬프트(app/services/reaction.py GUIDE)와 같은 기준이어야 평가가 맞음."""
    from pipeline.generate import LABEL_RULES
    for s in ("새 이유나 새 안이 있으면 내용 있음", "앞 말을 반복하면 동의"):  # 예시 문장은 생성 프롬프트에 안 둠 (베낌)
        assert s in LABEL_RULES


def test_tidy_follows_reaction_chains():
    order = {"id": "dlg_x", "reply_ratio": 100}
    r = lambda i, reaction, to, user=None: {"id": f"msg_{i}", "reaction": reaction, "reply_to": to, "user_reply_to": user}
    msgs = [r(1, "내용 있음", None), r(2, "동의", "msg_1"), r(3, "동의", "msg_2"), r(4, "동의", "msg_3"),
            r(5, "반대", "msg_1"), r(6, "동의", "msg_5"),           # "ㄴㄴ"에 "ㅇㅋ" → 그대로
            r(7, "잡담", None), r(8, "확인", "msg_7"),              # "고생하셨어요"에 "고생하셨습니다" → 잡담
            r(9, "동의", "msg_2", user="msg_2")]                   # 답장으로 반응을 직접 고름 → 그대로
    out = {m["id"]: m for m in generate.tidy(order, {"messages": msgs})["messages"]}
    assert out["msg_3"]["reply_to"] == "msg_1" and out["msg_4"]["reply_to"] == "msg_1"
    assert out["msg_6"]["reaction"] == "동의" and out["msg_6"]["reply_to"] == "msg_5"  # 반대는 따라가지 않음
    assert out["msg_8"]["reaction"] == "잡담" and out["msg_8"]["reply_to"] is None
    assert out["msg_9"]["reply_to"] == "msg_2"


def test_check_flags_speaker_calling_self():
    msgs = [{"id": "msg_1", "speaker": "u1", "text": "다은님은 A안이시군요. 지민님은요?", "reaction": "내용 있음",
             "reply_to": None, "user_reply_to": None}]
    assert any("자기 이름을 지민님으로" in p for p in generate.check(ORDER, {"messages": msgs}))


async def test_cluster_retries_broken_json():
    class Broken(FakeClaude):
        n = 0

        async def call(self, step, system, user, log):
            if step == "cluster":
                Broken.n += 1
                if Broken.n == 1:
                    return '{"clusters": [{id: c1}]}'
                return json.dumps({"clusters": [{"id": "c1", "points": [{"id": "msg_2-1", "relation": "같음"}]}]})
            if step == "structure" and "[msg_2]" in user.split("새 메시지:")[1]:
                return json.dumps({"points": [{"text": "시안은 금요일이 좋음", "type": "의견", "stance": "찬성",
                                               "target": "시안", "evidence": ["msg_2"]}]})
            return await super().call(step, system, user, log)

    labels = await label_dialog(ORDER, DIALOG, Broken(), UsageLog())
    assert Broken.n == 2 and labels["clusters"]["problems"] == []
    assert labels["clusters"]["clusters"][0]["points"][0]["id"] == "msg_2-1"


def test_tidy_turns_reacted_objection_into_content():
    order = {"id": "dlg_x", "reply_ratio": 100}
    msgs = [{"id": "msg_1", "reaction": "내용 있음", "reply_to": None, "user_reply_to": None},
            {"id": "msg_2", "reaction": "반대", "reply_to": "msg_1", "user_reply_to": None},   # "개발 범위 너무 늘어날 듯"
            {"id": "msg_3", "reaction": "동의", "reply_to": "msg_2", "user_reply_to": None},
            {"id": "msg_4", "reaction": "반대", "reply_to": "msg_1", "user_reply_to": None}]   # 반응 없는 반대는 그대로
    out = {m["id"]: m for m in generate.tidy(order, {"messages": msgs})["messages"]}
    assert out["msg_2"]["reaction"] == "내용 있음" and out["msg_2"]["reply_to"] is None
    assert out["msg_3"]["reply_to"] == "msg_2"
    assert out["msg_4"]["reaction"] == "반대"


def test_check_flags_copied_prompt_examples():
    msgs = [{"id": "msg_1", "speaker": "u1", "text": "그러게요 양이 많네요", "reaction": "동의", "reply_to": None,
             "user_reply_to": None}]
    assert any("예시 문장을 그대로" in p for p in generate.check(ORDER, {"messages": msgs}))


def test_ending_mismatch():
    dialog = {"outcome": {"decision": None}}
    assert generate.ending_mismatch(dialog, json.dumps({"decision": {"text": "B안으로 결정"}})) == "의도한 결정 없음 / 결론 B안으로 결정"
    assert generate.ending_mismatch(dialog, json.dumps({"decision": None})) is None
    assert generate.ending_mismatch(dialog, "깨진 JSON") is None


def test_vote_orders_and_check():
    orders = make_orders(40, seed=3)
    assert any(o["vote"] for o in orders) and all(not o["vote"] for o in orders if o["form"] != "선택")
    assert "투표: 이 대화에는 투표가 나온다" in generate.prompt(next(o for o in orders if o["vote"]))
    order = {**ORDER, "vote": True}
    ok = {"options": ["A", "B"], "opened_after": "msg_1", "closed_after": "msg_2", "result": {"A": 2, "B": 1}}
    assert generate.check_vote(order, {"vote": ok}, {"msg_1", "msg_2"}) == []
    assert generate.vote_result({"vote": ok}) == {"A": 2, "B": 1}
    bad = {**ok, "closed_after": "msg_9", "result": {"A": 3, "C": 1}}
    problems = generate.check_vote(order, {"vote": bad}, {"msg_1", "msg_2"})
    assert any("없는 메시지 msg_9" in p for p in problems) and any("선택지 밖" in p for p in problems)
    assert any("팀원 수보다" in p for p in problems)
    assert generate.check_vote(order, {}, set()) == ["vote 없음 또는 선택지 2개 미만"]
    assert generate.vote_result({"vote": {**ok, "closed_after": None}}) is None  # 안 끝난 투표


def test_label_rules_match_reaction_guide_on_named_option():
    """어느 안인지 이름을 말한 동의: 데이터 라벨 규칙과 반응 분류 프롬프트가 같은 기준."""
    from app.services.reaction import GUIDE
    for s in ("여러 안 중 어느 안인지 이름을 말하면 짧아도 내용 있음", "앞 메시지에 안이 하나뿐이면 이름을 말해도 동의/반대"):
        assert s in generate.LABEL_RULES and s in GUIDE


def test_label_rules_match_reaction_guide_on_opinion_only():
    """사람을 지목해 의견만 묻는 말: 데이터 라벨 규칙과 반응 분류 프롬프트가 같은 기준 (잡담)."""
    from app.services.reaction import GUIDE
    s = "사람을 지목해도 의견만 구하면 잡담"
    assert s in generate.LABEL_RULES and s in GUIDE


def test_check_flags_agree_that_takes_task():
    msg = lambda r, t: {"id": "msg_1", "speaker": "u1", "text": t, "reaction": r, "reply_to": None, "user_reply_to": None}
    assert any("할 일을 맡는 말" in p for p in generate.check(ORDER, {"messages": [msg("동의", "넵 찾아서 올려둘게요")]}))
    assert not any("할 일을 맡는 말" in p for p in generate.check(ORDER, {"messages": [msg("내용 있음", "넵 찾아서 올려둘게요")]}))
    assert not any("할 일을 맡는 말" in p for p in generate.check(ORDER, {"messages": [msg("동의", "넵 좋아요")]}))


def test_tidy_turns_objection_with_reason_into_content():
    order = {"id": "dlg_x", "reply_ratio": 100}
    msgs = [{"id": "msg_1", "reaction": "내용 있음", "reply_to": None, "user_reply_to": None, "text": "금요일 배포 어때요"},
            {"id": "msg_2", "reaction": "반대", "reply_to": "msg_1", "user_reply_to": None, "text": "ㄴㄴ 일정이 너무 빠듯해요"},
            {"id": "msg_3", "reaction": "반대", "reply_to": "msg_1", "user_reply_to": None, "text": "아니요 그건 안 됩니다 ㅠㅠ"},
            {"id": "msg_4", "reaction": "반대", "reply_to": "msg_1", "user_reply_to": None, "text": "ㄴㄴ 요즘 다들 바빠서 무리예요"},
            {"id": "msg_5", "reaction": "반대", "reply_to": "msg_1", "user_reply_to": None, "text": "반대합니다"}]
    out = {m["id"]: m for m in generate.tidy(order, {"messages": msgs})["messages"]}
    assert out["msg_2"]["reaction"] == "내용 있음" and out["msg_2"]["reply_to"] is None
    assert out["msg_3"]["reaction"] == "반대"  # 이유 없는 거절은 그대로
    assert out["msg_4"]["reaction"] == "내용 있음" and out["msg_5"]["reaction"] == "반대"


def test_vote_split_targets():
    orders = make_orders(300, seed=7)
    voted = [o for o in orders if o["vote"]]
    assert voted and all("vote_split" in o for o in voted) and not any("vote_split" in o for o in orders if not o["vote"])
    for o in voted:
        win, lose = o["vote_split"]
        assert win > lose >= 1 and win + lose <= len(o["members"])
        assert ":".join(map(str, o["vote_split"])) in generate.prompt(o)
    assert generate.vote_text({"vote": False}) == ""


def test_orders_start_keeps_ids_apart():
    assert make_orders(2, seed=1, start=1001)[0]["id"] == "dlg_1001"
    plain = make_orders(3, seed=5)
    assert [{k: v for k, v in o.items() if k != "vote_split"} for o in plain] == \
           [{k: v for k, v in o.items() if k != "vote_split"} for o in make_orders(3, seed=5)]


def test_tidy_turns_task_taking_agree_into_content():
    order = {"id": "dlg_x", "reply_ratio": 100}
    msgs = [{"id": "msg_1", "reaction": "내용 있음", "reply_to": None, "user_reply_to": None, "text": "자료 누가 정리해요?"},
            {"id": "msg_2", "reaction": "동의", "reply_to": "msg_1", "user_reply_to": None, "text": "넵 제가 할게요"}]
    out = generate.tidy(order, {"messages": msgs})["messages"]
    assert out[1]["reaction"] == "내용 있음" and out[1]["reply_to"] is None
    assert not any("할 일을 맡는 말" in p for p in generate.check({**ORDER, "n_messages": 2}, {"messages": [
        {**m, "speaker": "u1"} for m in out]}))


def test_react_label_apply():
    from pipeline import react_label
    dialog = {"messages": [
        {"id": "msg_1", "speaker": "u1", "time": "2026-11-24T21:00", "text": "A안 B안 중에 골라요", "reaction": "내용 있음", "reply_to": None, "user_reply_to": None},
        {"id": "msg_2", "speaker": "u2", "time": "2026-11-24T21:01", "text": "전 A안", "reaction": "동의", "reply_to": "msg_1", "user_reply_to": None},
        {"id": "msg_3", "speaker": "u3", "time": "2026-11-24T21:02", "text": "ㅇㅋ", "reaction": "동의", "reply_to": None, "user_reply_to": "msg_2"}]}
    raw = json.dumps({"labels": [{"id": "msg_1", "reaction": "내용 있음", "reply_to": None},
                                 {"id": "msg_2", "reaction": "내용 있음", "reply_to": "msg_1"},
                                 {"id": "msg_3", "reaction": "동의", "reply_to": "msg_1"}]})
    out, problems = react_label.apply(dialog, raw)
    m = {x["id"]: x for x in out["messages"]}
    assert problems == []
    assert m["msg_2"]["reaction"] == "내용 있음" and m["msg_2"]["reply_to"] is None and m["msg_2"]["gen_reaction"] == "동의"
    assert m["msg_3"]["reply_to"] == "msg_2"  # 답장은 실제 입력이라 그대로
    assert react_label.changed(out) == 1
    _, problems = react_label.apply(dialog, json.dumps({"labels": [{"id": "msg_1", "reaction": "내용 있음"}]}))
    assert problems and react_label.apply(dialog, "깨짐")[1]


def test_fix_point():
    from pipeline.label import fix_point
    p = fix_point({"text": "A안 반대", "stance": "반대", "evidence": ["msg_7-3", "msg_7", "msg_8"]})
    assert p["text"] == "A안" and p["evidence"] == ["msg_7", "msg_8"]
    assert fix_point({"text": "A안 반대", "stance": "찬성", "evidence": []})["text"] == "A안 반대"


def test_test_split_agendas_do_not_overlap():
    from pipeline.orders import AGENDAS, AGENDAS_TEST
    train = {a for v in AGENDAS.values() for a in v}
    assert not train & {a for v in AGENDAS_TEST.values() for a in v}
    assert all(o["agenda"] not in train for o in make_orders(30, seed=1, split="test"))
    assert make_orders(5, seed=1) == make_orders(5, seed=1, split="train")


def test_suspicious_clusters():
    from pipeline.label import suspicious_clusters
    claims = [{"id": "a", "text": "필터링 빼기", "stance": "찬성"}, {"id": "b", "text": "필터링 유지", "stance": "찬성"},
              {"id": "c", "text": "필터링 빼기", "stance": "반대"}, {"id": "d", "text": "필터링 유지", "stance": "반대"}]
    ok = {"clusters": [{"id": "c1", "points": [{"id": "a", "relation": "같음"}, {"id": "c", "relation": "같음"}]}]}
    bad = {"clusters": [{"id": "c2", "points": [{"id": "a", "relation": "같음"}, {"id": "d", "relation": "같음"}]}]}
    assert suspicious_clusters(ok, claims) == [] and suspicious_clusters(bad, claims) == ["c2"]


def test_missing_points():
    from pipeline.label import missing_points
    claims = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert missing_points({"clusters": [{"id": "c1", "points": [{"id": "a", "relation": "같음"}]}], "off_topic": ["b"]}, claims) == ["c"]


def test_sign_conflicts():
    from pipeline.label import sign_conflicts

    claims = [{"id": "a", "stance": "찬성"}, {"id": "b", "stance": "반대"}, {"id": "c", "stance": "반대"}, {"id": "d", "stance": "없음"}]
    cl = {"clusters": [{"id": "c1", "points": [{"id": "a", "relation": "같음"}, {"id": "b", "relation": "같음"},
                                                {"id": "c", "relation": "반대"}, {"id": "d", "relation": "반대"}]}]}
    assert sign_conflicts(cl, claims) == ["b"]


def test_recover_structure():
    """근거에 포인트 ID를 쓴 탈락 메시지는 살리고, JSON이 깨진 건 못 살린다."""
    from scripts.recover_structure import recover

    p = {"text": "피자", "type": "제안", "stance": "찬성", "evidence": ["msg_1", "msg_1-1"]}

    def d(raw):
        return {"order": {"members": [{"id": "u1"}]},
                "dialog": {"messages": [{"id": "msg_1", "speaker": "u1", "time": "2026-12-01T10:00", "text": "피자"}]},
                "labels": {"structure": {"msg_1": {"raw": raw, "points": [], "problems": ["근거 ID 문제"]}}}}

    good = d(json.dumps({"points": [p]}))
    assert recover(good) == ["msg_1"]
    got = good["labels"]["structure"]["msg_1"]
    assert got["problems"] == [] and got["points"][0]["id"] == "msg_1-1" and got["points"][0]["evidence"] == ["msg_1"]
    assert recover(d("{")) is None
