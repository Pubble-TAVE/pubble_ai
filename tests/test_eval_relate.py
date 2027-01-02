"""관계 판단 평가: 두 가지 점수, 순서대로 넣기, 실패 처리."""
from app.schemas.board import ClusterIn, ClusterPointIn
from app.schemas.relate import RelatePoint, RelateResult
from scripts.eval_relate import RuleRelater, report, run_dialog, score


def grouping(*groups):
    """("A", "B-") → A는 같음, B는 반대."""
    return {p.rstrip("-"): (f"g{i}", "반대" if p.endswith("-") else "같음") for i, g in enumerate(groups) for p in g}


def scored(gold, pred):
    return score([{"dialog": "d", "gold": gold}], {"d": pred})


def test_moving_one_point_gets_zero_by_exact_match_but_half_by_pairs():
    # 정답 A,B,C / D,E 인데 C가 D,E로 감
    n = scored(grouping("ABC", "DE"), grouping("AB", "CDE"))
    assert (n["묶음 여럿"], n["완전 일치 여럿"]) == (2, 0)
    assert (n["정답 짝"], n["묶은 짝"], n["맞은 짝"]) == (4, 4, 2)  # 맞은 짝: A-B, D-E


def test_perfect_grouping_ignores_cluster_names():
    n = scored(grouping("AB", "C"), {"A": ("c9", "같음"), "B": ("c9", "같음"), "C": ("c1", "같음")})
    assert n["완전 일치 여럿"] == 1 and n["완전 일치 혼자"] == 1 and n["맞은 짝"] == n["정답 짝"] == n["묶은 짝"]


def test_side_is_relative():
    gold = grouping(["A", "B-"])
    assert scored(gold, {"A": ("c", "반대"), "B": ("c", "같음")})["편 맞음"] == 1  # 뒤집혀도 서로 반대편이면 맞음
    assert scored(gold, {"A": ("c", "같음"), "B": ("c", "같음")})["편 맞음"] == 0


def test_points_missing_from_prediction_are_alone_and_extra_points_are_ignored():
    n = scored(grouping("AB"), {"A": ("c1", "같음"), "X": ("c1", "같음")})
    assert n["묶은 짝"] == 0 and n["정답 짝"] == 1
    assert "없음" in report(n, "claude", 1, 0)  # 묶은 짝이 0이어도 나누기 오류 없음


def pt(pid, text="안", stance="찬성", type="제안"):
    return RelatePoint(id=pid, text=text, type=type, stance=stance, speaker="연")


async def test_run_dialog_feeds_messages_in_order_and_survives_failure():
    calls = []

    class Fake:
        async def relate(self, new, clusters, points):
            calls.append(([p.id for p in new], [c.id for c in clusters], [p.id for p in points]))
            if new[0].id == "2":
                return RelateResult(status="failed")
            return RelateResult(clusters=[ClusterIn(id="c1", points=[
                *(clusters[0].points if clusters else []), ClusterPointIn(id=new[0].id, relation="같음")])])

    r = await run_dialog(Fake(), {"dialog": "d", "steps": [[pt("1")], [pt("2")], [pt("3")]]})
    assert calls == [(["1"], [], []), (["2"], ["c1"], ["1"]), (["3"], ["c1"], ["1", "2"])]
    assert r["pred"] == {"1": ["c1", "같음"], "3": ["c1", "같음"]} and r["failed"] == 1


async def test_rule_relater_groups_similar_text_and_marks_opposite():
    r = await run_dialog(RuleRelater(), {"dialog": "d", "steps": [
        [pt("1", "1.7B 모델 선택")], [pt("2", "1.7B 모델 선택", stance="반대"), pt("3", "금요일 배포")],
        [pt("4", "누가 하나요", type="질문")]]})
    assert r["pred"] == {"1": ["c1", "같음"], "2": ["c1", "반대"], "3": ["c2", "같음"]}
