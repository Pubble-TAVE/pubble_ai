"""관계 판단 평가: 시험지의 정답 묶음과 얼마나 같은지 두 가지 방법으로 센다.

python -m scripts.eval_relate <대화 폴더> --model rule              글자 겹침 규칙 (API 안 부름)
python -m scripts.eval_relate <대화 폴더> --model claude --limit 3   서비스와 같은 관계 판단, 대화 3개만
python -m scripts.eval_relate <대화 폴더> --model claude             전체
python -m scripts.eval_relate <대화 폴더> --model claude --rescore   저장된 결과로 채점만 다시 (API 안 부름)
python -m scripts.eval_relate <학습 폴더> --model claude --sample 10 --guide scripts/relate_guides/split.txt
    프롬프트 후보 시험. 시험지가 아니라 학습 데이터에서 무작위로 뽑은 대화로 한다 (번호가 같으면 늘 같은 대화)

방법 1. 완전 일치: 정답 묶음과 포인트가 모두 같은 묶음의 비율 (하나만 달라도 틀림)
방법 2. 짝 점수: 포인트를 둘씩 짝지어 같은 묶음인지 맞혔는지 (부분 점수)
  정밀도 = 같이 묶은 짝 중 정답도 같은 묶음인 비율 (낮으면 아무거나 묶음)
  재현율 = 정답에서 같은 묶음인 짝 중 같이 묶은 비율 (낮으면 나눠 놓음)
편 맞힘: 같은 묶음으로 맞힌 짝 중 같은 편인지 반대편인지도 맞힌 비율

서비스처럼 메시지 순서대로 넣는다. 구조화 결과는 시험지 정답을 쓰므로 관계 판단만의 점수다.
정답 묶음에 없는 포인트(안건과 관계없는 것, 나중에 채운 것)는 넣기는 하지만 채점에서는 뺀다.
"""
import argparse
import asyncio
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

from app.schemas.board import ClusterIn, ClusterPointIn
from app.schemas.relate import RelatePoint, RelateResult
from app.services.process import _merge_clusters
from app.services.relate import CLAIM_TYPES, Relater

Grouping = dict[str, tuple[str, str]]  # 포인트 ID → (묶음 ID, 같음/반대)


def load(folder: Path) -> list[dict]:
    """대화마다 메시지별 포인트(순서대로)와 정답 묶음."""
    out = []
    for f in sorted(folder.glob("*dlg_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if not d.get("labels"):
            continue
        names = {m["id"]: m["name"] for m in d["order"]["members"]}
        steps = []
        for s in d["labels"]["structure"].values():
            if s["points"]:
                steps.append((s["points"][0]["msg_index"], [
                    RelatePoint(id=p["id"], text=p["text"], type=p["type"], stance=p["stance"],
                                speaker=names.get(p["speaker"], p["speaker"])) for p in s["points"]]))
        steps.sort(key=lambda x: x[0])
        gold = {p["id"]: (c["id"], p["relation"]) for c in d["labels"]["clusters"]["clusters"] for p in c["points"]}
        out.append({"dialog": f.stem, "steps": [pts for _, pts in steps], "gold": gold})
    return out


# ---------------------------------------------------------------- 묶기

class RuleRelater:
    """비교용 규칙: 글자 두 개씩 겹치는 비율이 가장 높은 묶음에 넣고, 기준보다 낮으면 새 묶음."""

    def __init__(self, threshold: float = 0.4):
        self.threshold = threshold

    async def relate(self, new_points, clusters, points) -> RelateResult:
        by_id = {p.id: p for p in [*points, *new_points]}
        now = {c.id: c.model_copy(deep=True) for c in clusters}
        changed = {}
        for p in (x for x in new_points if x.type in CLAIM_TYPES):
            score, cid = max(((overlap(p.text, by_id[q.id].text), c.id) for c in now.values() for q in c.points),
                             default=(0.0, ""))
            if score < self.threshold:
                cid = f"c{len(now) + 1}"
                now[cid] = ClusterIn(id=cid, points=[])
            base = next((by_id[q.id].stance for q in now[cid].points if q.relation == "같음"), None)
            opposite = base is not None and (p.stance == "반대") != (base == "반대")
            now[cid].points.append(ClusterPointIn(id=p.id, relation="반대" if opposite else "같음"))
            changed[cid] = now[cid]
        return RelateResult(clusters=list(changed.values()))


def overlap(a: str, b: str) -> float:
    pa, pb = ({t[i:i + 2] for i in range(len(t) - 1)} or {t} for t in (a, b))
    return len(pa & pb) / len(pa | pb)


async def run_dialog(relater, item: dict) -> dict:
    """한 대화를 메시지 순서대로 묶는다. 실패한 메시지의 포인트는 혼자로 둔다 (서비스와 같음)."""
    clusters, seen, failed = [], [], 0
    for new in item["steps"]:
        res = await relater.relate(new, clusters, seen)
        failed += res.status == "failed"
        clusters = _merge_clusters(clusters, res.clusters)
        seen.extend(new)
    pred = {p.id: [c.id, p.relation] for c in clusters for p in c.points}
    return {"dialog": item["dialog"], "pred": pred, "failed": failed}


# ---------------------------------------------------------------- 채점

def score(items: list[dict], preds: dict[str, Grouping]) -> dict:
    n = Counter()
    for item in items:
        gold = item["gold"]
        raw = preds[item["dialog"]]
        pred = {pid: tuple(raw[pid]) if pid in raw else (f"alone:{pid}", "같음") for pid in gold}
        gold_sets, pred_sets = members(gold), {frozenset(s) for s in members(pred).values()}
        for s in gold_sets.values():
            kind = "여럿" if len(s) > 1 else "혼자"
            n[f"묶음 {kind}"] += 1
            n[f"완전 일치 {kind}"] += frozenset(s) in pred_sets
        for a, b in combinations(gold, 2):
            g, p = gold[a][0] == gold[b][0], pred[a][0] == pred[b][0]
            n["정답 짝"] += g
            n["묶은 짝"] += p
            n["맞은 짝"] += g and p
            if g and p:
                n["편 맞음"] += (gold[a][1] == gold[b][1]) == (pred[a][1] == pred[b][1])
    return dict(n)


def members(grouping: Grouping) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for pid, (cid, _) in grouping.items():
        out.setdefault(cid, set()).add(pid)
    return out


def report(n: dict, model: str, dialogs: int, failed: int) -> str:
    def rate(a: str, b: str) -> str:
        return f"{n.get(a, 0) / n[b]:.1%} ({n.get(a, 0)}/{n[b]})" if n.get(b) else "없음"

    p, r = (n.get("맞은 짝", 0) / n[k] if n.get(k) else 0.0 for k in ("묶은 짝", "정답 짝"))
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return "\n".join([
        f"관계 판단 평가: {model}, 대화 {dialogs}개, 판단 실패 {failed}번",
        f"방법 1. 완전 일치 (포인트 2개 이상인 묶음): {rate('완전 일치 여럿', '묶음 여럿')}",
        f"   참고: 혼자인 묶음은 {rate('완전 일치 혼자', '묶음 혼자')}",
        f"방법 2. 짝 점수: 정밀도 {rate('맞은 짝', '묶은 짝')}, 재현율 {rate('맞은 짝', '정답 짝')}, F1 {f1:.3f}",
        f"편 맞힘 (맞은 짝 중): {rate('편 맞음', '맞은 짝')}",
    ])


# ---------------------------------------------------------------- 실행

async def predict(items: list[dict], model: str, parallel: int, guide: Path | None = None) -> list[dict]:
    if model == "rule":
        relater = RuleRelater()
    else:
        from app.config import Settings, build_clients
        from app.services import relate as relate_module
        if guide:
            relate_module.GUIDE = guide.read_text(encoding="utf-8")
        relater = Relater(build_clients(Settings())[2])
    sem, done = asyncio.Semaphore(parallel), 0

    async def one(item):
        nonlocal done
        async with sem:
            res = await run_dialog(relater, item)
        done += 1
        print(f"\r{done}/{len(items)}", end="", flush=True)
        return res

    rows = await asyncio.gather(*map(one, items))
    print()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--model", choices=["rule", "claude"], default="rule")
    ap.add_argument("--limit", type=int, help="앞에서 대화 몇 개만")
    ap.add_argument("--sample", type=int, help="무작위로 대화 몇 개만 (프롬프트 시험용)")
    ap.add_argument("--guide", type=Path, help="관계 판단 기준을 이 파일로 바꿔서 시험")
    ap.add_argument("--parallel", type=int, default=6, help="동시에 돌릴 대화 수")
    ap.add_argument("--rescore", action="store_true", help="저장된 결과로 채점만")
    a = ap.parse_args()

    items = load(a.folder)[: a.limit]
    if a.sample:
        items = random.Random(42).sample(items, a.sample)
    name = "_".join([a.model, *([str(a.limit)] if a.limit else []), *([f"s{a.sample}"] if a.sample else []),
                     *([a.guide.stem] if a.guide else [])])
    out = a.folder / "eval_relate"
    saved = out / f"pred_{name}.json"
    if a.rescore:
        rows = json.loads(saved.read_text(encoding="utf-8"))
    else:
        rows = asyncio.run(predict(items, a.model, a.parallel, a.guide))
        out.mkdir(exist_ok=True)
        saved.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report(score(items, {r["dialog"]: r["pred"] for r in rows}), name, len(items), sum(r["failed"] for r in rows))
    (out / f"report_{name}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
