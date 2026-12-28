"""라벨된 대화의 묶음만 다른 모델로 다시 해서 비교한다 (구조화는 그대로, 묶음 단계 1번만 부름).

    python -m scripts.recluster data/raw/trial5b_r1215 --out data/raw/recluster_sonnet --model claude-sonnet-5-5 --effort medium

- 결과: 대화마다 {id}.json (old_clusters, new_clusters), 끝에 비용. API 비용은 묶음 단계뿐
- --max-cost를 넘으면 남은 대화는 건너뜀
"""
import argparse
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from pipeline.clients import ClaudeCaller, UsageLog
from pipeline.cost import cost_of
from pipeline.label import cluster_points

load_dotenv()


async def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    claude = ClaudeCaller(a.model, a.effort, os.getenv("ANTHROPIC_API_KEY"))
    log = UsageLog()
    for f in sorted(Path(a.src).glob("dlg_*.json")):
        spent = sum(cost_of(u) for u in log.rows)
        if spent >= a.max_cost:
            print(f"{f.stem}: 건너뜀 (지금까지 ${spent:.3f}, 한도 ${a.max_cost})")
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        labels = d.get("labels") or {}
        claims = [p for e in labels.get("structure", {}).values() for p in e.get("points", [])
                  if p["type"] in ("제안", "의견", "정보")]
        new = await cluster_points(claims, labels["cluster_user"], claude, log)
        (out / f.name).write_text(json.dumps({"id": f.stem, "old_clusters": labels.get("clusters"), "new_clusters": new},
                                             ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{f.stem}: 포인트 {len(claims)}개 → 묶음 {len(new['clusters'])}개, 의심 {new['suspicious']}, 방향 확인 {new['sign_conflicts']}, "
              f"누적 ${sum(cost_of(u) for u in log.rows):.3f}")
    print(f"합계 ${sum(cost_of(u) for u in log.rows):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-cost", type=float, default=0.6)
    asyncio.run(main(ap.parse_args()))
