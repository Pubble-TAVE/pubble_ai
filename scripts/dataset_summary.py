"""생성한 폴더들을 모아 쓸 수 있는 대화만 고르고 숫자를 센다. API 안 부름.

    python -m scripts.dataset_summary data/raw/train300_s3000 --out data/sets/train.txt

- 버림: 생성 문제(problems) 있음, 라벨 없음, 구조화 탈락, 묶음 문제, 결말 어긋남(ending_mismatch)
  (결말 어긋남은 학습용에선 빼고, 시험용이면 사람이 고쳐서 쓴다)
- --out을 주면 쓸 수 있는 대화 파일 경로를 한 줄씩 저장
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def reason(d: dict) -> str | None:
    if d.get("problems"):
        return "생성 문제"
    labels = d.get("labels")
    if not labels:
        return "라벨 없음"
    if any(e.get("problems") for e in labels.get("structure", {}).values()):
        return "구조화 탈락"
    if labels.get("clusters", {}).get("problems"):
        return "묶음 문제"
    if d.get("ending_mismatch"):
        return "결말 어긋남"
    return None


def main(a):
    files = sorted(f for folder in a.folders for f in Path(folder).glob("dlg_*.json"))
    keep, dropped, forms, endings, votes = [], Counter(), Counter(), Counter(), Counter()
    ids = Counter()
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        ids[d["order"]["id"]] += 1
        r = reason(d)
        if r:
            dropped[r] += 1
            continue
        keep.append(f)
        o = d["order"]
        forms[o["form"]] += 1
        endings[o["ending"]] += 1
        v = (d.get("dialog") or {}).get("vote") or {}
        if v:
            result = v.get("result") or {}
            votes["마감" if v.get("closed_after") and result else "안 끝남"] += 1
            if result and sum(1 for n in result.values() if n) == 1:
                votes["몰표"] += 1
    print(f"대화 {len(files)}개 → 쓸 수 있는 것 {len(keep)}개")
    print("버림:", dict(dropped) or "없음")
    print("형태:", dict(forms))
    print("결말:", dict(endings))
    print("투표:", dict(votes) or "없음")
    dup = [i for i, n in ids.items() if n > 1]
    if dup:
        print(f"주의: 폴더끼리 겹치는 id {len(dup)}개 (예: {dup[:3]}) → --start를 다르게 줘야 함")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(str(f) for f in keep) + "\n", encoding="utf-8")
        print(f"목록 저장: {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
