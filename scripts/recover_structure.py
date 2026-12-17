"""형식 오류로 탈락한 구조화 라벨을 저장된 원래 답(raw)에서 살린다. API 안 부름.

    python -m scripts.recover_structure data/raw/train300_s3000 --out data/raw/recovered_train

- 지금의 자동 수정 규칙(fix_point)을 다시 적용하고, 검사에 통과한 메시지만 살린다
- 탈락이 모두 풀린 대화만 --out에 저장 (원본은 그대로). recovered에 살린 메시지 ID를 남긴다
- 살린 포인트는 묶음, 요약, 결론에 아직 안 들어가 있다 (downstream_stale: true). 구조화 학습에만 쓰고, 나머지는 다시 라벨한 뒤 쓴다
"""
import argparse
import json
from pathlib import Path

from app.services.dates import resolve_due
from pipeline.label import check_points, fix_point, to_messages


def recover(d: dict) -> list[str] | None:
    """d를 고쳐서 살린 메시지 ID 목록을 돌려준다. 하나라도 못 살리면 None."""
    structure = d["labels"]["structure"]
    msgs = to_messages(d["dialog"])
    members = {m["id"] for m in d["order"]["members"]}
    asks: set[str] = set()
    seen: set[str] = set()
    fixed = []
    for i, m in enumerate(msgs):
        seen.add(m.id)
        entry = structure.get(m.id)
        if entry is None:
            continue
        if entry["problems"]:
            try:
                pts = [fix_point(p) for p in json.loads(entry["raw"])["points"]]
            except (json.JSONDecodeError, KeyError, TypeError):
                return None
            pts = [p for p in pts if isinstance(p, dict) and m.id in (p.get("evidence") or [])]
            if check_points(pts, seen, asks, members):
                return None
            entry["points"] = []
            for k, p in enumerate(pts, 1):
                due = resolve_due(p.get("due_text"), m.sent_at.date()) if p.get("type") == "할 일" else None
                entry["points"].append({**p, "id": f"{m.id}-{k}", "speaker": m.member_id, "anonymous": m.anonymous,
                                        "due": due.isoformat() if due else p.get("due"), "msg_index": i})
            entry["problems"] = []
            fixed.append(m.id)
        asks |= {p["id"] for p in entry["points"] if p["type"] in ("질문", "요청")}
    return fixed


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ok = failed = 0
    for folder in a.folders:
        for f in sorted(Path(folder).glob("dlg_*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            structure = (d.get("labels") or {}).get("structure") or {}
            if not any(e["problems"] for e in structure.values()):
                continue
            fixed = recover(d)
            if not fixed:
                failed += 1
                print(f"{folder}/{f.stem}: 못 살림")
                continue
            target = out / f"{Path(folder).name}__{f.name}"
            d["recovered"], d["downstream_stale"] = fixed, True
            target.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            ok += 1
    print(f"살린 대화 {ok}개, 못 살린 대화 {failed}개 → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
