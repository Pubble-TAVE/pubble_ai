"""검수용으로 대화를 읽기 쉬운 파일(review.md)로 뽑는다. API 안 부름.

    python -m scripts.review data/raw/test10_v4 dlg_0001 dlg_0010

- 대화 ID를 안 주면 폴더의 대화 전부
- 메시지마다 반응 분류(대상), 답장 여부, 그 메시지에서 뽑은 포인트를 바로 아래에
- 끝에 묶음, 시점별 상황 요약, 결론 vs 생성할 때 의도한 결말
"""
import json
import sys
from pathlib import Path


def fmt_point(p: dict, names: dict) -> str:
    extra = [f"대상 {p.get('target')}"]
    if p.get("owner"):
        extra.append(f"담당 {names.get(p['owner'], p['owner'])}")
    if p.get("due_text") or p.get("due"):
        extra.append(f"마감 {p.get('due_text')} → {p.get('due')}")
    if p.get("answer_to"):
        extra.append(f"답: {p['answer_to']}")
    return f"    - `{p['id']}` [{p['type']}/{p['stance']}] {p['text']} ({', '.join(extra)})"


def one(f: Path) -> str:
    d = json.loads(f.read_text(encoding="utf-8"))
    order, dialog, labels = d["order"], d["dialog"], d.get("labels") or {}
    names = {m["id"]: m["name"] for m in order["members"]}
    structure = labels.get("structure", {})
    out = [f"## {f.stem}: {order['agenda']} ({order['form']}, 결말: {order['ending']})",
           f"상황: {' / '.join(order['situations'])}",
           f"생성 문제: {d.get('problems') or '없음'}", ""]
    for m in dialog["messages"]:
        r = m.get("reaction")
        tag = r + (f" → {m['reply_to']}" if m.get("reply_to") else (" → ?" if r in ("동의", "반대", "확인") else ""))
        reply = f" ↩{m['user_reply_to']}" if m.get("user_reply_to") else ""
        text = m["text"].replace("\n", " / ")
        out.append(f"**{m['id']}** {names.get(m['speaker'], m['speaker'])} `{tag}`{reply}: {text}")
        e = structure.get(m["id"])
        if e:
            if e["problems"]:
                out.append(f"    - 탈락: {'; '.join(e['problems'])}")
            out += [fmt_point(p, names) for p in e["points"]] or ["    - (포인트 없음)"]
    cl = labels.get("clusters", {})
    out += ["", "### 묶음"]
    for c in cl.get("clusters", []):
        out.append(f"- {c['id']}: " + ", ".join(f"{p['id']}({p['relation']})" for p in c["points"]))
    if cl.get("off_topic"):
        out.append(f"- 안건과 무관: {', '.join(cl['off_topic'])}")
    out += ["", "### 상황 요약 (25 / 50 / 75 / 100%)"]
    for s in labels.get("summaries", []):
        try:
            sents = " ".join(x["text"] for x in json.loads(s["raw"])["sentences"])
        except (json.JSONDecodeError, KeyError, TypeError):
            sents = s["raw"]
        out.append(f"- {int(s['at'] * 100)}% ({s['until']}까지): {sents}")
    out += ["", "### 결론 vs 의도한 결말"]
    try:
        got = json.loads(labels.get("conclusion", {}).get("raw", "null")) or {}
    except json.JSONDecodeError:
        got = {"깨짐": True}
    want = dialog.get("outcome") or {}
    for label, o in (("결론", got), ("의도", want)):
        dec = (o.get("decision") or {}).get("text") if isinstance(o.get("decision"), dict) else o.get("decision")
        todos = "; ".join(f"{t.get('task')}({names.get(t.get('owner_id') or t.get('owner'), '?')}, {t.get('due_text')})"
                          for t in o.get("todos") or [])
        issues = "; ".join(i["text"] for i in o.get("open_issues") or [])
        out.append(f"- {label}: 결정 {dec or '없음'} / 할 일 {todos or '없음'} / 미결 {issues or '없음'}")
    return "\n".join(out) + "\n"


def main(d: Path, ids: list[str]):
    files = [d / f"{i}.json" for i in ids] if ids else sorted(d.glob("dlg_*.json"))
    out = d / "review.md"
    out.write_text("\n\n".join(one(f) for f in files), encoding="utf-8")
    print(f"검수 파일: {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
