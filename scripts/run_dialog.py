"""대화 하나를 /process-message에 메시지 순서대로 넣어 끝까지 돌려 본다 (백엔드 대신).

    python -m scripts.run_dialog data/raw/<폴더>/dlg_0001.json --limit 3   (앞 메시지 3개만, 먼저 이걸로)
    python -m scripts.run_dialog data/raw/<폴더>/dlg_0001.json             (대화 전체)

- 서버를 따로 띄우지 않고 TestClient로 /process-message를 부른다 (백엔드가 부르는 것과 같은 길)
- 진짜 Claude를 부르므로 .env의 ANTHROPIC_API_KEY가 필요하고 비용이 든다
- 응답의 state를 다음 요청에 그대로 넣는다 (안건 첫 메시지는 state: null)
- 결과: 대화 파일 옆 run_<대화 ID>/ 폴더
  - run.md: 사람이 읽는 기록 (메시지마다 반응, 새 포인트, 검증 결과, 단계 결과, 진행 멘트, 현황판 변화)
  - verify.jsonl: 검증기에 들어간 문장, 근거, 점수 전부 (통과한 것 포함)
  - responses.jsonl: 메시지마다 요청과 응답 원본
- 마지막에 마지막 state로 /write/summary(요약 버튼)를 한 번 불러 상황 요약도 확인한다 (--no-summary로 끄기)
  - run.md에서만 member_id를 이름으로 바꿔 보여 준다 (서버 응답은 member_id 그대로)
"""
import argparse
import json
import logging
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.services import reaction as reaction_mod
from app.services import writer as writer_mod

# 응답에는 반응 분류 결과와 검증 결과가 안 나온다. 실행할 때만 가로채 기록한다 (서버 코드는 안 바꿈).
_last_reaction: dict = {}
_verify_calls: list[dict] = []  # 검증기에 들어간 문장, 근거, 결과 (통과한 것도 기록해서 점수 분포를 본다)


def install_hooks():
    """main()에서만 부른다 (테스트에서 import해도 서버 동작이 바뀌지 않게)."""
    orig_classify = reaction_mod.ReactionClassifier.classify
    orig_verify = writer_mod.Writer._verify

    async def classify_and_keep(self, message, recent, members):
        r = await orig_classify(self, message, recent, members)
        _last_reaction[message.id] = r
        return r

    async def verify_and_keep(self, task, sentence, evidence):
        r = await orig_verify(self, task, sentence, evidence)
        _verify_calls.append({"task": task, "sentence": sentence, "passed": r.passed, "score": round(r.score, 2),
                              "reason": r.reason, "evidence": [f"{e.speaker}: {e.text}" for e in evidence]})
        return r

    reaction_mod.ReactionClassifier.classify = classify_and_keep
    writer_mod.Writer._verify = verify_and_keep
    for name in ("pubble.writer", "app.services.writer", "app.services.reaction", "app.services.relate",
                 "app.services.process", "app.services.verifier"):
        logging.getLogger(name).addHandler(_logs)
        logging.getLogger(name).setLevel(logging.INFO)


class _Collect(logging.Handler):
    """검증 탈락, 분류 실패 같은 로그를 메시지마다 모은다."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


_logs = _Collect()

RECENT_N = 5  # 앞 메시지 수 (/process-message는 3~5개)
COLUMNS = [("common", "일치"), ("split", "불일치"), ("new", "신규"), ("need_check", "확인 필요"), ("todos", "할 일")]


def to_message(m: dict) -> dict:
    """대화 파일의 메시지 → /process-message 형식."""
    return {
        "id": m["id"],
        "member_id": m["speaker"],
        "sent_at": m["time"],
        "text": m["text"],
        "anonymous": bool(m.get("anonymous", False)),
        "user_reply_to": m.get("user_reply_to"),
    }


def build_request(order: dict, msgs: list[dict], i: int, state: dict | None) -> dict:
    return {
        "project_id": "run",
        "chat_room_id": "run",
        "agenda_id": order.get("id", "agenda"),
        "message": to_message(msgs[i]),
        "recent_messages": [to_message(m) for m in msgs[max(0, i - RECENT_N):i]],
        "agenda_title": order["agenda"],
        "agenda_form": order.get("form"),
        "members": order["members"],
        "vote": {"status": "none"},
        "state": state,
    }


def board_lines(board: dict, names: dict) -> list[str]:
    """현황판을 한 줄씩 (칸, 내용, 사람). 바뀐 것을 찾을 때도 이 줄로 비교한다."""
    def who(people):
        return ", ".join(names.get(p["name"], p["name"]) for p in people)

    out = []
    for key, label in COLUMNS:
        for it in board.get(key, []):
            extra = []
            if it.get("people"):
                extra.append(who(it["people"]))
            if it.get("opponents"):
                extra.append(f"반대: {who(it['opponents'])}")
            if it.get("target"):
                extra.append(f"받는 사람 {names.get(it['target'], it['target'])}")
            if it.get("owner"):
                extra.append(f"담당 {names.get(it['owner'], it['owner'])}")
            if it.get("due"):
                extra.append(f"마감 {it['due']}")
            out.append(f"[{label}] {it['text']} ({'; '.join(extra)})")
    return out


def describe(m: dict, res: dict, names: dict, logs: list[str], verifies: list[dict]) -> list[str]:
    """메시지 하나의 결과를 run.md 줄로."""
    state = res["state"]
    lines = [f"### {m['id']} {names.get(m['speaker'], m['speaker'])}: {m['text']}"]
    if m.get("user_reply_to"):
        lines.append(f"- 답장 대상: {m['user_reply_to']}")

    new_points = [p for p in state["points"] if m["id"] in p.get("evidence", [])]
    r = _last_reaction.get(m["id"])
    ai = f"{r.reaction} → {r.reply_to}" if r else "(기록 없음)"
    mark = "" if r and r.reaction == m.get("reaction") else " **틀림**"
    lines.append(f"- 반응: AI {ai} / 정답 {m.get('reaction')} → {m.get('reply_to')}{mark}")
    for p in new_points:
        extra = [x for x in (p.get("owner") and f"담당 {names.get(p['owner'], p['owner'])}",
                             p.get("due") and f"마감 {p['due']}", p.get("target") and f"대상 {p['target']}") if x]
        lines.append(f"- 새 포인트 `{p['id']}` [{p['type']}/{p['stance']}] {p['text']}"
                     + (f" ({', '.join(extra)})" if extra else ""))

    steps = res.get("steps", {})
    lines.append("- 단계: " + ", ".join(f"{k} {v}" for k, v in steps.items()))
    lines += [f"- 로그: {x}" for x in logs if "검증 탈락" not in x]
    for v in verifies:
        ok = "통과" if v["passed"] else "**탈락**"
        lines.append(f"- 검증 {ok} {v['score']} ({v['reason'] or '-'}): {v['sentence']}")
        if not v["passed"]:
            lines += [f"  - 근거: {e}" for e in v["evidence"]]
    action = res.get("action", {})
    if action.get("type", "none") != "none":
        targets = ", ".join(names.get(t, t) for t in action.get("targets", []))
        buttons = ", ".join(b["label"] for b in action.get("buttons", []))
        lines.append(f"- **진행 멘트** ({action['type']}): {(action.get('text') or '').replace(chr(10), ' / ')}"
                     + (f" / 지목: {targets}" if targets else "") + (f" / 버튼: {buttons}" if buttons else ""))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dialog", help="대화 파일 (dlg_*.json)")
    ap.add_argument("--limit", type=int, default=None, help="앞 메시지 몇 개만 (비용 아끼기)")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: 대화 파일 옆 run_<대화 ID>)")
    ap.add_argument("--no-summary", action="store_true", help="마지막 상황 요약(/write/summary)을 부르지 않음")
    a = ap.parse_args()
    install_hooks()

    f = Path(a.dialog)
    d = json.loads(f.read_text(encoding="utf-8"))
    if d.get("problems"):
        print(f"주의: 형식 검사에 걸려 버린 대화예요 ({d['problems'][0]}). 다른 대화를 쓰는 게 좋아요.")
    order, msgs = d["order"], d["dialog"]["messages"]
    names = {mb["id"]: mb["name"] for mb in order["members"]}
    n = min(a.limit or len(msgs), len(msgs))

    out = Path(a.out) if a.out else f.parent / f"run_{f.stem}"
    out.mkdir(parents=True, exist_ok=True)
    md = [f"# {f.stem}: {order['agenda']} ({order.get('form')})",
          f"팀원: {', '.join(f'{k}={v}' for k, v in names.items())} / 메시지 {n}개 (전체 {len(msgs)}개)", ""]

    state, prev, failed, actions, wrong, dropped = None, [], 0, 0, 0, 0
    all_verifies: list[dict] = []
    with TestClient(app) as client, (out / "responses.jsonl").open("w", encoding="utf-8") as raw:
        verifier = type(app.state.writer.verifier).__name__  # NLIVerifier면 진짜 모델, PassThrough면 대체
        print(f"검증기: {verifier}" + "".join(f"\n  {x}" for x in _logs.lines))
        md.insert(2, f"검증기: {verifier}")
        for i in range(n):
            m = msgs[i]
            req = build_request(order, msgs, i, state)
            _logs.lines.clear()
            _verify_calls.clear()
            t = time.time()
            r = client.post("/process-message", json=req)
            sec = time.time() - t
            if r.status_code != 200:
                print(f"{m['id']}: HTTP {r.status_code} {r.text[:300]}")
                md += [f"### {m['id']}: {m['text']}", f"- **요청 실패** HTTP {r.status_code}: {r.text[:300]}", ""]
                raw.write(json.dumps({"request": req, "status": r.status_code, "error": r.text},
                                     ensure_ascii=False) + "\n")
                failed += 1
                continue  # 백엔드 규칙: 실패하면 state는 이전 것 그대로
            res = r.json()
            raw.write(json.dumps({"request": req, "response": res, "seconds": round(sec, 2)},
                                 ensure_ascii=False) + "\n")
            state = res["state"]

            md += describe(m, res, names, list(_logs.lines), list(_verify_calls))
            all_verifies += [{"message": m["id"], **v} for v in _verify_calls]
            r_ = _last_reaction.get(m["id"])
            wrong += bool(r_ and r_.reaction != m.get("reaction"))
            dropped += sum(not v["passed"] for v in _verify_calls)
            now = board_lines(res["board"], names)
            changed = [x for x in now if x not in prev]
            gone = [x for x in prev if x not in now]
            md += [f"- 현황판 +{x}" for x in changed] + [f"- 현황판 -{x}" for x in gone]
            md += [f"- {sec:.1f}초", ""]
            prev = now

            bad = [k for k, v in res.get("steps", {}).items() if v == "failed"]
            failed += bool(bad)
            actions += res.get("action", {}).get("type", "none") != "none"
            print(f"{m['id']} ({sec:.1f}초) 단계 실패: {', '.join(bad) or '없음'}"
                  + (" / 진행 멘트 있음" if res.get("action", {}).get("type", "none") != "none" else ""))

        summary_md = []
        if not a.no_summary:
            body = {"project_id": "run", "chat_room_id": "run", "agenda_id": order.get("id", "agenda"),
                    "agenda_title": order["agenda"], "members": order["members"], "state": state}
            r = client.post("/write/summary", json=body)
            if r.status_code != 200:
                summary_md = [f"- **요청 실패** HTTP {r.status_code}: {r.text[:300]}"]
                print(f"상황 요약: HTTP {r.status_code}")
            else:
                sm = r.json()
                summary_md = [f"- status: {sm.get('status')}"]
                summary_md += [f"- {x['text']} (근거: {', '.join(x.get('evidence', []))})"
                               for x in sm.get("sentences", [])]
                print(f"상황 요약: {sm.get('status')}, {len(sm.get('sentences', []))}문장")
                (out / "summary.json").write_text(json.dumps(sm, ensure_ascii=False, indent=1), encoding="utf-8")

    md += ["## 마지막 현황판", *([f"- {x}" for x in prev] or ["- (비어 있음)"]), "",
           "## 상황 요약 (/write/summary)", *(summary_md or ["- (부르지 않음)"]), "",
           "## 요약", f"- 메시지 {n}개, 실패가 있었던 메시지 {failed}개, 진행 멘트 {actions}번",
           f"- 반응 분류 틀림 {wrong}개 (정답 라벨 기준), 검증 탈락 포인트 {dropped}개"]
    (out / "run.md").write_text("\n".join(md), encoding="utf-8")
    (out / "verify.jsonl").write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in all_verifies),
                                      encoding="utf-8")
    print(f"\n메시지 {n}개 끝. 실패 있었던 메시지 {failed}개, 진행 멘트 {actions}번, "
          f"반응 분류 틀림 {wrong}개, 검증 탈락 포인트 {dropped}개")
    print(f"결과: {out / 'run.md'}")


if __name__ == "__main__":
    main()
