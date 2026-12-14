"""반응 대상 작은 모델 학습 (실험용, exp/reaction-train).

    python -m scripts.train_target data/raw/<폴더>/reaction_data                  (기본 모델로 학습)
    python -m scripts.train_target data/raw/<폴더>/reaction_data --max-steps 5    (돌아가는지만 확인)

동의, 반대, 확인 메시지가 앞 메시지 중 어느 것에 대한 반응인지 고른다 (답장 기능을 쓴 메시지는 대상이 정해져 있어서 제외).
입력: reaction_data가 만든 target_train.jsonl, target_val.jsonl. (몇 개 앞인지 + 후보 메시지, 이번 메시지)를 문장 쌍으로 넣고
      "이 후보가 대상이다"의 점수를 낸다. 메시지마다 후보 중 점수가 가장 높은 것을 대상으로 고른다.
점수: val 대상 정확도 (메시지마다 고른 후보가 정답인지), 규칙 기준선(바로 앞 다른 사람 메시지)과 같이 보여 준다.
결과: --out 폴더(기본 models/target_<모델>_<날짜>)에 가장 좋은 epoch의 가중치, 토크나이저, metrics.json (git에 안 올림)
"""
import argparse
import json
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from scripts.train_reaction import DEFAULT_MODEL, pick_device, read_jsonl


def speaker(line: str) -> str:
    return line.split(": ", 1)[0]


def first(r: dict) -> str:
    return f"{r['distance']}개 앞 {r['candidate']}"  # 가까운 메시지일수록 대상일 때가 많아서 거리도 글로 넣음


def make_loader(rows, tok, max_len, batch, shuffle):
    def collate(items):
        enc = tok([first(r) for r in items], [r["text"] for r in items],
                  truncation="longest_first", max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([r["label"] for r in items])
        return enc
    return DataLoader(rows, batch_size=batch, shuffle=shuffle, collate_fn=collate)


def scores(model, rows, tok, max_len, batch, device) -> list[float]:
    """후보마다 "대상이다" 점수 (rows 순서 그대로)."""
    model.eval()
    out = []
    with torch.no_grad():
        for b in make_loader(rows, tok, max_len, batch, shuffle=False):
            b = {k: v.to(device) for k, v in b.items() if k != "labels"}
            out += model(**b).logits.softmax(-1)[:, 1].tolist()
    return out


def pick(rows: list[dict], s: list[float]) -> dict:
    """메시지마다 점수가 가장 높은 후보 → (dialog, id): (고른 후보 ID, 정답 후보 ID)."""
    groups = defaultdict(list)
    for r, x in zip(rows, s):
        groups[(r["dialog"], r["id"])].append((x, r))
    out = {}
    for key, cands in groups.items():
        best = max(cands, key=lambda c: c[0])[1]
        gold = next((r["candidate_id"] for _, r in cands if r["label"] == 1), None)
        out[key] = (best["candidate_id"], gold)
    return out


def rule_accuracy(rows: list[dict]) -> float:
    """규칙 기준선: 바로 앞(거리가 가장 작은) 다른 사람 메시지. 없으면 바로 앞 메시지."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dialog"], r["id"])].append(r)
    ok = 0
    for cands in groups.values():
        cands = sorted(cands, key=lambda r: r["distance"])
        other = [r for r in cands if speaker(r["candidate"]) != speaker(r["text"])]
        ok += (other or cands)[0]["label"] == 1
    return round(ok / len(groups), 4) if groups else 0.0


def accuracy(picked: dict) -> float:
    return round(sum(p == g for p, g in picked.values()) / len(picked), 4) if picked else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="reaction_data 폴더 (target_train.jsonl, target_val.jsonl)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--max-steps", type=int, default=None, help="이만큼만 학습 (돌아가는지 확인용)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    data = Path(a.data)
    train, val = read_jsonl(data / "target_train.jsonl"), read_jsonl(data / "target_val.jsonl")
    device = pick_device()
    n_val = len({(r["dialog"], r["id"]) for r in val})
    print(f"train 후보 쌍 {len(train)}개, val 메시지 {n_val}개 (후보 쌍 {len(val)}개), 모델 {a.model}, 장치 {device}")
    rule = rule_accuracy(val)
    print(f"규칙 기준선 (바로 앞 다른 사람 메시지) val 대상 정확도: {rule}")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=2, id2label={0: "대상 아님", 1: "대상"}, label2id={"대상 아님": 0, "대상": 1},
    ).to(device)

    tr = make_loader(train, tok, a.max_len, a.batch, shuffle=True)
    total = a.max_steps or len(tr) * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    sched = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)

    name = a.model.split("/")[-1]
    out = Path(a.out) if a.out else Path("models") / f"target_{name}_{datetime.now():%m%d_%H%M}"
    out.mkdir(parents=True, exist_ok=True)
    best, step, history, best_epoch = -1.0, 0, [], None
    for epoch in range(1, a.epochs + 1):
        model.train()
        for b in tr:
            b = {k: v.to(device) for k, v in b.items()}
            loss = model(**b).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 20 == 0 or step == 1:
                print(f"epoch {epoch} step {step}/{total} loss {loss.item():.4f}")
            if a.max_steps and step >= a.max_steps:
                break
        acc = accuracy(pick(val, scores(model, val, tok, a.max_len, a.batch, device)))
        history.append({"epoch": epoch, "step": step, "대상 정확도": acc})
        print(f"epoch {epoch} val 대상 정확도: {acc} (규칙 {rule})")
        if acc > best:
            best, best_epoch = acc, epoch
            model.save_pretrained(out)
            tok.save_pretrained(out)
        if a.max_steps and step >= a.max_steps:
            break

    # 메시지 1개 추론 시간 (후보 5개를 한 번에)
    sample_key = (val or train)[0]
    sample = [r for r in (val or train) if (r["dialog"], r["id"]) == (sample_key["dialog"], sample_key["id"])]
    t = time.time()
    for _ in range(10):
        scores(model, sample, tok, a.max_len, len(sample), device)
    ms = (time.time() - t) / 10 * 1000

    meta = {"model": a.model, "data": str(data), "train": len(train), "val_messages": n_val, "device": str(device),
            "args": vars(a), "best_epoch": best_epoch, "대상 정확도": best, "규칙 기준선": rule,
            "history": history, "추론 ms/메시지": round(ms, 1)}
    (out / "metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n가장 좋은 epoch {best_epoch}: 대상 정확도 {best} (규칙 {rule})")
    print(f"추론 {ms:.1f}ms/메시지 ({device}) | 저장: {out}")


if __name__ == "__main__":
    main()
