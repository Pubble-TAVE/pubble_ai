"""반응 분류(라벨) 작은 모델 학습 (실험용, exp/reaction-train).

    python -m scripts.train_reaction data/raw/<폴더>/reaction_data                  (기본 모델로 학습)
    python -m scripts.train_reaction data/raw/<폴더>/reaction_data --max-steps 5    (돌아가는지만 확인)
    python -m scripts.train_reaction ... --model klue/roberta-base                  (다른 모델과 비교)

입력: reaction_data가 만든 label_train.jsonl, label_val.jsonl. (앞 메시지, 이번 메시지)를 문장 쌍으로 넣는다.
결과: --out 폴더(기본 models/reaction_<모델>_<날짜>)에 가장 좋은 epoch의 가중치, 토크나이저, metrics.json
      models/는 git에 안 올린다 (팀 규칙: 학습한 가중치는 git 밖에 두고 어느 데이터로 만들었는지 같이 기록).
점수: val의 정확도, macro F1(라벨마다 F1의 평균, 반대처럼 적은 라벨도 똑같이 셈), 라벨별 재현율, 메시지 1개 추론 시간.
"""
import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from scripts.eval_reaction import LABELS

DEFAULT_MODEL = "beomi/KcELECTRA-base"  # 한국어 댓글로 학습한 모델이라 채팅체(ㅋㅋ, ㅇㅋ, ㄴㄴ)에 강함


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer(name: str):
    """문장 쌍 번호(token_type_ids)를 한 종류만 아는 모델(klue/roberta 등)이면 그 값을 빼고 준다.
    그대로 넣으면 번호 1이 모델의 범위를 벗어나 오류가 나거나 엉뚱한 값을 읽는다."""
    tok = AutoTokenizer.from_pretrained(name)
    if getattr(AutoConfig.from_pretrained(name), "type_vocab_size", 0) < 2:
        tok.model_input_names = [x for x in tok.model_input_names if x != "token_type_ids"]
    return tok


def make_loader(rows, tok, max_len, batch, shuffle):
    def collate(items):
        enc = tok([r["context"] or "(앞 메시지 없음)" for r in items], [r["text"] for r in items],
                  truncation="only_first", max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([LABELS.index(r["label"]) for r in items])
        return enc
    return DataLoader(rows, batch_size=batch, shuffle=shuffle, collate_fn=collate)


def evaluate(model, loader, device) -> dict:
    model.eval()
    gold, pred = [], []
    with torch.no_grad():
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            gold += b["labels"].tolist()
            pred += model(**{k: v for k, v in b.items() if k != "labels"}).logits.argmax(-1).tolist()
    n = len(gold)
    per = {}
    for i, name in enumerate(LABELS):
        tp = sum(g == i and p == i for g, p in zip(gold, pred))
        g_n, p_n = gold.count(i), pred.count(i)
        rec = tp / g_n if g_n else 0.0
        prec = tp / p_n if p_n else 0.0
        per[name] = {"정답 수": g_n, "재현율": round(rec, 3), "정밀도": round(prec, 3),
                     "F1": round(2 * rec * prec / (rec + prec), 3) if rec + prec else 0.0}
    return {"메시지": n, "정확도": round(sum(g == p for g, p in zip(gold, pred)) / n, 4) if n else 0.0,
            "macro F1": round(sum(v["F1"] for v in per.values()) / len(per), 4), "라벨별": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="reaction_data 폴더 (label_train.jsonl, label_val.jsonl)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=None, help="이만큼만 학습 (돌아가는지 확인용)")
    ap.add_argument("--class-weight", action="store_true", help="적은 라벨(반대 등)에 손실 가중치")
    ap.add_argument("--weight-power", type=float, default=1.0,
                    help="--class-weight의 세기. 1이면 그대로, 0.5면 제곱근으로 약하게, 0이면 가중치 없음과 같음")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    data = Path(a.data)
    train, val = read_jsonl(data / "label_train.jsonl"), read_jsonl(data / "label_val.jsonl")
    device = pick_device()
    print(f"train {len(train)}개, val {len(val)}개, 모델 {a.model}, 장치 {device}")

    tok = load_tokenizer(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={k: i for i, k in enumerate(LABELS)},
    ).to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    if a.class_weight:  # 많을수록 작게: 전체 수 / (라벨 수 x 그 라벨 수)
        c = Counter(r["label"] for r in train)
        w = [(len(train) / (len(LABELS) * max(c[k], 1))) ** a.weight_power for k in LABELS]
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float, device=device))
        print("라벨 가중치: " + ", ".join(f"{k} {x:.2f}" for k, x in zip(LABELS, w)))

    tr = make_loader(train, tok, a.max_len, a.batch, shuffle=True)
    va = make_loader(val, tok, a.max_len, a.batch, shuffle=False)
    total = a.max_steps or len(tr) * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    sched = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)

    name = a.model.split("/")[-1]
    out = Path(a.out) if a.out else Path("models") / f"reaction_{name}_{datetime.now():%m%d_%H%M}"
    out.mkdir(parents=True, exist_ok=True)
    best, step, history = -1.0, 0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        for b in tr:
            b = {k: v.to(device) for k, v in b.items()}
            labels = b.pop("labels")
            loss = loss_fn(model(**b).logits, labels)
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 20 == 0 or step == 1:
                print(f"epoch {epoch} step {step}/{total} loss {loss.item():.4f}")
            if a.max_steps and step >= a.max_steps:
                break
        m = evaluate(model, va, device)
        history.append({"epoch": epoch, "step": step, **{k: m[k] for k in ("정확도", "macro F1")}})
        print(f"epoch {epoch} val: 정확도 {m['정확도']}, macro F1 {m['macro F1']}")
        if m["macro F1"] > best:  # 정확도보다 macro F1: 내용 있음, 잡담이 많아서 정확도만 보면 적은 라벨을 놓쳐도 높게 나옴
            best = m["macro F1"]
            model.save_pretrained(out)
            tok.save_pretrained(out)
            best_metrics = {**m, "epoch": epoch}
        if a.max_steps and step >= a.max_steps:
            break

    # 메시지 1개 추론 시간 (서비스는 메시지마다 1번 부름)
    model.eval()
    sample = val[: min(20, len(val))] or train[:20]
    one = make_loader(sample, tok, a.max_len, 1, shuffle=False)
    t = time.time()
    with torch.no_grad():
        for b in one:
            model(**{k: v.to(device) for k, v in b.items() if k != "labels"})
    ms = (time.time() - t) / max(len(sample), 1) * 1000

    meta = {"model": a.model, "data": str(data), "train": len(train), "val": len(val), "device": str(device),
            "args": vars(a), "best": best_metrics, "history": history, "추론 ms/메시지": round(ms, 1)}
    (out / "metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n가장 좋은 epoch {best_metrics['epoch']}: 정확도 {best_metrics['정확도']}, macro F1 {best_metrics['macro F1']}")
    print("라벨별 재현율: " + ", ".join(f"{k} {v['재현율']}" for k, v in best_metrics["라벨별"].items()))
    print(f"추론 {ms:.1f}ms/메시지 ({device}) | 저장: {out}")


if __name__ == "__main__":
    main()
