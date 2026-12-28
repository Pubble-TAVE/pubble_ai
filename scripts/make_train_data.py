"""라벨 끝난 대화 폴더 → train.jsonl, valid.jsonl (시험지를 주면 test.jsonl도). API 안 부름, 원본은 안 바꿈.

    python -m scripts.make_train_data data/raw/train_final_1221 --test data/raw/test48_final_1221 --out data/raw/sft_1221
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from pipeline.train_data import split_dialogs, structure_examples, summary_examples


def load(folder: Path) -> list[dict]:
    dialogs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("*dlg_*.json"))]
    if not dialogs:
        raise SystemExit(f"대화 파일이 없음: {folder}")
    same = [i for i, n in Counter(d["order"]["id"] for d in dialogs).items() if n > 1]
    if same:
        raise SystemExit(f"겹치는 대화 id: {same[:5]}")
    return dialogs


def write(name: str, dialogs: list[dict], out: Path, clean: bool = True) -> None:
    skipped: Counter = Counter()
    rows = [e for d in dialogs for e in structure_examples(d, skipped, clean) + summary_examples(d, skipped)]
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                       encoding="utf-8")
    print(f"{name}: 대화 {len(dialogs)}개, {dict(Counter(r['task'] for r in rows))}, 뺀 것 {dict(skipped) or '없음'}")


def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    train, valid = split_dialogs(load(a.folder), a.valid, a.seed)
    write("train", train, a.out)
    write("valid", valid, a.out)
    if a.test:
        write("test", load(a.test), a.out, clean=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--test", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--valid", type=int, default=30, help="점검용으로 뺄 대화 수")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
