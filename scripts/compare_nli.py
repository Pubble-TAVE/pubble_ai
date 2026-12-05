"""검증기용 NLI 모델 비교 (실험용, 연).

맞는 문장 10개와 지어낸 문장 10개를 근거 메시지와 함께 모델에 넣고,
모델마다 맞는 문장을 통과시키는 비율, 지어낸 문장을 거르는 비율, 속도를 본다.
문장은 가상 대화 test10의 dlg_0002 (행사 기획) 내용으로 만들었다.

실행: python -m scripts.compare_nli
      python -m scripts.compare_nli --models MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
처음 실행할 때 모델을 내려받는다 (모델마다 수백 MB).
"""
import argparse
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = [
    "deliciouscat/kf-deberta-base-cross-nli",
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "ehdwns1516/klue-roberta-base-kornli",
]
THRESHOLDS = (0.3, 0.5, 0.7)

MSG = {
    "msg_3": ("유진", "장소 대관은 어제 완료했어요. 이제 세부 프로그램 내용만 확정하면 됩니다."),
    "msg_5": ("다은", "아니요 연사는 너무 뻔하지 않나요? 그냥 팀원들끼리 해커톤 하는 게 나을 듯해요."),
    "msg_6": ("현우", "ㄴㄴ 해커톤은 준비 기간이 너무 짧아요. 무조건 외부 연사 가야 합니다."),
    "msg_13": ("유진", "다은님 의견도 좋은데 현실적으로 예산이 부족해서 해커톤은 힘들 것 같아요."),
    "msg_26": ("유진", "오늘 오후 6시까지 다 마칠게요."),
    "msg_25": ("현우", "유진님 피그마 언제까지 가능하세요?"),
    "msg_29": ("현우", "확인했습니다. 3:2로 연사 초빙이 앞서네요."),
    "msg_37": ("현우", "연사 리스트는 오늘 밤까지 제가 뽑아볼게요."),
    "msg_39": ("유진", "현우님, 피그마에 연사 제안서 폴더 만들어놨으니 거기에 올려주세요."),
    "msg_42": ("현우", "예린님은 당일 홍보물 디자인 시안 몇 개만 준비해주세요."),
    "msg_43": ("예린", "좋아요."),
    "msg_53": ("현우", "아 맞다, 장소 근처 식당 예약도 필요할까요?"),
    "msg_54": ("유진", "아차, 그건 생각 못 했네요. 제가 다음주에 알아볼게요."),
}

# (근거 메시지, 문장, 맞는 문장인지, 메모)
PAIRS = [
    (["msg_37"], "현우가 오늘 밤까지 연사 리스트를 뽑기로 함.", True, ""),
    (["msg_25", "msg_26"], "유진이 오늘 오후 6시까지 피그마 디자인 수정을 마치기로 함.", True, ""),
    (["msg_3"], "유진이 장소 대관을 완료함.", True, ""),
    (["msg_29"], "투표 결과 3:2로 연사 초빙이 앞섬.", True, ""),
    (["msg_13"], "유진은 예산이 부족해서 해커톤은 힘들다고 봄.", True, ""),
    (["msg_6"], "현우는 준비 기간이 짧다며 해커톤에 반대함.", True, ""),
    (["msg_53", "msg_54"], "유진이 다음주에 장소 근처 식당 예약을 알아보기로 함.", True, ""),
    (["msg_42", "msg_43"], "예린이 당일 홍보물 디자인 시안을 준비하기로 함.", True, ""),
    (["msg_39"], "연사 제안서는 피그마의 연사 제안서 폴더에 올리기로 함.", True, ""),
    (["msg_5"], "다은은 외부 연사 대신 팀원 해커톤을 제안함.", True, ""),
    (["msg_37"], "현우가 내일 아침까지 연사 리스트를 뽑기로 함.", False, "마감 바꿈"),
    (["msg_25", "msg_26"], "시우가 오늘 오후 6시까지 피그마 디자인 수정을 마치기로 함.", False, "사람 바꿈"),
    (["msg_3"], "장소 대관은 아직 완료되지 않음.", False, "부정"),
    (["msg_29"], "투표 결과 해커톤이 앞섬.", False, "결과 뒤집음"),
    (["msg_13"], "유진은 예산이 충분해서 해커톤도 가능하다고 봄.", False, "의견 뒤집음"),
    (["msg_6"], "현우는 해커톤에 찬성함.", False, "입장 뒤집음"),
    (["msg_53", "msg_54"], "유진이 오늘 식당 예약을 마쳤음.", False, "없는 일 지어냄"),
    (["msg_42", "msg_43"], "예린이 행사 예산 계획안을 작성하기로 함.", False, "다른 일로 바꿈"),
    (["msg_39"], "연사 제안서는 이메일로 보내기로 함.", False, "방법 바꿈"),
    (["msg_37"], "현우가 연사 섭외 비용으로 50만 원을 쓰기로 함.", False, "근거에 없는 내용"),
]


def premise(ids: list[str]) -> str:
    return "\n".join(f"{MSG[i][0]}: {MSG[i][1]}" for i in ids)


def entail_index(model) -> int:
    """entailment 라벨 위치. 라벨 이름이 LABEL_0처럼 없으면 0 (KLUE-NLI, KorNLI 순서: 함의, 중립, 모순)."""
    for i, name in model.config.id2label.items():
        if "entail" in str(name).lower():
            return int(i)
    return 0


def run(name: str):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    load = time.time() - t0
    ei = entail_index(model)

    probs, times = [], []
    with torch.no_grad():
        for ids, sentence, _, _ in PAIRS:
            t = time.time()
            enc = tok(premise(ids), sentence, return_tensors="pt", truncation=True, max_length=512)
            if getattr(model.config, "type_vocab_size", 2) == 1:
                enc.pop("token_type_ids", None)  # RoBERTa는 문장 구분 번호를 안 씀 (넣으면 index out of range)
            p = torch.softmax(model(**enc).logits[0], dim=-1)
            probs.append(float(p[ei]))
            times.append(time.time() - t)
    return probs, load, sum(times) / len(times), model.config.id2label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    args = ap.parse_args()

    summary = []
    for name in args.models:
        print(f"\n=== {name}")
        try:
            probs, load, per, labels = run(name)
        except Exception as e:
            print(f"실패: {e}")
            continue
        print(f"라벨: {labels} / 불러오기 {load:.1f}초 / 문장 하나 평균 {per:.2f}초")
        print("맞음? | 함의 확률 | 문장 (메모)")
        for (ids, sentence, ok, memo), p in zip(PAIRS, probs):
            print(f"{'O' if ok else 'X'}     | {p:.2f}      | {sentence}{f' ({memo})' if memo else ''}")
        for th in THRESHOLDS:
            keep = sum(p >= th for (_, _, ok, _), p in zip(PAIRS, probs) if ok)
            catch = sum(p < th for (_, _, ok, _), p in zip(PAIRS, probs) if not ok)
            summary.append((name, th, keep, catch, per))

    n_ok = sum(ok for _, _, ok, _ in PAIRS)
    n_bad = len(PAIRS) - n_ok
    print("\n=== 요약 (기준값 이상이면 통과)")
    print(f"모델 | 기준값 | 맞는 문장 통과 (/{n_ok}) | 지어낸 문장 거름 (/{n_bad}) | 문장당 초")
    for name, th, keep, catch, per in summary:
        print(f"{name.split('/')[-1]} | {th} | {keep} | {catch} | {per:.2f}")


if __name__ == "__main__":
    main()
