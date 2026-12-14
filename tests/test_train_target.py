"""반응 대상 학습: 메시지마다 후보 고르기, 규칙 기준선 (모델 없이)."""
from scripts.train_target import accuracy, pick, rule_accuracy


def r(mid, cid, dist, cand, text, label):
    return {"dialog": "d1", "id": mid, "candidate_id": cid, "distance": dist, "candidate": cand, "text": text,
            "label": label}


ROWS = [
    r("msg_3", "msg_1", 2, "지민: A안 어때요?", "서연: 좋아요", 1),
    r("msg_3", "msg_2", 1, "서연: ㅋㅋ", "서연: 좋아요", 0),
    r("msg_6", "msg_4", 2, "서연: B안은요?", "지민: 넵", 0),
    r("msg_6", "msg_5", 1, "하준: 회의록 올려 주세요", "지민: 넵", 1),
]


def test_pick_highest_score_per_message():
    picked = pick(ROWS, [0.9, 0.2, 0.3, 0.6])
    assert picked == {("d1", "msg_3"): ("msg_1", "msg_1"), ("d1", "msg_6"): ("msg_5", "msg_5")}
    assert accuracy(picked) == 1.0
    assert accuracy(pick(ROWS, [0.1, 0.2, 0.9, 0.6])) == 0.0


def test_rule_picks_nearest_other_speaker():
    # msg_3: 바로 앞은 본인(서연) → 그 앞 지민(정답) / msg_6: 바로 앞 하준(정답)
    assert rule_accuracy(ROWS) == 1.0
