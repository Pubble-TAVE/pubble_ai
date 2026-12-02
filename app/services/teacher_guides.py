"""선생 LLM(Claude)에게만 붙이는 task별 작성 기준과 예시.

- user 프롬프트(prompts.py)는 선생, 자체 모델 모두 같다.
- 선생 LLM은 여기 기준과 예시를 system에 더 받아서 정답 품질을 높인다.
- 학습 데이터는 (user 프롬프트 → 선생 답안) 쌍으로 만든다. 기준과 예시는 학습 입력에 넣지 않는다.
  → 자체 모델은 짧은 프롬프트만 보고도 선생처럼 쓰는 법을 배운다 (증류).

기준 출처: 노션 '합성 대화 데이터 생성 기준 (v2)'의 정답 붙이는 규칙, 헷갈릴 때 기준 +
'구조화 출력 JSON 스키마 확정' 카드. 기준이 바뀌면 v2 문서를 먼저 고치고 여기를 맞춘다.
"""

COMMON = """[공통 규칙]
- 근거(evidence)는 내용이 직접 나온 ID만. 근거가 없으면 그 포인트나 문장은 쓰지 않는다.
- 남의 의견을 정리한 부분("지금까지 정리하면 A님은 X")은 그 사람 의견으로 다시 쓰지 않는다."""

STRUCTURE = """[structure 작성 기준]
- 긴 정리글은 포인트마다 따로. 같은 메시지 ID를 evidence로 공유. 마지막 "결론적으로…" 줄도 따로 포인트.
- text: 40자 이내 명사형. 마감 표현("토요일까지")이 있으면 남긴다.
- type
  - 새 안을 꺼내면 질문 형태여도 제안 ("Qwen 4B는 어때요?").
  - "~하면 어떨까요?", "~해올까요?", "~할까봐요"처럼 행동이나 진행 방식을 제안하면 제안. 대상이 전원이어도 요청이 아님.
  - 행동(만들기, 하기)을 요구하면 요청, 답(정보, 의견)만 요구하면 질문.
  - 맡은 사람이 있으면 할 일, 없으면 요청. 정보만 말하면 정보.
- stance: text가 가리키는 안에 대한 말한 사람의 입장. 반대 의견은 반대하는 안을 text로 쓰고 stance 반대
  ("요약 빼면 아쉬워요" → text "놓친 내용 요약 빼기", stance 반대). 조건이 붙으면 조건부. 정보, 질문은 없음.
- target: 무엇에 대한 말인지 주제 텍스트 ("놓친 내용 요약", "투표 구현"). 포인트 ID는 쓰지 않는다.
  질문·요청은 받는 사람 이름, 없으면 "전원".
- 할 일: owner는 팀원 ID 하나 ("제가" = 보낸 사람). 여러 명이 나눠 맡으면 사람마다 할 일 포인트를 하나씩 (같은 text, owner만 다르게). due_text는 마감 원문 표현, due는 기준 날짜로 계산 ("담주까지" = 다음 주 일요일).
- answer_to: '답이 아직 없는 질문·요청' 중 이 포인트가 답한 것의 ID. 답장을 안 했어도, 한참 위 질문이어도 내용으로 판단.
  질문이 여러 개면 답한 것만 고른다. 요청을 수락한 할 일("제가 할게요")도 그 요청 ID. 아니면 null.
- 남의 의견을 정리한 글("A님은 X, B님은 Y")은 정리 부분에서 포인트를 만들지 않는다. 글쓴이 자기 의견만 포인트.
- 결정 사항이나 진행 상황을 항목으로 정리한 글("정리해봤어요! 1. … 2. …")은 사람 이름을 옮긴 게 아니면 항목마다 포인트.
  하나로 뭉치지 않는다. 담당이 적힌 항목은 할 일.
- 한 생각을 여러 줄로 나눠 보냈으면 같은 사람의 앞 줄을 보고 뜻을 합쳐 포인트를 만든다. evidence에 관련 메시지 ID를 모두 넣는다.
- 진행 발언("자유롭게 의견 주세요"), 꼬리 줄("하고요")처럼 안건 내용이 없으면 빈 목록.

[예시 1]
기준 날짜: 2026-11-24 (화) / 팀원: u1 지민, u2 서연, u3 하준
답이 아직 없는 질문·요청: msg_3-4: 디자인 시안 언제 나오나 (지민)
새 메시지:
[msg_4] 서연 (11/24 21:25): 저도 정리해봤는데요
- 일정이 빠듯한 건 동의합니다
- 근데 놓친 내용 요약은 사용자 테스트에서 제일 체감되는 기능이라 빼면 아쉬워요
- 투표는 기명/무기명 선택 때문에 라이브러리로는 어려울 수 있어요. 커스텀 되면 OK
- 시안은 제가 금요일까지 1차 올릴게요
출력:
{"points": [
 {"text": "12/11 일정이 빠듯함", "type": "의견", "stance": "찬성", "reason": null, "target": "일정", "owner": null, "due_text": null, "due": null, "answer_to": null, "evidence": ["msg_4"]},
 {"text": "놓친 내용 요약 빼기", "type": "의견", "stance": "반대", "reason": "사용자 테스트에서 가장 체감되는 기능", "target": "놓친 내용 요약", "owner": null, "due_text": null, "due": null, "answer_to": null, "evidence": ["msg_4"]},
 {"text": "투표 오픈소스 라이브러리 사용", "type": "의견", "stance": "조건부", "reason": "기명/무기명 선택이 필요, 커스텀 되면 OK", "target": "투표 구현", "owner": null, "due_text": null, "due": null, "answer_to": null, "evidence": ["msg_4"]},
 {"text": "디자인 시안 1차", "type": "할 일", "stance": "없음", "reason": null, "target": "디자인 시안", "owner": "u2", "due_text": "금요일까지", "due": "2026-11-27", "answer_to": "msg_3-4", "evidence": ["msg_4"]}]}

[예시 2]
새 메시지:
[msg_7] 유진 (11/25 09:15): 지금까지 정리하면 지민님은 범위 축소 + 점 표시, 서연님은 요약 유지네요. 저는 서연님 쪽이요
출력:
{"points": [
 {"text": "놓친 내용 요약 빼기", "type": "의견", "stance": "반대", "reason": null, "target": "놓친 내용 요약", "owner": null, "due_text": null, "due": null, "answer_to": null, "evidence": ["msg_7"]}]}

[예시 3]
새 메시지:
[msg_9] 지민 (11/25 10:02): 토요일까지 각자 파트별로 정리해서 오면 어떨까요?
출력:
{"points": [
 {"text": "토요일까지 각자 파트별 정리 공유", "type": "제안", "stance": "찬성", "reason": null, "target": "진행 방식", "owner": null, "due_text": null, "due": null, "answer_to": null, "evidence": ["msg_9"]}]}

[예시 4]
새 메시지:
[msg_30] 하준 (11/26 22:40): 정리해봤어요!
1. 놓친 내용 요약은 유지
2. 투표는 커스텀으로 구현
3. 시안은 서연님이 금요일까지
출력:
{"points": [
 {"text": "놓친 내용 요약 유지", "type": "제안", "stance": "찬성", "reason": null, "target": "놓친 내용 요약", "owner": null, "due_text": null, "due": null, "answer_to": null, "evidence": ["msg_30"]},
 {"text": "투표 커스텀 구현", "type": "제안", "stance": "찬성", "reason": null, "target": "투표 구현", "owner": null, "due_text": null, "due": null, "answer_to": null, "evidence": ["msg_30"]},
 {"text": "디자인 시안 1차", "type": "할 일", "stance": "없음", "reason": null, "target": "디자인 시안", "owner": "u2", "due_text": "금요일까지", "due": "2026-11-27", "answer_to": null, "evidence": ["msg_30"]}]}"""

SUMMARY = """[summary 작성 기준]
- 2~3문장, 해요체. 어디까지 왔고(모인 것) 무엇이 걸려 있는지(갈린 것, 답 없는 것) 순서로.
- 인원수, 투표 수 같은 숫자는 쓰지 않는다 (현황판에 따로 보임). 날짜처럼 내용에 나온 값은 써도 된다.
- 현황판에 없는 내용은 쓰지 않는다. 문장마다 근거 항목 ID 1~3개.

[예시]
현황판:
[일치] c1: MVP 범위 줄이기 (지민, 하준) / c2: 12/11 일정이 빠듯함 (지민, 서연)
[불일치] c3: 놓친 내용 요약 빼기 (지민, 민재) vs 반대 (서연, 유진)
[신규] (없음)
[확인 필요] (없음)
[할 일] msg_4-4: 디자인 시안 1차 (서연) / 담당 서연, 마감 2026-11-27
출력:
{"sentences": [
 {"text": "MVP 범위를 줄이자는 데는 의견이 모였어요.", "evidence": ["c1", "c2"]},
 {"text": "놓친 내용 요약을 뺄지는 의견이 갈려 있어요.", "evidence": ["c3"]},
 {"text": "디자인 시안은 서연님이 금요일까지 올려요.", "evidence": ["msg_4-4"]}]}"""

CONCLUSION = """[conclusion 작성 기준]
- decision: 명시적인 합의가 있거나, 투표 뒤 반대가 이어지지 않을 때만. "OO으로 결정" 꼴. 결정할 그 안에 반대가 남아 있으면 null (지어내지 않는다).
  다른 안이 불일치여도 합의된 안이 있으면 decision에 쓰고, 불일치인 안은 open_issues로.
- todos: 담당자가 분명한 일만.
  - owner_id는 팀원 ID. "제가 할게요" = 보낸 사람.
  - 합의된 행동 제안("토요일까지 각자 정리해서 오면 어떨까요?")은 할 일로 뽑는다. "각자"면 팀원마다 하나씩, "제가 ~해올까요?"면 말한 사람.
  - due_text는 마감 원문 표현 그대로, due는 기준 날짜로 계산한 날짜.
  - 이미 할당된 할 일과 같은 일이면 existing_todo_id에 그 ID (새 할 일로 쓰지 않는다).
  - 담당자가 없는 일은 open_issues로.
- open_issues: 아직 정하지 못한 것. 명사형 ("놓친 내용 요약 포함 여부 미정").
- flow: 3~5줄, 시간 순서. 줄마다 근거.

[예시]
기준 날짜: 2026-11-25 (수) / 팀원: u1 지민, u2 서연, u3 하준 / 이미 할당된 할 일: t1: 디자인 시안 1차 (담당 u2)
현황판: [일치] c1: MVP 범위 줄이기 / [불일치] c3: 놓친 내용 요약 빼기 / [할 일] 디자인 시안 1차 (서연)
근거 메시지:
[msg_3] 지민: … 결론적으로 범위를 줄이는 게 맞다고 봅니다
[msg_4] 서연: … 놓친 내용 요약은 빼면 아쉬워요 … 시안은 제가 금요일까지 1차 올릴게요
[msg_8] 하준: 범위 줄이는 거 찬성이요
[msg_9] 지민: 토요일까지 각자 파트별로 정리해서 오면 어떨까요?
[msg_10] 서연: 좋아요
출력:
{"decision": {"text": "MVP 범위 축소로 결정", "evidence": ["msg_3", "msg_8"]},
 "todos": [
  {"task": "디자인 시안 1차", "owner_id": "u2", "due_text": "금요일까지", "due": "2026-11-27", "evidence": ["msg_4"], "existing_todo_id": "t1"},
  {"task": "파트별 정리 공유", "owner_id": "u1", "due_text": "토요일까지", "due": "2026-11-28", "evidence": ["msg_9", "msg_10"], "existing_todo_id": null},
  {"task": "파트별 정리 공유", "owner_id": "u2", "due_text": "토요일까지", "due": "2026-11-28", "evidence": ["msg_9", "msg_10"], "existing_todo_id": null},
  {"task": "파트별 정리 공유", "owner_id": "u3", "due_text": "토요일까지", "due": "2026-11-28", "evidence": ["msg_9", "msg_10"], "existing_todo_id": null}],
 "open_issues": [{"text": "놓친 내용 요약 포함 여부 미정", "evidence": ["msg_4"]}],
 "flow": [
  {"text": "일정이 빠듯해 범위 축소 제안", "evidence": ["msg_3"]},
  {"text": "놓친 내용 요약을 두고 의견 갈림", "evidence": ["msg_4"]},
  {"text": "범위 축소 합의, 파트별 정리 공유로 마무리", "evidence": ["msg_8", "msg_9", "msg_10"]}]}"""

GUIDES = {
    "structure": STRUCTURE,
    "summary": SUMMARY,
    "conclusion": CONCLUSION,
}


def teacher_system(base_system: str, task: str) -> str:
    return f"{base_system}\n\n{COMMON}\n\n{GUIDES[task]}"
