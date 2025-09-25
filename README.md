# VLM 기반의 작업현장 모니터링 모델 개발

이 리포지토리는 개인보호장비(Personal Protective Equipment, PPE) 감지 연구를 위한 WorkSpace 입니다.  

---

## Team Goals

| 목표 항목                         | 성능지표                       | 목표치     |
|----------------------------------|-------------------------------|-----------|
| 개인보호장구류(PPE) 착용 인식 정확도 | Accuracy                      | 90% 이상  |
| 상황 맥락 정보 생성 유사도        | CLIPScore(×10)                | 3.0 이상  |
| 최종 경고 텍스트 생성 유사도      | Human Evaluation (1~5점 척도) | 4점 이상  |
| 모델 응답 시간 (Latency)          | TIME                          | 2초 이내  |

---

## Source

### Dataset

| Dataset   | Reference                                                                 | Count   | Year | Source   | noise |
|-----------|---------------------------------------------------------------------------|---------|------|----------|-------|
| ~Safety Detection~ | [Vision language model for interpretable and fine-grained detection of safety compliance in diverse workplaces](https://www.sciencedirect.com/science/article/pii/S0957417424026368#b55) | 2,634   | 2023 | Roboflow |       |
| ~CPPE-5~    | [CPPE-5: Medical Personal Protective Equipment Dataset](https://link.springer.com/article/10.1007/s42979-023-01748-7) | None    | 2021 | Github   |       |
| PPE       | [Vision language model for interpretable and fine-grained detection of safety compliance in diverse workplaces](https://www.sciencedirect.com/science/article/pii/S0957417424026368#b55) | 24,924  | 2022 | Roboflow | noise |
| SH17      | [SH17: A Dataset for Human Safety and Personal Protective Equipment Detection in Manufacturing Industry](https://arxiv.org/abs/2407.04590) | 8,099   | 2024 | Github   |       |
