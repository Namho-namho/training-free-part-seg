# 최종보고서용 결과 모음 (final_results.md)

- 정리: 2026-12-06 저녁. 새 계산 없이 이미 저장된 값만 모았습니다.
- 출처 경로는 `instructpart_eval/` 기준입니다.
- 값은 소수 셋째 자리로 적습니다. 논문 값은 100으로 나눠 같은 눈금으로 맞췄습니다.

## 읽는 법

**지표**
- 주 지표는 **gIoU**이고, 판정은 gIoU로만 합니다.
- **cIoU**는 모든 표에 나란히 싣지만 판정에는 쓰지 않습니다.

**구간**
- [ ]는 영상(묶음) 단위 부트스트랩 95% 구간입니다(2,000번, seed 0).
- cIoU 짝 차이의 구간은 같은 재표집에서 ΣI/ΣU의 차이로 셉니다.

**⚠ 표시**
- gIoU 짝 차이와 cIoU 짝 차이의 부호가 다른 칸입니다.
- 본문에서 한 번 언급합니다.

**실패 처리**
- 실패(오류, 마스크 없음, 답 못 읽음, 메모리 부족)는 빈 마스크로 셉니다. 즉 IoU 0입니다.

**방법 이름**
- **Ours(확정)**: 확정 방식(design_tfgrpo.md §41.1)입니다.
- **Ours(경험 없음)**: 1단계 경험, 유사 사례, 2단계 경험을 모두 뺀 같은 파이프라인입니다(§58-C3, z0).
- **비교군 모델**: Qwen3.5-27B NF4를 쓰고, 생각 기능은 끄고, 탐욕 디코딩입니다. 원래 구현과 다른 점은 baseline_changes.md에 있습니다.

**ReasonAff 경험 몫 문장 (고정)**
- "gIoU에서만 보이는 작은 값이고 cIoU에서는 확인되지 않음".

---

## 1. 표 1 — test 전체 (ReasonAff 600 · UMD 2,004 · 3DOI 1,012)

**칸을 고른 규칙 (사용자 결정)**
- **† 표시**:
  - AffordanceVLM과 LISA는 세 벤치마크에 정해진 평가 형식이 없습니다.
  - 그래서 정답 힌트가 없는 두 형식(대화 형식, 일반 분할 형식) 중 gIoU가 높은 쪽을 본문 칸에 넣었습니다. cIoU는 같은 형식의 값입니다.
  - 두 형식의 값은 모두 부록(§1-D)에 있습니다.
- **‡ 표시**: 주석된 정답 문장을 입력으로 받는 형식입니다(RAGNet 공식 경로). 본문 칸에는 넣지 않고 부록과 각주에만 둡니다.
- **학습 기반 모델의 칸**: 논문 보고 값과 직접 실행 값(원래 평가 형식)을 둘 다 싣습니다. 본문에서 우위를 말할 때는 둘 중 높은 값을 기준으로 합니다.

### 1-A. ReasonAff (600장)

| 방법 | 이 벤치마크로 학습 | 논문 값 g / c | 직접 실행 g / c | 실패 | 확정 − 이 방법 g [구간] / c | 출처 |
|---|---|---|---|---|---|---|
| AffordanceVLM-7B | 아니오 | 0.305 / 0.255 | 0.332 / 0.313 (일반 분할†) | 0 | +0.224 [+0.186, +0.261] / +0.131 | 직접: results_tfz58/1204/lm_score_ra_val.json · 논문: results_tfz37/numbers_1d.md §1-3 (A4 표 1) |
| LISA-7B-v1 | 아니오 | 0.382 / 0.406 | 0.224 / 0.200 (일반 분할†) | 0 | +0.332 [+0.298, +0.368] / +0.244 | 직접: lm_score_ra_val.json · 논문: numbers_1d.md §1-3 (= Affordance-R1 표 3) |
| Affordance-R1 | **예** (ReasonAff로 학습, 논문 §5.1) | 0.674 / 0.627 | 0.671 / 0.613 | 0 | **−0.115** [−0.149, −0.081] / −0.169 | 직접: lm_score_ra_affr1.json · 논문: numbers_1d.md §1-2 |
| Vision Reasoner-7B | 아니오 | 0.630 / 0.527 | 0.415 / 0.319 | 0 | +0.140 [+0.111, +0.171] / +0.125 | 직접: lm_score_ra_vr.json · 논문: numbers_1d.md §1-3 |
| A4-Agent | 학습 없음 | 0.705 / 0.646 (Thinker 모델 확인 못 함) | 0.473 / 0.352 (Qwen3.5-27B, Dreamer 없음) | 0 | +0.083 [+0.059, +0.107] / +0.092 | 직접: results_tfz58/1204/c_stage_1206b.json · 실패: results_tfz46/score46_tfz3ra_s1.json (a4_failed 0) · 논문: numbers_1d.md §1-1 |
| **Ours (확정)** | 학습 없음 | — | **0.556 / 0.444** | 0 | — | c_stage_1206b.json · 실패: score46_tfz3ra_s1.json precheck (final41_missing_pick 0) |
| Ours (경험 없음) | 학습 없음 | — | 0.541 / 0.446 | 0 | 경험 없음 − A4 +0.068 [+0.045, +0.092] / +0.094 | c_stage_1206b.json (k 600 = 전체) |

### 1-B. UMD (2,004쌍)

| 방법 | 이 벤치마크로 학습 | 논문 값 g / c | 직접 실행 g / c | 실패 | 확정 − 이 방법 g [구간] / c | 출처 |
|---|---|---|---|---|---|---|
| AffordanceVLM-7B | 아니오 | 0.254 / 0.180 | 0.285 / 0.137 (일반 분할†) | 0 | +0.344 [+0.315, +0.371] / +0.329 | lm_score_umd_val.json · 논문 numbers_1d.md §1-3 (A4 표 3) |
| LISA-7B-v1 | 아니오 | 0.419 / 0.412 | 0.242 / 0.080 (대화†) | 0 | +0.387 [+0.365, +0.408] / +0.386 | results_tfz55/lm_score_umd_s1.json · 논문 numbers_1d.md §1-3 |
| Affordance-R1 | 아니오 | 0.499 / 0.422 | 0.426 / 0.369 | 0 | +0.203 [+0.172, +0.232] / +0.097 | lm_score_umd_affr1.json · 논문 numbers_1d.md §1-2 |
| Vision Reasoner-7B | 아니오 | 0.440 / 0.397 | 0.346 / 0.189 | 0 | +0.282 [+0.257, +0.306] / +0.276 | lm_score_umd_vr.json · 논문 numbers_1d.md §1-3 |
| A4-Agent | 학습 없음 | 0.654 / 0.598 | 0.584 / 0.395 | 0 | +0.045 [+0.031, +0.060] / +0.071 | c_stage_1206b.json · score46_tfz4umd_s1.json (a4_failed 0) |
| **Ours (확정)** | 학습 없음 | — | **0.629 / 0.466** | 0 | — | c_stage_1206b.json |
| Ours (경험 없음) | 학습 없음 | — | 0.598 / 0.447 | 0 | 경험 없음 − A4 +0.015 [−0.008, +0.035] / +0.052 | c_stage_1206b.json |

- 논문의 UMD 값은 우리 값과 바로 비교하기 어렵습니다.
  - test 수가 다릅니다(논문 1,922 / 우리 2,004).
  - 지시문도 다릅니다. Affordance-R1 논문은 물체 종류 이름이 든 문장을 썼고, 우리는 모든 방법에 A4 공식 문장을 썼습니다.
  - 출처: numbers_1d.md §1-6, baseline_changes.md §15.

### 1-C. 3DOI (1,012장)

| 방법 | 이 벤치마크로 학습 | 논문 값 g / c | 직접 실행 g / c | 실패 | 확정 − 이 방법 g [구간] / c | 출처 |
|---|---|---|---|---|---|---|
| AffordanceVLM-7B | 아니오 | 0.381 / 0.394 ‡ | 0.373 / 0.362 (대화†) | 0 | +0.234 [+0.194, +0.272] / +0.101 | results_tfz58/1203/lm_score_3doi.json · 논문 numbers_1d.md §1-3 (A4 표 2) |
| LISA-7B-v1 | 아니오 | 0.123 / 0.081 | 0.223 / 0.149 (일반 분할†) | 0 | +0.384 [+0.349, +0.417] / +0.314 | lm_score_3doi_val.json · 논문 numbers_1d.md §1-3 |
| Affordance-R1 | 아니오 | 0.390 / 0.334 | 0.513 / 0.422 | 11 (답 못 읽음) | +0.093 [+0.064, +0.121] / +0.041 | lm_score_3doi_affr1.json · 논문 numbers_1d.md §1-2 |
| Vision Reasoner-7B | 아니오 | 0.396 / 0.303 | 0.499 / 0.303 | 0 | +0.108 [+0.081, +0.134] / +0.160 | lm_score_3doi_vr.json · 논문 numbers_1d.md §1-3 |
| A4-Agent | 학습 없음 | 0.639 / 0.583 (GPT-4o + Dreamer) · 0.585 / 0.493 (Qwen2.5-VL-7B, Dreamer 없음) | 0.624 / 0.502 | 0 | −0.017 [−0.038, +0.004] / −0.040 | c_stage_1206b.json · score46_tfz2_s2.json (a4_failed 0) · 논문 numbers_1d.md §1-1 |
| **Ours (확정)** | 학습 없음 | — | **0.607 / 0.463** | 0 | — | c_stage_1206b.json |
| Ours (경험 없음) | 학습 없음 | — | 0.558 / 0.415 | 0 | 경험 없음 − A4 −0.065 [−0.087, −0.043] / −0.087 | c_stage_1206b.json |

**표 1의 ⚠ 칸**: 없습니다. 전체 사진 기준으로 모든 짝 차이의 gIoU와 cIoU 방향이 같습니다.

**벤치마크 학습 여부의 근거** (design_tfgrpo.md §58-재현 확인)
- **AffordanceVLM**: 세 벤치마크 모두 학습에 쓰지 않았습니다. RAGNet의 다른 부분집합(handal, egoobjects 등)으로 학습했습니다(AffordanceNet scripts/train.sh 8–13).
- **LISA**: 세 벤치마크 모두 쓰지 않았습니다(LISA train_ds.py 48–60).
- **Affordance-R1**: ReasonAff로만 학습했습니다(논문 §5.1, aff_r1.yaml).
- **Vision Reasoner**: 세 벤치마크 모두 쓰지 않았습니다(VR 논문 §4.1).
- **HF 가중치**: 위 설정으로 만들어졌다는 것은 추정입니다.

**Ours의 경험용 사진**
- 학습은 없지만, 경험을 쌓을 때 각 벤치마크의 학습 쪽 묶음에서 사진 100장을 씁니다.
  - 3DOI는 RAGNet egoobjects train에서 가져옵니다.
  - UMD는 프레임 번호 % 30 == 16인 프레임입니다.
  - ReasonAff는 Affordance-R1 train_new에서 test와 같은 사진을 뺀 것입니다.
- UMD는 경험용 도구 37개가 모두 test에도 있습니다(§7-3 참고).
- 출처: design_tfgrpo.md §45-2, results_tfz58/d2.json.

### 1-D. 부록: AffordanceVLM · LISA 두 형식 값과 RAGNet 공식 경로 (gIoU / cIoU)

| 벤치마크 | AffVLM 대화 | AffVLM 일반 분할 | LISA 대화 | LISA 일반 분할 | AffVLM RAGNet 공식 경로 ‡ |
|---|---|---|---|---|---|
| ReasonAff | 0.259 / 0.195 (답 못 읽음 44) | 0.332 / 0.313 | 0.127 / 0.111 (답 못 읽음 254) | 0.224 / 0.200 | 없음 |
| UMD | 0.268 / 0.159 | 0.285 / 0.137 | 0.242 / 0.080 | 0.212 / 0.070 | 없음 |
| 3DOI | 0.373 / 0.362 | 0.312 / 0.235 | 0.221 / 0.154 (답 못 읽음 10) | 0.223 / 0.149 | 0.377 / 0.387 (실패 0) |

**출처**
- 대화 형식, 일반 분할 형식: baseline_changes.md §12 표
  - 파일: results_tfz58/1203/lm_score_chat_ra.json, results_tfz55/lm_score_umd_s1.json, results_tfz58/1203/lm_score_3doi.json, results_tfz58/1204/lm_score_{ra,umd,3doi}_val.json
- RAGNet 공식 경로: results_tfz58/1204/lm_score_3doi_ragval.json, baseline_changes.md §17

**각주 문구 ‡**: "주석된 정답 문장을 입력으로 받는 형식". 논문 값 38.1에도 같은 각주를 붙입니다.

---

## 2. 표 2 — 같은 300장 (벤치마크마다 id 정렬 → Random(0) 섞기 → 앞 300장)

- 모든 비교군이 300장을 다 채웠습니다(k = 300).
- 출처: 모든 칸이 **results_tfz58/1204/t2_1206b_final300.json**입니다(tfz58_t2.py e48e244c, 12-06 04:5x).
- 줄마다 실패 수(빈 마스크로 셈)를 적었습니다.

### 2-A. 점수 (gIoU / cIoU)

| 방법 | 학습 | ReasonAff | 실패 | UMD | 실패 | 3DOI | 실패 |
|---|---|---|---|---|---|---|---|
| SAM3 Agent | 없음 | 0.515 / 0.348 | 14 (오류) | 0.524 / 0.214 | 11 (오류) | 0.524 / 0.321 | 10 (마스크 없음 7 · 오류 3) |
| VASA | 없음 | 0.522 / 0.448 | 2 (마스크 없음) | 0.514 / 0.166 | 0 | 0.530 / 0.297 | 3 (마스크 없음) |
| Evol-SAM3 | 없음 | 0.513 / 0.356 | 0 | 0.469 / 0.249 | 0 | 0.510 / 0.295 | 0 |
| A4-Agent (Dreamer 없음) | 없음 | 0.484 / 0.323 | 0 | 0.592 / 0.337 | 0 | 0.616 / 0.457 | 0 |
| A4-Agent (Dreamer 있음), **150장** | 없음 | 0.509 / 0.375 | 0 | 0.568 / 0.349 | 1 (실행 오류) | 0.632 / 0.535 | 2 (실행 오류) |
| **Ours (확정)** | 없음 | **0.555 / 0.424** | 0 | **0.647 / 0.496** | 0 | **0.605 / 0.420** | 0 |
| Ours (경험 없음) | 없음 | 0.544 / 0.413 | 0 | 0.622 / 0.460 | 0 | 0.540 / 0.371 | 0 |

**Dreamer 줄 (12-07 18:29 끝)**
- 같은 300장 목록의 **앞 150장**만 돌렸습니다(10장씩 15바퀴, 새 바퀴는 12-07 18:00까지만 시작). 다른 줄은 300장이라 이 줄과 바로 비교하지 않습니다. 같은 150장 비교는 §2-D에 있습니다.
- 실패는 한 단계가 예외로 멈춘 사진이고, 빈 마스크로 셉니다.
- 이 표의 주 비교인 A4는 Dreamer 없는 판입니다(design_tfgrpo.md §58-C2).
- 출처: results_tfz58/1204/t2_a4d_final.json (tfz58_t2.py --cap 300, Dreamer 잡 514070 안, 12-07 18:2x). 중간 30장 값(t2_a4d30.json)은 이 파일로 대체됩니다.

### 2-B. 짝 차이 — gIoU [구간] / cIoU [구간]

| 비교군 | 벤치마크 | 확정 − 비교군 | 경험 없음 − 비교군 |
|---|---|---|---|
| SAM3 Agent | ReasonAff | +0.040 [+0.003, +0.078] / +0.075 [−0.004, +0.161] | +0.029 [−0.006, +0.062] / +0.065 [−0.014, +0.144] |
| | UMD | +0.123 [+0.085, +0.162] / +0.282 [+0.122, +0.478] | +0.099 [+0.061, +0.139] / +0.246 [+0.102, +0.443] |
| | 3DOI | +0.081 [+0.039, +0.131] / +0.099 [+0.026, +0.188] | +0.016 [−0.017, +0.054] / +0.050 [−0.010, +0.116] |
| VASA | ReasonAff | +0.033 [−0.004, +0.070] / −0.024 [−0.139, +0.078] ⚠ | +0.022 [−0.015, +0.059] / −0.034 [−0.125, +0.050] ⚠ |
| | UMD | +0.133 [+0.102, +0.168] / +0.330 [+0.169, +0.524] | +0.109 [+0.077, +0.142] / +0.294 [+0.146, +0.500] |
| | 3DOI | +0.076 [+0.035, +0.123] / +0.123 [+0.037, +0.228] | +0.011 [−0.024, +0.049] / +0.074 [+0.004, +0.151] |
| Evol-SAM3 | ReasonAff | +0.042 [+0.008, +0.076] / +0.068 [+0.003, +0.135] | +0.030 [−0.000, +0.064] / +0.057 [−0.007, +0.118] |
| | UMD | +0.178 [+0.150, +0.206] / +0.247 [+0.105, +0.425] | +0.153 [+0.121, +0.185] / +0.211 [+0.084, +0.390] |
| | 3DOI | +0.096 [+0.053, +0.141] / +0.125 [+0.052, +0.214] | +0.031 [−0.002, +0.064] / +0.076 [+0.021, +0.139] |
| A4-Agent | ReasonAff | +0.071 [+0.037, +0.107] / +0.100 [+0.016, +0.198] | +0.060 [+0.027, +0.094] / +0.090 [+0.004, +0.180] |
| | UMD | +0.056 [+0.034, +0.078] / +0.159 [−0.037, +0.384] | +0.031 [+0.004, +0.059] / +0.123 [−0.076, +0.351] |
| | 3DOI | −0.011 [−0.051, +0.029] / −0.037 [−0.130, +0.052] | −0.076 [−0.118, −0.034] / −0.086 [−0.167, −0.004] |

**표 2의 ⚠ 칸**: ReasonAff VASA 두 칸뿐입니다. 두 칸 모두 gIoU와 cIoU 구간이 0을 걸칩니다.

### 2-C. "경험 없음 − 비교군" 12칸만 (2-B 오른쪽 열 그대로, gIoU [구간] / cIoU [구간])

| 비교군 | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| SAM3 Agent | +0.029 [−0.006, +0.062] / +0.065 [−0.014, +0.144] | **+0.099 [+0.061, +0.139]** / +0.246 [+0.102, +0.443] | +0.016 [−0.017, +0.054] / +0.050 [−0.010, +0.116] |
| VASA | +0.022 [−0.015, +0.059] / −0.034 [−0.125, +0.050] ⚠ | **+0.109 [+0.077, +0.142]** / +0.294 [+0.146, +0.500] | +0.011 [−0.024, +0.049] / +0.074 [+0.004, +0.151] |
| Evol-SAM3 | +0.030 [−0.000, +0.064] / +0.057 [−0.007, +0.118] | **+0.153 [+0.121, +0.185]** / +0.211 [+0.084, +0.390] | +0.031 [−0.002, +0.064] / +0.076 [+0.021, +0.139] |
| A4-Agent | **+0.060 [+0.027, +0.094]** / +0.090 [+0.004, +0.180] | **+0.031 [+0.004, +0.059]** / +0.123 [−0.076, +0.351] | **−0.076 [−0.118, −0.034]** / −0.086 [−0.167, −0.004] |

- gIoU 구간으로 나눈 결과 (굵게 = 구간이 0을 안 걸침):
  - 0보다 큼 5칸: ReasonAff A4, UMD 네 칸
  - 0을 걸침 6칸: ReasonAff의 SAM3 Agent, VASA, Evol-SAM3 / 3DOI의 SAM3 Agent, VASA, Evol-SAM3
  - 0보다 작음 1칸: 3DOI A4
- ⚠ 칸은 ReasonAff VASA 하나입니다.
- 출처: results_tfz58/1204/t2_1206b_final300.json (comp z0-<비교군>, all). 새로 센 값이 아닙니다.

### 2-D. Dreamer 같은 150장 — 네 방법과 Ours − A4-Agent(Dreamer) (12-07 추가)

- 표 2 목록의 앞 150장입니다. 네 방법이 모두 같은 사진입니다. 영상 묶음 수는 ReasonAff 146 · UMD 74 · 3DOI 98입니다.
- 출처: results_tfz58/1204/t2_a4d_final.json (comp final-a4d · z0-a4d · a4-a4d, all).

**점수 (gIoU / cIoU, 150장)**

| 방법 | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| A4-Agent (Dreamer 있음) | 0.509 / 0.375 | 0.568 / 0.349 | **0.632 / 0.535** |
| A4-Agent (Dreamer 없음) | 0.511 / 0.347 | 0.566 / 0.360 | 0.610 / 0.483 |
| **Ours (확정)** | **0.566 / 0.441** | **0.621 / 0.414** | 0.589 / 0.340 |
| Ours (경험 없음) | 0.546 / 0.403 | 0.607 / 0.408 | 0.512 / 0.285 |

**짝 차이 — gIoU [구간] / cIoU [구간] (전체 150장)**

| 짝 | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| **Ours − A4(Dreamer)** | **+0.058 [+0.007, +0.108]** / +0.066 [−0.026, +0.155] | **+0.053 [+0.018, +0.086]** / +0.065 [−0.212, +0.393] | −0.044 [−0.101, +0.015] / **−0.195 [−0.293, −0.096]** |
| 경험 없음 − A4(Dreamer) | +0.037 [−0.012, +0.085] / +0.027 [−0.055, +0.099] | **+0.039 [+0.002, +0.077]** / +0.058 [−0.215, +0.380] | **−0.120 [−0.180, −0.059]** / **−0.250 [−0.357, −0.160]** |
| A4(Dreamer 없음) − A4(Dreamer) | +0.003 [−0.031, +0.038] / −0.028 [−0.129, +0.067] ⚠ | −0.002 [−0.031, +0.026] / +0.011 [−0.165, +0.192] ⚠ | −0.022 [−0.069, +0.021] / −0.052 [−0.167, +0.066] |

**부위만 (Ours − A4(Dreamer))**
- 3DOI 부위 63장: −0.050 [−0.124, +0.029] / −0.118 [−0.216, −0.008]. 물체 전체 87장: −0.039 [−0.110, +0.036] / −0.211 [−0.335, −0.086]. (같은 파일 part · whole 층 = §3 3DOI 층)
- ReasonAff 부위 139장: **+0.071 [+0.020, +0.123]** / +0.086 [−0.013, +0.183]. UMD 부위 124쌍: **+0.065 [+0.022, +0.107]** / +0.003 [−0.363, +0.447].
  - 출처: results_tfz58/1204/t2_s51_a4d.json (tfz58_t2.py 3c508f46 --s51 --keep-a4d = tfz51 층, 확인 잡 514567 뒤편, 12-07 19:0x). 같은 파일의 전체 칸과 3DOI 부위 칸은 t2_a4d_final.json과 같습니다.

**읽기**
- ReasonAff · UMD: Ours가 Dreamer 있는 A4보다 gIoU에서 높고 구간이 0보다 큽니다. cIoU 구간은 0을 걸칩니다.
- 3DOI: gIoU 구간은 0을 걸치고, cIoU에서는 Dreamer 있는 A4가 높습니다(구간 < 0).
- Dreamer를 더해도 A4의 gIoU는 세 벤치마크 모두 ±0.022 안이고 구간이 0을 걸칩니다.
- ⚠ 칸(gIoU와 cIoU 방향이 다름)은 A4(Dreamer 없음) − A4(Dreamer)의 ReasonAff · UMD 두 칸입니다. Ours 줄에는 없습니다.

### 2-E. Dreamer 같은 300장 — 네 방법과 Ours − A4-Agent(Dreamer) (12-11 추가)

- **사진:** 표 2의 같은 300장입니다(UMD 300쌍). 2-D의 150장에 나머지 150장을 더했습니다.
- **설정:** A4-Agent는 논문 설정대로 상상 장면 편집(Dreamer)을 켠 판입니다. 다른 설정은 2-D와 같습니다.
- **GPU:** 앞 150장(1–15바퀴)은 RTX A6000, 뒤 150장(16–30바퀴)은 RTX 6000 Ada입니다. 뒤 150장은 사진별 기록이 모두 6000 Ada입니다.
- **출처:** results_tfz58/1211/t2x_a4d300.json(전체), t2x_s51_a4d300.json(부위 / 물체 전체 층), rs_a4d300.json(2단계 경험 다시 쌓기 비교). 채점 코드는 2-D와 같은 셈의 사본이고, 출력 이름만 다릅니다.
- **구간:** 영상 단위 부트스트랩 2,000회입니다. 판정 기준은 다음과 같습니다.
  - 앞섬: 구간 > 0
  - 뒤짐: 구간 < 0
  - 구분 안 됨: 구간이 0을 걸침

**점수 (gIoU / cIoU, 300장)**

| 방법 | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| A4-Agent (Dreamer 있음) | 0.489 / 0.369 (실패 0) | 0.576 / 0.275 (실패 1) | **0.635 / 0.517** (실패 3) |
| A4-Agent (Dreamer 없음) | 0.484 / 0.323 | 0.592 / 0.337 | 0.616 / 0.457 |
| **Ours (확정)** | **0.555 / 0.424** | **0.647 / 0.496** | 0.605 / 0.420 |
| Ours (경험 없음) | 0.544 / 0.413 | 0.622 / 0.460 | 0.540 / 0.371 |
| SAM3 Agent | 0.515 / 0.348 | 0.524 / 0.214 | 0.524 / 0.321 |
| VASA | 0.522 / 0.448 | 0.514 / 0.166 | 0.530 / 0.297 |
| Evol-SAM3 | 0.513 / 0.356 | 0.469 / 0.249 | 0.510 / 0.295 |

**짝 차이 — gIoU [구간] / cIoU [구간] (300장)**

| 짝 | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| **Ours − A4(Dreamer)** | **+0.066 [+0.027, +0.104]** / +0.054 [−0.010, +0.125] | **+0.071 [+0.046, +0.098]** / **+0.221 [+0.025, +0.429]** | −0.029 [−0.071, +0.015] / **−0.096 [−0.178, −0.002]** |
| 경험 없음 − A4(Dreamer) | **+0.054 [+0.017, +0.089]** / +0.044 [−0.014, +0.100] | **+0.046 [+0.020, +0.074]** / **+0.185 [+0.006, +0.394]** | **−0.094 [−0.143, −0.046]** / **−0.145 [−0.220, −0.063]** |
| A4(Dreamer 없음) − A4(Dreamer) | −0.006 [−0.031, +0.020] / −0.046 [−0.127, +0.022] | +0.015 [−0.007, +0.039] / +0.062 [−0.083, +0.229] | −0.018 [−0.052, +0.019] / −0.059 [−0.157, +0.038] |

- **Dreamer의 효과(A-2 규칙):** 세 벤치마크 모두 구간이 0을 걸칩니다. 하지만 구간 전체가 ±0.02 안에 들지는 않아 "판단 못 함"입니다.

**네 방법 × 세 벤치마크 — Ours (확정)의 판정**

| 비교 방법 | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| SAM3 Agent | 앞섬 +0.040 [+0.003, +0.078] | 앞섬 +0.123 [+0.085, +0.162] | 앞섬 +0.081 [+0.039, +0.131] |
| VASA | 구분 안 됨 +0.033 [−0.004, +0.070] | 앞섬 +0.133 [+0.102, +0.168] | 앞섬 +0.076 [+0.035, +0.123] |
| Evol-SAM3 | 앞섬 +0.042 [+0.008, +0.076] | 앞섬 +0.178 [+0.150, +0.206] | 앞섬 +0.096 [+0.053, +0.141] |
| A4-Agent (Dreamer) | 앞섬 +0.066 [+0.027, +0.104] | 앞섬 +0.071 [+0.046, +0.098] | 구분 안 됨 −0.029 [−0.071, +0.015] |

- **gIoU:** 앞섬 10 · 구분 안 됨 2 · 뒤짐 0입니다.
- **같은 기준의 cIoU:** 앞섬 8 · 구분 안 됨 3 · 뒤짐 1입니다.
  - 구분 안 됨: ReasonAff의 SAM3 Agent · VASA · A4(Dreamer)
  - 뒤짐: 3DOI의 A4(Dreamer)

**부위 / 물체 전체 층 (tfz51 층, 3절과 같은 정의) — gIoU / cIoU**

| 벤치마크 · 층 | n | A4-Agent (Dreamer) | Ours (확정) | Ours − A4(Dreamer) g [구간] / c [구간] |
|---|---|---|---|---|
| ReasonAff 부위 | 279 | 0.498 / 0.351 | 0.571 / 0.406 | **+0.074 [+0.034, +0.113]** / +0.055 [−0.012, +0.131] |
| UMD 부위 | 259 | 0.644 / 0.307 | 0.727 / 0.537 | **+0.082 [+0.053, +0.113]** / +0.230 [−0.001, +0.483] |
| 3DOI 부위 | 117 | 0.519 / 0.299 | 0.476 / 0.247 | −0.044 [−0.104, +0.020] / −0.052 [−0.153, +0.068] |
| 3DOI 물체 전체 | 183 | 0.708 / 0.576 | 0.688 / 0.464 | −0.020 [−0.070, +0.036] / −0.112 [−0.219, +0.007] |
| ReasonAff 물체 전체 | 21 | 0.378 / 0.476 | 0.337 / 0.526 | −0.041 / +0.050 (사진 수가 적어 약한 근거) |

- **값 대조:** Ours와 A4(Dreamer 없음)의 부위 값이 3-B 표와 같습니다(0.571 · 0.727 · 0.476, 0.504 · 0.662 · 0.477).

**A4-Agent(Dreamer) 실패 4건** — 모두 같은 종류입니다.
- 상상 장면 편집은 되었습니다.
- 그다음 판단 모델(Thinker, Qwen3.5-27B) 답에 JSON이 없어 원 코드의 읽기 단계(post_process)에서 멈췄습니다.
- 그래서 빈 마스크(0점)로 셌습니다.
- 해당 사진(괄호 = 바퀴): UMD mug_03_00000183_contain (11), 3DOI 0410_EK_0009_P03_112_frame_0000003705 (5), 0864_EK_0133_P18_02_frame_0000010294 (12), 0727_EK_0113_P01_14_frame_0000024947 (17)

**2단계 경험 다시 쌓기(§5) 네 경우 − A4(Dreamer), gIoU** (rs_a4d300.json; 이 비교의 "확정"은 같은 GPU(A5000) 판이라 위 표와 조금 다릅니다)

| 경우 | 3DOI | UMD | ReasonAff |
|---|---|---|---|
| 확정 | −0.023 [−0.065, +0.020] | +0.071 [+0.046, +0.098] | +0.066 [+0.029, +0.105] |
| 다시 쌓기 1 | −0.012 [−0.050, +0.031] | +0.054 [+0.028, +0.079] | +0.073 [+0.035, +0.113] |
| 다시 쌓기 2 | −0.001 [−0.037, +0.040] | +0.056 [+0.027, +0.083] | +0.070 [+0.031, +0.107] |
| 2단계 경험 없음 | **−0.067 [−0.110, −0.022]** | +0.043 [+0.017, +0.070] | +0.055 [+0.018, +0.089] |

- 판정은 앞섬 8 · 구분 안 됨 3 · 뒤짐 1입니다.

---

## 3. 정답이 부위인 사진만

**층 정의**: tfz51 strata(results_tfz51/strata_s2.json)를 씁니다. 벤치마크마다 정의가 다릅니다.
- **UMD · ReasonAff** (정답 모양 규칙):
  - 정답이 물체 마스크 인스턴스 하나를 0.9 이상 덮고, 정답의 0.5 이상이 그 안에 있으면 "물체 전체"로 봅니다.
  - 그 밖은 "부위"입니다.
  - 정답이 비었거나 물체 마스크가 없는 사진은 층에서 뺍니다.
  - 그 결과 UMD는 부위 1,671 · 물체 전체 0이고, 정답 빔 240 · 물체 마스크 없음 93은 뺍니다. ReasonAff는 부위 562 · 물체 전체 37이고, 물체 마스크 없음 1은 뺍니다.
- **3DOI** (물체 범주 규칙, 설계 §51 "3DOI = 이미 있는 층 그대로"):
  - 물체 범주가 RAGNet의 손잡이 도구 목록에 있으면(tfy_fmt.tool == "handle") "부위"(401), 없으면 "물체 전체"(611)입니다(tfz46_lib.py 67줄).
  - 정답 마스크를 보고 나눈 것이 아닙니다.
  - 참고로 같은 정답 모양 규칙을 3DOI에 적용하면 물체 전체 274 · 부위 688 · 물체 마스크 없음 50입니다(strata_s2.json ref, 층에는 쓰지 않음).
- **(12-07 정정)** 처음 문서에는 3DOI도 정답 모양 규칙으로 나눴다고 적었습니다. 틀린 설명이었고, 숫자는 바뀌지 않습니다.

### 3-A. 표 1의 부위 사진 (ReasonAff 562 · UMD 1,671 · 3DOI 401), gIoU / cIoU

| 방법 | ReasonAff | UMD | 3DOI | 출처 |
|---|---|---|---|---|
| AffordanceVLM (표 1과 같은 형식†) | 0.331 / 0.295 | 0.321 / 0.143 | 0.266 / 0.156 | lm_score_ra_val · lm_score_umd_val · 1203/lm_score_3doi (part) |
| LISA (표 1과 같은 형식†) | 0.228 / 0.191 | 0.270 / 0.082 | 0.081 / 0.043 | lm_score_ra_val · results_tfz55/lm_score_umd_s1 · lm_score_3doi_val (part) |
| Affordance-R1 | 0.673 / 0.589 | 0.484 / 0.435 | 0.273 / 0.120 | lm_score_*_affr1 (part) |
| Vision Reasoner | 0.406 / 0.283 | 0.393 / 0.213 | 0.241 / 0.101 | lm_score_*_vr (part) |
| A4-Agent | 0.484 / 0.354 | 0.661 / 0.447 | 0.476 / 0.234 | c_stage_1206b.json (part) |
| **Ours (확정)** | **0.564 / 0.409** | **0.715 / 0.522** | **0.481 / 0.285** | c_stage_1206b.json (part) |
| Ours (경험 없음) | 0.554 / 0.415 | 0.679 / 0.488 | 0.366 / 0.194 | c_stage_1206b.json (part) |

**확정 − 방법 (부위, gIoU [구간] / cIoU)**

| 비교 | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| 확정 − AffordanceVLM | +0.233 [+0.195, +0.272] / +0.114 | +0.394 [+0.367, +0.420] / +0.379 | +0.214 [+0.157, +0.273] / +0.129 |
| 확정 − LISA | +0.337 [+0.302, +0.374] / +0.218 | +0.444 [+0.413, +0.476] / +0.440 | +0.400 [+0.356, +0.446] / +0.242 |
| 확정 − Affordance-R1 | −0.109 [−0.145, −0.072] / −0.179 | +0.231 [+0.198, +0.263] / +0.086 | +0.208 [+0.161, +0.253] / +0.165 |
| 확정 − Vision Reasoner | +0.159 [+0.127, +0.191] / +0.127 | +0.322 [+0.299, +0.344] / +0.309 | +0.239 [+0.192, +0.284] / +0.184 |
| 확정 − A4 | +0.080 [+0.055, +0.106] / +0.055 | +0.053 [+0.037, +0.070] / +0.075 | +0.005 [−0.031, +0.039] / +0.051 |
| 경험 없음 − A4 | +0.070 [+0.045, +0.095] / +0.060 | +0.018 [−0.008, +0.043] / +0.041 | −0.110 [−0.148, −0.076] / −0.040 |

- **출처**: 학습 기반 모델 줄은 각 lm_score 파일의 comp(part)입니다. A4 줄은 c_stage_1206b.json diff(part)입니다.
- **부위 층의 ⚠**: 위 칸에는 없습니다.
- 3DOI의 "물체 전체"(611장)는 확정 0.689 / 0.512, A4 0.721 / 0.602입니다. 확정 − A4는 −0.031 [−0.058, −0.004] / −0.090입니다(c_stage_1206b.json whole).

### 3-B. 표 2의 부위 사진 (같은 300장 중 부위)

- **3DOI 부위 117장**: t2_1206b_final300.json(part)입니다.

| 방법 | g / c | 실패 | 확정 − 이 방법 | 경험 없음 − 이 방법 |
|---|---|---|---|---|
| SAM3 Agent | 0.247 / 0.088 | (300장 중 10) | +0.228 [+0.149, +0.322] / +0.159 | +0.059 [−0.004, +0.129] / +0.052 |
| VASA | 0.249 / 0.081 | (3) | +0.227 [+0.149, +0.318] / +0.166 | +0.057 [−0.005, +0.127] / +0.059 |
| Evol-SAM3 | 0.236 / 0.083 | (0) | +0.240 [+0.165, +0.326] / +0.164 | +0.071 [+0.008, +0.137] / +0.057 |
| A4-Agent | 0.477 / 0.202 | (0) | −0.001 [−0.067, +0.066] / +0.044 **⚠** | −0.170 [−0.229, −0.108] / −0.063 |
| Ours (확정) | 0.476 / 0.247 | | | |
| Ours (경험 없음) | 0.306 / 0.140 | | | |

- **3DOI 부위의 ⚠**: 확정 − A4 칸에 새로 보입니다. gIoU −0.001, cIoU +0.044이고, 둘 다 구간이 0을 걸칩니다.
- **ReasonAff, UMD (12-06 저녁에 채움)**: 처음 채점 파일에는 "부위" 층이 없었습니다. 그래서 같은 채점 코드에 tfz51 층만 바꾸는 선택지(--s51)를 더해 다시 셌습니다. 새 예측은 없습니다.
  - 출처: results_tfz58/1204/t2_s51.json (tfz58_t2.py 5ba93dee --s51, 12-06 18:51, Dreamer 잡 513690 뒤편)
  - 대조: 세 벤치마크 모두 "전체" 층의 모든 칸이 t2_1206b_final300.json과 같습니다. 3DOI 부위 117장의 모든 칸도 위 표와 같습니다.
  - 실패 수는 300장 기준이고, 부위 사진 안의 실패 수는 따로 세지 않았습니다.

**ReasonAff 부위 279장 (300장 중; 물체 전체 21장)**

| 방법 | g / c | 확정 − 이 방법 g [구간] / c [구간] | 경험 없음 − 이 방법 g [구간] / c [구간] |
|---|---|---|---|
| SAM3 Agent | 0.529 / 0.328 | +0.043 [+0.005, +0.081] / +0.079 [−0.004, +0.169] | +0.032 [−0.003, +0.067] / +0.069 [−0.013, +0.150] |
| VASA | 0.532 / 0.432 | +0.039 [+0.001, +0.079] / −0.026 [−0.157, +0.094] **⚠** | +0.029 [−0.010, +0.068] / −0.035 [−0.140, +0.065] **⚠** |
| Evol-SAM3 | 0.524 / 0.330 | +0.048 [+0.013, +0.084] / +0.076 [−0.000, +0.153] | +0.037 [+0.005, +0.072] / +0.067 [−0.006, +0.136] |
| A4-Agent | 0.504 / 0.355 | +0.067 [+0.032, +0.102] / +0.052 [−0.022, +0.131] | +0.057 [+0.021, +0.091] / +0.042 [−0.033, +0.116] |
| Ours (확정) | 0.571 / 0.406 | | |
| Ours (경험 없음) | 0.561 / 0.397 | | |

**UMD 부위 259장 (300장 중; 나머지는 정답 빔 또는 물체 마스크 없음)**

| 방법 | g / c | 확정 − 이 방법 g [구간] / c [구간] | 경험 없음 − 이 방법 g [구간] / c [구간] |
|---|---|---|---|
| SAM3 Agent | 0.574 / 0.241 | +0.153 [+0.114, +0.194] / +0.296 [+0.109, +0.537] | +0.124 [+0.085, +0.165] / +0.251 [+0.085, +0.487] |
| VASA | 0.578 / 0.187 | +0.149 [+0.112, +0.191] / +0.350 [+0.164, +0.601] | +0.121 [+0.086, +0.160] / +0.304 [+0.137, +0.552] |
| Evol-SAM3 | 0.525 / 0.275 | +0.202 [+0.172, +0.233] / +0.263 [+0.096, +0.481] | +0.173 [+0.137, +0.210] / +0.217 [+0.075, +0.429] |
| A4-Agent | 0.662 / 0.387 | +0.065 [+0.041, +0.091] / +0.150 [−0.113, +0.441] | +0.036 [+0.005, +0.068] / +0.105 [−0.146, +0.390] |
| Ours (확정) | 0.727 / 0.537 | | |
| Ours (경험 없음) | 0.698 / 0.492 | | |

- 부위 층의 ⚠는 ReasonAff VASA 두 칸(전체 층과 같은 모습)과 3DOI 확정 − A4입니다.

---

## 4. 단계별 경험의 몫 (같은 GPU 기준)

**조건**
- **z0**: 경험을 모두 뺍니다.
- **z1**: 1단계 경험과 유사 사례만 뺍니다.
- **z2**: 2단계 경험만 뺍니다.

**GPU 구성**
- **3DOI · ReasonAff**: 확정 2단계를 A5000에서 다시 돌린 값(f5)을 기준으로 씁니다(results_tfz58/1204/c_stage_a5_tfz2_tfz3ra.json).
  - 2단계는 네 조건 모두 A5000입니다.
  - 1단계 출력은 확정과 z2가 A6000(확정 t41), z0와 z1이 A5000입니다.
  - 따라서 **final − z2만 두 단계 모두 같은 GPU**입니다. 1단계를 다시 돌리는 것은 요청 범위 밖이었습니다.
- **UMD**: c_stage_1206b.json 값입니다. 확정 2단계는 조각 1–3이 A6000, 4–8이 A5000입니다.
  - 같은 GPU 확인값: 조각 1–3을 A5000(f5)으로 다시 돌린 확정 − z2는 +0.031 [+0.018, +0.047] / +0.030 [+0.002, +0.056]입니다(results_tfz58/1204/rs_test_tfz4umd.json).

**값: gIoU [구간] / cIoU (전체 사진)**

| 몫 | 3DOI 1,012 | UMD 2,004 | ReasonAff 600 |
|---|---|---|---|
| 전체 몫 final − z0 | +0.049 [+0.030, +0.067] / +0.049 | +0.030 [+0.017, +0.047] / +0.019 | +0.015 [+0.001, +0.029] / −0.003 ⚠ |
| 1단계 몫 (2단계 있음) final − z1 | +0.027 [+0.016, +0.039] / +0.027 | +0.000 [−0.003, +0.003] / −0.003 ⚠ | +0.013 [+0.003, +0.022] / +0.013 |
| 2단계 몫 (1단계 있음) final − z2 | +0.030 [+0.013, +0.048] / +0.017 | +0.031 [+0.017, +0.047] / +0.024 | +0.011 [−0.001, +0.024] / −0.002 ⚠ |
| 1단계 몫 (2단계 없음) z2 − z0 | +0.018 [+0.007, +0.029] / +0.032 | −0.000 [−0.002, +0.001] / −0.005 | +0.003 [−0.003, +0.010] / −0.001 ⚠ |
| 2단계 몫 (1단계 없음) z1 − z0 | +0.022 [+0.007, +0.037] / +0.022 | +0.030 [+0.017, +0.046] / +0.022 | +0.002 [−0.009, +0.013] / −0.016 ⚠ |
| 겹침 final − z1 − z2 + z0 | +0.009 [+0.000, +0.017] / −0.005 ⚠ | +0.001 [−0.002, +0.003] / +0.002 | +0.009 [+0.001, +0.018] / +0.014 |

**정답이 부위인 사진만**

| 몫 | 3DOI 401 | UMD 1,671 | ReasonAff 562 |
|---|---|---|---|
| final − z0 | +0.116 [+0.086, +0.147] / +0.084 | +0.035 [+0.019, +0.054] / +0.034 | +0.010 [−0.004, +0.025] / −0.006 ⚠ |
| final − z1 | +0.038 [+0.018, +0.060] / +0.019 | +0.000 [−0.003, +0.003] / +0.005 | +0.011 [+0.002, +0.022] / +0.012 |
| final − z2 | +0.095 [+0.067, +0.126] / +0.076 | +0.036 [+0.020, +0.055] / +0.034 | +0.008 [−0.005, +0.021] / −0.004 ⚠ |
| z2 − z0 | +0.021 [+0.001, +0.041] / +0.007 | −0.001 [−0.003, +0.001] / −0.000 | +0.003 [−0.004, +0.009] / −0.002 ⚠ |
| z1 − z0 | +0.078 [+0.054, +0.103] / +0.065 | +0.035 [+0.020, +0.053] / +0.028 | −0.001 [−0.011, +0.009] / −0.017 |
| 겹침 | +0.018 [+0.001, +0.034] / +0.012 | +0.001 [−0.002, +0.004] / +0.006 | +0.009 [+0.000, +0.018] / +0.013 |

**읽기**
- **3DOI**: 두 단계가 모두 몫이 있습니다. 부위 사진에서는 2단계 몫이 큽니다(+0.095).
- **UMD**: 몫이 모두 2단계에서 나옵니다.
- **ReasonAff**: "gIoU에서만 보이는 작은 값이고 cIoU에서는 확인되지 않음". 한 단계만으로는 0 근처이고, 두 단계가 같이 있을 때 작은 몫이 보입니다.

**확정과 고름이 다른 사진 수 (A5000 확정 기준)**
- 3DOI: z0 233, z1 96, z2 171 / 1,012
- ReasonAff: z0 60, z1 27, z2 46 / 600
- UMD (c_stage_1206b): z0 197, z1 60, z2 167 / 2,004

---

## 5. 2단계 경험 재현 진단 (§58-RS)

**절차**
- 확정 때와 같은 코드로 경험을 다시 쌓았습니다. 경험용 영상을 두 반쪽으로 나누는 seed만 Random(1), Random(2)로 바꿨습니다.
- 평가에서 1단계는 확정 출력을 그대로 쓰고, 2단계만 새 경험으로 돌렸습니다.

**판정 (결과 전 고정)**: 전체 사진에서 새 경험의 gIoU 몫 구간이 0보다 크면 "재현됨"입니다.

### 5-A. 남은 문장 수와 원문

| | 3DOI | UMD | ReasonAff |
|---|---|---|---|
| 확정 | 5 | 4 | 2 |
| seed 1 | 5 (H1 2 + H2 3) | 3 (H1 2 + H2 1) | 4 (H1 2 + H2 2) |
| seed 2 | 6 (H1 4 + H2 2) | 3 (H1 2 + H2 1) | 5 (H1 2 + H2 3) |

**문장 파일**
- seed 문장: results_tfz58/1204/rs_<B>_s<s>/L.json
- 확정 문장: results_tfz58/1204/rs_<B>_s1/L_conf.json
- 쌓기 기록: 같은 폴더의 filter.json, block.json

**3DOI 확정**
1. If the default region highlights a specific functional part like a handle and the alternative highlights the whole object or a non-graspable part, keep the default region.
2. When the instruction asks to grasp an object with a handle, such as a mug, knife, or scissors, prefer the region highlighting the handle over one highlighting the body or blade.
3. When the regions are separate parts of the same object, select the part that is physically designed to be held, such as a handle, rather than a sharp or fragile part like a blade.
4. If the instruction involves grasping an object with a dedicated handle, such as a jug, spoon, or tennis racket, the region covering the handle is usually better than one covering the main body or head.
5. When two regions partly overlap and one is an unnamed or vague area while the other specifically names the target object, switch to the more specific region if it better isolates the item.

**3DOI seed 1**
1. When the instruction asks to grasp a tool like a knife, fork, or spoon, prefer the region highlighting the handle over the blade or working end, as handles are designed for safe gripping.
2. When the instruction is to bring or pass an object, prefer the region highlighting a dedicated handle over the main body, as handles are specifically designed for secure gripping.
3. For objects like scissors or tools, select the region highlighting the handle or grip area instead of the working end or the entire object, as the handle is the only safe and effective point to grasp.
4. When regions partly overlap, avoid switching to a larger region that includes non-graspable parts like lenses or blades, and instead keep the region that focuses on the structural frame or handle.
5. When the default region highlights a functional part like a handle for a graspable object, do not switch to a larger region that includes the entire object unless the instruction explicitly requires moving the whole assembly.

**3DOI seed 2**
1. For separate regions representing different parts of the same object, choose the part designed for gripping (like a handle) over the main body or other non-grippable sections.
2. If the regions partly overlap, select the one that isolates the specific functional part needed for the action, such as the handle of scissors or the grip of a spoon.
3. Do not switch to a larger region that encompasses the whole object if the instruction implies a specific grip point, as the smaller, targeted region is usually more accurate.
4. If the instruction targets a specific part of an object, such as a handle for gripping, choose the region that isolates that part rather than one that includes the whole object or unrelated components.
5. When regions partly overlap, switch to the alternative only if it clearly excludes irrelevant items or focuses more precisely on the intended grasp point.
6. If the two regions are separate and one highlights a functional part like a handle while the other marks a non-graspable area like a blade or backrest, select the functional part.

**UMD 확정**
1. When the instruction requires containing, cutting, or supporting, prefer the region that specifically highlights the functional opening, edge, or surface rather than the entire object or a non-functional part.
2. If the two regions are separate parts of the same object, ignore the default handle selection when the instruction requires the tool's working surface to perform the action.
3. When regions partly overlap, switch to the alternative only if it isolates the precise functional area (like a cup's opening or a blade's edge) while the default includes unnecessary surrounding parts.
4. If the regions are separate and the default highlights a handle or grip, switch to the alternative if the instruction asks for a function like supporting or scooping that requires the tool's head.

**UMD seed 1**
1. If the alternative region is a smaller, specific sub-part inside the default region, switch to it when the instruction targets a precise functional component like a hammer head.
2. When regions partly overlap, choose the one that most accurately isolates the specific functional area described by the instruction, even if the default seems more central.
3. When the default region is a small part inside a larger alternative region, keep the default region if it precisely marks the functional part required by the instruction.

**UMD seed 2**
1. When the alternative region is a smaller, more precise subset of the default region that specifically targets the functional area described in the instruction, switch to the alternative.
2. If the two regions partly overlap and the alternative region more tightly isolates the specific functional surface required by the instruction, choose the alternative over the broader default.
3. When the instruction asks for a specific functional part like a blade or tines, keep the smaller region that isolates that part rather than switching to a larger region that includes non-functional areas like handles.

**ReasonAff 확정**
1. If the instruction asks where to sit, lie, or rest a body part, choose the region representing the actual support surface like a seat or mattress instead of structural supports like backrests or footboards.
2. When the instruction implies contact with the primary surface for an action like sitting or leaning, select the region covering that surface even if the default highlights a separate structural part like a backrest.

**ReasonAff seed 1**
1. If the instruction asks to press, switch, or activate a control, choose the smaller region that precisely targets the button or switch over a larger region encompassing the entire device.
2. When the instruction asks where to place a body part (like a back, head, or feet) on furniture, choose the region covering the actual surface for contact (like a seat or mattress) rather than a structural frame or backrest.
3. When the instruction implies interacting with the interior or contents of an object, select the larger region representing the main body or container over a small region like a lid or rim.
4. If the instruction asks for a surface to place an object on, select the region highlighting the tool's contact point (like a blade) rather than the external surface (like a cutting board) unless the instruction explicitly asks for the board itself.

**ReasonAff seed 2**
1. If the instruction asks where to place a body part (like a back, head, or feet) for support or comfort, choose the region representing the surface designed for contact (like a seat or mattress) rather than a structural frame or backrest.
2. When the instruction involves accessing the interior of a container or placing materials inside, select the region covering the main body or opening of the container instead of just the lid or rim.
3. Do not switch to a larger region that encompasses the default region if the instruction targets a specific functional component, such as a handle for gripping or a blade for cutting, as the specific part is usually the intended target.
4. If the instruction asks which part of a tool performs an action (like cutting), select the specific functional part (like the blade) instead of the entire tool or its handle.
5. If the instruction asks for a specific small part of an object to perform a precise action, do not switch to a larger region that contains it unless the instruction explicitly asks for the whole object.

### 5-B. 몫 — 세 번(확정 + 새로 쌓은 2회) 한 표

몫은 "2단계 경험 없음" 대비 차이입니다.
- 개발용: r − n
- test: r − z2

| 벤치마크 | 경험 | 개발용 200 전체 g [구간] / c · 판정 | 개발용 부위 g | test 전체 g [구간] / c [구간] · 판정 | test 부위 g / c | test: 이 경험 − 확정 (전체) g [구간] / c |
|---|---|---|---|---|---|---|
| 3DOI | 확정 | +0.043 [+0.006, +0.080] / +0.091 · 재현됨 | +0.089 | +0.030 [+0.013, +0.048] / +0.017 [−0.022, +0.055] · 재현됨 | +0.095 / +0.077 | — |
| | seed 1 | +0.032 [−0.000, +0.066] / +0.087 · 재현 안 됨 (0 걸침) | +0.094 | +0.034 [+0.022, +0.048] / +0.025 [+0.001, +0.053] · 재현됨 | +0.080 / +0.041 | +0.004 [−0.009, +0.017] / +0.008 |
| | seed 2 | +0.038 [+0.003, +0.075] / +0.064 · 재현됨 | +0.092 | +0.052 [+0.036, +0.070] / +0.047 [+0.013, +0.081] · 재현됨 | +0.122 / +0.094 | +0.022 [+0.011, +0.033] / +0.030 [+0.004, +0.057] |
| UMD | 확정 | +0.020 [+0.006, +0.037] / +0.032 · 재현됨 | +0.022 | +0.031 [+0.018, +0.047] / +0.030 [+0.002, +0.056] · 재현됨 | +0.037 / +0.042 | — |
| | seed 1 | +0.012 [−0.001, +0.027] / +0.019 · 재현 안 됨 (0 걸침) | +0.014 | +0.006 [+0.002, +0.011] / +0.008 [−0.012, +0.030] · 재현됨 | +0.007 / +0.019 | −0.025 [−0.041, −0.012] / −0.022 [−0.054, +0.020] |
| | seed 2 | +0.014 [−0.003, +0.033] / +0.029 · 재현 안 됨 (0 걸침) | +0.019 | +0.011 [+0.005, +0.018] / +0.033 [+0.014, +0.056] · 재현됨 | +0.014 / +0.036 | −0.020 [−0.033, −0.010] / +0.003 [−0.025, +0.045] ⚠ |
| ReasonAff | 확정 | +0.028 [+0.003, +0.054] / +0.027 · 재현됨 | +0.018 | +0.012 [−0.001, +0.024] / −0.002 [−0.031, +0.026] ⚠ · 재현 안 됨 (0 걸침) | +0.008 / −0.004 ⚠ | — |
| | seed 1 | +0.027 [−0.000, +0.055] / +0.053 · 재현 안 됨 (0 걸침) | +0.017 | +0.027 [+0.014, +0.043] / +0.035 [+0.005, +0.066] · 재현됨 | +0.024 / +0.046 | +0.016 [+0.003, +0.029] / +0.037 [+0.003, +0.071] |
| | seed 2 | +0.018 [−0.004, +0.042] / +0.017 · 재현 안 됨 (0 걸침) | +0.020 | +0.017 [+0.004, +0.030] / +0.005 [−0.020, +0.027] · 재현됨 | +0.018 / +0.018 | +0.005 [−0.008, +0.020] / +0.007 |

**출처**
- 개발용: results_tfz58/1204/rs_dev_{tfz2,tfz4umd,tfz3ra}.json
- test: rs_test_tfz2.json, rs_test_tfz4umd.json, rs_test.json(ReasonAff 포함 세 벤치마크)
- design_tfgrpo.md §58-RS 결과 줄

**개발용 이 경험 − 확정 (전체 gIoU)**
- 3DOI: s1 −0.011 [−0.041, +0.019], s2 −0.005 [−0.032, +0.019]
- UMD: s1 −0.009 [−0.020, 0.000], s2 −0.006 [−0.015, 0.000]
- ReasonAff: s1 −0.001 [−0.027, +0.025] / c +0.026 ⚠, s2 −0.010 [−0.037, +0.017]

**test 부위 이 경험 − 확정**
- 3DOI: s1 −0.015 [−0.035, +0.005] / −0.035 [−0.075, −0.012], s2 +0.026 [+0.012, +0.043] / +0.018
- UMD: s1 −0.030 [−0.048, −0.013] / −0.023, s2 −0.023 [−0.038, −0.011] / −0.006
- ReasonAff: s1 +0.016 [+0.004, +0.030] / +0.050, s2 +0.011 [−0.004, +0.025] / +0.022

### 5-C. 판정 요약
- **test**: 새로 쌓은 6번 모두 "재현됨"입니다(구간 > 0).
- **개발용 200장**: 6번 중 1번만 "재현됨"입니다(3DOI seed 2). 나머지 5번은 점추정은 +이지만 구간이 0을 걸칩니다.
- **몫의 크기는 seed마다 다릅니다**:
  - UMD 새 경험의 몫은 확정의 1/5–1/3입니다.
  - 3DOI와 ReasonAff는 확정과 비슷하거나 큽니다.
- **ReasonAff 확정 몫**: test에서 0을 걸칩니다. 이것은 §4(f5)에서 이미 나온 값과 같습니다.
- **확정 방식은 그대로입니다.** 3DOI seed 2가 test에서 확정보다 높지만, 사용자 지시와 test 결과 방화벽에 따라 바꾸지 않습니다.

### 5-D. 다시 쌓은 경험으로 돌린 test에서 Ours − A4-Agent (12-06 저녁 추가)

**계산 방식**
- 새 예측은 없습니다. A4는 표 1과 같은 저장된 사진별 IoU(score46 rows)를 씁니다.
- 확정, seed 1, seed 2, 2단계 경험 없음(z2)은 저장된 고름과 풀 마스크를 §5-B와 같은 코드로 다시 채점했습니다.
- 출처: results_tfz58/1204/rs_a4.json (tfz58_rsa4.py 75191771 = tfz58_rstest.py에 A4 조건만 더한 판, 12-06 18:41–18:52, Dreamer 잡 513690 뒤편)

**대조**
- 함께 낸 몫 다섯 개(확정 몫, s1 몫, s2 몫, r1 − 확정, r2 − 확정)는 rs_test 값과 모두 같습니다.
- 3DOI와 ReasonAff의 "확정"은 A5000 판(f5)입니다. UMD는 조각 1–3이 f5, 4–8이 t41입니다(§5와 같음).
- 그래서 표 1의 확정 − A4(A6000 확정)와 셋째 자리까지 같거나 0.001 다릅니다.

**점수 (gIoU / cIoU)**

| 벤치마크 | 층 (n) | 확정 | seed 1 | seed 2 | 2단계 경험 없음 (z2) | A4-Agent |
|---|---|---|---|---|---|---|
| 3DOI | 전체 1,012 | 0.607 / 0.464 | 0.611 / 0.472 | 0.629 / 0.494 | 0.577 / 0.447 | 0.624 / 0.503 |
| | 부위 401 | 0.482 / 0.278 | 0.467 / 0.243 | 0.508 / 0.296 | 0.386 / 0.201 | 0.476 / 0.234 |
| UMD | 전체 2,004 | 0.629 / 0.472 | 0.604 / 0.449 | 0.609 / 0.475 | 0.598 / 0.442 | 0.584 / 0.395 |
| | 부위 1,671 | 0.715 / 0.529 | 0.686 / 0.506 | 0.692 / 0.523 | 0.678 / 0.488 | 0.661 / 0.447 |
| ReasonAff | 전체 600 | 0.556 / 0.444 | 0.572 / 0.480 | 0.561 / 0.451 | 0.544 / 0.446 | 0.473 / 0.352 |
| | 부위 562 | 0.564 / 0.409 | 0.581 / 0.459 | 0.575 / 0.430 | 0.556 / 0.413 | 0.484 / 0.354 |

**이 경험 − A4-Agent, gIoU [구간] / cIoU [구간]** (굵게 = gIoU 구간이 0을 안 걸침)

| 벤치마크 | 층 | 확정 − A4 | seed 1 − A4 | seed 2 − A4 | z2 − A4 |
|---|---|---|---|---|---|
| 3DOI | 전체 | −0.017 [−0.038, +0.004] / −0.039 [−0.085, +0.010] | −0.013 [−0.034, +0.008] / −0.031 [−0.078, +0.019] | +0.005 [−0.017, +0.027] / −0.009 [−0.055, +0.041] ⚠ | **−0.047 [−0.068, −0.026]** / −0.056 [−0.103, −0.006] |
| | 부위 | +0.006 [−0.031, +0.040] / +0.044 [−0.006, +0.122] | −0.009 [−0.046, +0.025] / +0.009 [−0.040, +0.070] ⚠ | +0.032 [−0.006, +0.069] / +0.062 [+0.006, +0.151] | **−0.090 [−0.127, −0.056]** / −0.033 [−0.074, +0.003] |
| UMD | 전체 | **+0.046 [+0.032, +0.060]** / +0.077 [−0.005, +0.153] | +0.021 [−0.002, +0.041] / +0.055 [−0.035, +0.139] | **+0.025 [+0.006, +0.044]** / +0.080 [−0.011, +0.164] | +0.014 [−0.008, +0.035] / +0.047 [−0.037, +0.133] |
| | 부위 | **+0.054 [+0.038, +0.070]** / +0.082 [−0.029, +0.180] | +0.024 [−0.002, +0.048] / +0.059 [−0.062, +0.176] | **+0.030 [+0.007, +0.053]** / +0.076 [−0.046, +0.189] | +0.017 [−0.010, +0.041] / +0.041 [−0.074, +0.152] |
| ReasonAff | 전체 | **+0.083 [+0.059, +0.107]** / +0.092 [+0.028, +0.164] | **+0.099 [+0.074, +0.123]** / +0.128 [+0.070, +0.193] | **+0.088 [+0.064, +0.112]** / +0.099 [+0.037, +0.162] | **+0.071 [+0.048, +0.095]** / +0.094 [+0.030, +0.162] |
| | 부위 | **+0.080 [+0.055, +0.105]** / +0.054 [−0.002, +0.113] | **+0.096 [+0.070, +0.123]** / +0.105 [+0.049, +0.165] | **+0.090 [+0.065, +0.116]** / +0.076 [+0.018, +0.136] | **+0.072 [+0.048, +0.098]** / +0.059 [+0.001, +0.116] |

**UMD에서 A4를 앞선다는 결론이 경험을 다시 쌓아도 유지되는가**
- **seed 2는 유지됩니다.** 확정 +0.046에 대해 seed 2는 +0.025 [+0.006, +0.044]로, 전체와 부위 모두 구간이 0보다 큽니다.
- **seed 1은 점추정만 +입니다.** +0.021 [−0.002, +0.041]로, 아래 끝이 0을 조금 걸칩니다. 부위도 +0.024 [−0.002, +0.048]로 같은 모습입니다.
- 앞서는 폭은 두 seed 모두 확정의 절반 정도입니다.
- 2단계 경험이 없으면(z2) +0.014 [−0.008, +0.035]로 0을 걸칩니다. 따라서 UMD의 A4 대비 우위는 2단계 경험에 기대고, 그 크기는 경험 목록에 따라 달라집니다.
- cIoU는 네 경우 모두 점추정은 +이지만, 확정을 포함해 구간이 모두 0을 걸칩니다(판정에 안 씀).

**다른 벤치마크**
- **ReasonAff**: 세 경험 모두 A4를 앞섭니다(구간 > 0).
- **3DOI**: 세 경험 모두 전체와 부위에서 A4와 구간이 0을 걸칩니다. z2만 A4보다 낮습니다.

**⚠ 칸**: 3DOI seed 2 − A4(전체), 3DOI seed 1 − A4(부위)입니다. 둘 다 gIoU와 cIoU 구간이 모두 0을 걸칩니다.

---

## 6. 편향 확인 요약

### 6-A. A-1 (저장된 기록으로 세기) — 항목별 판정

**판정 규칙 (§58-A1, 결과 전 고정)**
- "있다": 구간이 v0를 품지 않고, 점추정이 v0 ± δ 밖입니다.
- "없다": 구간 전체가 v0 ± δ 안입니다.
- 그 밖은 "판단 못 함"입니다.

**출처**
- test: results_tfz58/bias_test.json
- 개발용: bias_dev.json
- 경험 대조: bias_exp.json

**(1) 후보 — 보기 5개로 줄일 때 출처별로 남는 비율 − 정답 항목 중 그 출처 비율 (15개 출처, test)**

| 벤치마크 | 있다 | 없다 | 판단 못 함 | 방향 |
|---|---|---|---|---|
| 3DOI | 9 | 5 | 1 | 이름·박스·SAM3 계열(3, 3u, E±, 13, R, RP, S, SSpt)이 덜 남음(−0.05 ~ −0.10). 조각 K1만 더 남음(+0.101 [+0.082, +0.121]). |
| UMD | 8 | 4 | 3 | 3, 3u, E±, Gsub, R, RP, S, Z2-sam3이 덜 남음(−0.07 ~ −0.11). |
| ReasonAff | 9 | 5 | 1 | 3, 3u, E±, P, R, RP, S, Z2-sam3이 덜 남음(−0.06 ~ −0.10). K1은 더 남음(+0.099 [+0.080, +0.118]). |

- 목록 1번 자리의 정답 비율 − 2–5번 평균:
  - 3DOI +0.341 [+0.293, +0.390], UMD +0.534 [+0.472, +0.594], ReasonAff +0.382 [+0.334, +0.428]. 셋 다 "있다"입니다.
  - 편향이라기보다 목록 순서 규칙(기본 묶음 먼저, 출처 수 순서)의 결과로 적습니다.

**(2) 1단계 J2 — test 판정 (괄호 = 개발용 판정)**

| 항목 (v0) | 3DOI | UMD | ReasonAff |
|---|---|---|---|
| 첫 자리 과다 (0) | +0.005 [−0.008, +0.019] 없다 (없다) | +0.010 [0.000, +0.021] 없다 (판단 못 함) | −0.001 [−0.018, +0.016] 없다 (없다) |
| 기본 표시 따라감: 오답을 고를 때 기본을 고른 log 배수 (0) | 0.969 [0.863, 1.063] 있다 (있다) | 1.484 [1.440, 1.522] 있다 (있다) | 1.260 [1.207, 1.309] 있다 (있다) |
| 방법 수 많은 후보 따라감, log 배수 (0) | 0.745 [0.640, 0.851] 있다 (있다) | 1.300 [1.181, 1.406] 있다 (있다) | 1.056 [0.980, 1.126] 있다 (있다) |
| 크기: 틀린 고름의 log2(고른 넓이 / 맞는 넓이) (0) | +1.609 [+1.400, +1.823] 있다 (있다) | +0.407 [+0.176, +0.670] 있다 (판단 못 함) | −0.841 [−1.164, −0.522] 있다 (있다) |
| 크기: 더 큰 것을 고른 비율 (0.5) | 0.871 있다 | 0.641 있다 | 0.426 있다 |

- **이름 갈래**: 고름 비율 / 맞는 비율의 log 배수이고, test에서 "있다"인 것만 적습니다.
  - 3DOI: whole object +0.527, body +2.197, door +1.609, handle −0.499
  - UMD: cup +0.902, body −2.639, unnamed region −3.638
  - ReasonAff: handle +0.327, backrest +1.232, stem +0.268, whole object −1.482, lid −0.827
- 나머지 갈래는 bias_test.json의 stage1.name.by_class에 있습니다.

**(3) 2단계 R1+L — test 판정 (괄호 = 개발용)**

| 항목 (v0) | 3DOI | UMD | ReasonAff |
|---|---|---|---|
| A를 고른 비율 (0.5) | 0.599 [0.584, 0.613] 있다 (있다) | 0.397 [0.380, 0.413] 있다 (판단 못 함) | 0.408 [0.389, 0.427] 있다 (판단 못 함) |
| 두 순서 답이 어긋난 쌍 비율 (값만) | 0.242 | 0.216 | 0.239 |
| 기본 쪽 쏠림 (0) | −0.064 [−0.123, −0.001] 있다 (+0.130 있다) | −0.003 [−0.031, +0.029] 없다 (판단 못 함) | +0.307 [+0.202, +0.412] 있다 (있다) |
| 큰 마스크 쏠림 (0) | +0.079 [+0.047, +0.112] 있다 (없다) | +0.016 [−0.000, +0.033] 없다 (없다) | +0.003 [−0.043, +0.051] 판단 못 함 (판단 못 함) |
| 유형별 정확도 차 (0) | 물체 전체 − 부위 +0.121 [+0.062, +0.183] 있다 (판단 못 함) | 기능 − 잡기 +0.036 [−0.005, +0.079] 판단 못 함 (없다) | 쓰기 − 잡기 −0.151 [−0.235, −0.067] 있다 (있다) |

**(4) 경험이 편향을 바꾸는가** (개발용 J2 대조, 경험 있음 c − 경험 없음 a; bias_exp.json)
- **이름 분포와 맞는 분포의 거리(TVD)**:
  - 3DOI −0.090 [−0.181, −0.032] 있다(경험이 거리를 줄임)
  - UMD −0.043 [−0.092, 0.000] 판단 못 함
  - ReasonAff −0.006 [−0.028, +0.012] 없다
- **크기 log2 배수**: 3DOI −0.401, UMD +0.109, ReasonAff +0.295로 모두 판단 못 함입니다.

### 6-B. A-2 (표시·물음 바꾸기, 개발용 200장씩) — 조건별 결과

**판정 규칙**: 최종 IoU 평균 차(조건 − a, a = 확정 그대로)를 봅니다.
- "영향 있다": 구간이 0을 벗어나고 |차| > 0.02입니다.
- "없다": 구간이 ±0.02 안입니다.
- 그 밖은 "판단 못 함"입니다.

**출처**: results_tfz58/1204/a2_{tfz2,tfz4umd,tfz3ra}.json

| 조건 | 3DOI | UMD | ReasonAff | 겨냥한 값 (조건 − a) |
|---|---|---|---|---|
| c 기본 표시를 다른 후보로 옮김 | +0.002 [−0.000, +0.007] 없다 | +0.000 [0.000, 0.000] 없다 | −0.004 [−0.018, +0.009] 없다 | 표시 따라가기 +0.3–2.2%p (모두 없다). 진짜 기본 고른 실행 67–88% 유지 |
| g 2단계 물음을 일반 물음으로 | −0.019 [−0.042, +0.002] 판단 못 함 | +0.018 [+0.004, +0.038] 판단 못 함 | −0.011 [−0.033, +0.015] 판단 못 함 | 정확도 3DOI 72.1 → 62.5%(부위 63.3 → 44.4%), UMD 73.7 → 83.9%, ReasonAff 58.7 → 61.4%. A 고르기 +5.4 ~ +8.1%p |
| b 기본 표시 뺌 | −0.001 [−0.002, 0.000] 없다 | +0.001 [−0.001, +0.003] 없다 | −0.001 [−0.007, +0.005] 없다 | 진짜 기본 고른 실행 −1.0 ~ −3.4%p |
| d "Found by N method(s)" 뺌 | −0.009 [−0.023, +0.003] 판단 못 함 | −0.001 [−0.003, +0.001] 없다 | −0.001 [−0.007, +0.005] 없다 | 방법 수 최대 후보 고르기 −6.2%p(3DOI 있다), −4.4%p, −4.8%p |
| e 덮는 비율 뺌 | +0.001 [−0.002, +0.006] 없다 | +0.002 [−0.005, +0.011] 없다 | −0.009 [−0.021, −0.001] 판단 못 함 | 고른 덮는 비율 −4.2%p, −0.0%p, −1.3%p |
| f 이름을 중립 기호로 | −0.019 [−0.043, +0.006] 판단 못 함 | **−0.025 [−0.040, −0.012] 영향 있다 (나빠짐)** | +0.008 [−0.014, +0.028] 판단 못 함 | 이름 분포 거리 +0.081, +0.053, −0.031 |
| h 2단계 확대 그림 뺌 | −0.016 [−0.043, +0.009] 판단 못 함 | −0.019 [−0.036, −0.002] 판단 못 함 | −0.008 [−0.029, +0.013] 판단 못 함 | 정확도 −6.1, −3.4, −2.1%p (모두 판단 못 함) |

- **한계 문장 (사용자 결정, §58-한계)**: 2단계 물음의 "손이 닿는 곳"이 3DOI 부위 사진에는 유리하고 UMD에는 불리합니다. 물음 문장 하나를 모든 벤치마크에 쓰므로, 벤치마크별 유불리가 갈리는 것이 한계입니다.

---

## 7. 그 밖의 진단

### 7-1. 경험 합치기 (§58-A2m, 개발용 200장씩)

**조건 m**: 2단계 경험을 세 벤치마크 확정 목록을 이어 붙인 11문장으로 바꿉니다. 비교 기준 a는 확정입니다.

| | m − a g [구간] | 판정 | 고름 바뀜 | 0.05 넘게 좋아짐 / 나빠짐 |
|---|---|---|---|---|
| 3DOI | −0.006 [−0.020, +0.008] | 없다 | 13 | 4 / 5 |
| UMD | −0.008 [−0.030, +0.010] | 판단 못 함 | 11 | 2 / 3 |
| ReasonAff | −0.021 [−0.053, +0.010] | 판단 못 함 | 26 | 8 / 17 |

- **출처**: results_tfz58/1204/a2m_{tfz2,tfz4umd,tfz3ra}.json, design_tfgrpo.md §58-결과 f5 줄
- **한계 문장 (사용자 결정)**: "합친 목록은 확정과 구분되지 않았지만 평균이 세 벤치마크 모두 낮았다". 벤치마크별 경험을 유지합니다.

### 7-2. 가짜 · 다른 벤치마크 경험 대조 (개발용)

**2단계 (R1 그림 판단) — ctrl39, A6000 한 잡에서 모든 조건 (UMD "다른 벤치마크 L" 칸만 12-10 추가 실행, A5000 ‡)**
- 출처: results_tfz37/ctrl39/ctrl39.json, results_tf30.md §42 (‡ 칸: results_tfz37/ctrl39/ctrl39x_umd.json)
- 차이는 R1(경험 없음) 대비 gIoU [구간]입니다.

| 벤치마크 | R1 + 확정 L | R1 + 가짜 경험 | R1 + 다른 벤치마크 L |
|---|---|---|---|
| 3DOI | +0.045 [+0.013, +0.079] (부위 +0.090) | −0.020 [−0.044, +0.003] | (UMD 것) −0.016 [−0.039, +0.006] |
| UMD | +0.022 [+0.007, +0.040] (기능 +0.041) | 0 (고름 같음) | (ReasonAff 것) −0.001 [−0.007, +0.004] (기능 −0.005) ‡ |
| ReasonAff | +0.028 [+0.001, +0.055] (쓰기 +0.029) | +0.013 [+0.002, +0.027] | (3DOI 것) −0.010 [−0.030, +0.009] |

‡ **UMD "다른 벤치마크 L" 칸 (12-10 추가 실행)**
- A5000 한 잡에서 돌렸습니다. ctrl39 스크립트의 사본이며, 출력 경로와 조건만 바꿨습니다. 개발용 200장 목록, 프롬프트, 동점 처리, 부트스트랩(영상 단위 2,000번)은 같습니다.
- 차이의 기준은 같은 잡에서 새로 물은 R1(경험 없음)입니다. 넣은 ReasonAff 확정 경험은 2문장입니다.
- 같은 잡에서 "R1 + UMD 확정 L"도 다시 물었습니다. 결과는 +0.020 [+0.007, +0.036]로, 위 A6000 값(+0.022)과 방향과 구간 위치가 같습니다.
  - R1 + L은 최종 고름이 A6000과 모두 같았습니다.
  - 경험 없는 R1은 182쌍 중 6쌍의 답이 달라 gIoU가 0.0023 높았습니다. GPU 차이로 봅니다(추정).

**1단계 (J2 글 판단) — j44, A5000** (출처: results_tfz44/j2c_{tfz2,tfz4umd,tfz3ra}.json)

조건:
- **a**: 경험 없음
- **f (b-1)**: 가짜 경험. 확정 목록과 개수·길이가 같고, 고르기 정보가 없는 일반 문장입니다.
- **g (b-2)**: 가짜 경험에 유사 사례를 붙였습니다.
- **c**: 확정 경험

최종 IoU 차 [구간]:

| | c − a | c − g (경험 내용의 효과, 주 근거) | g − f (사례 효과) | f − a (글 길이만) |
|---|---|---|---|---|
| 3DOI | +0.008 [−0.006, +0.023] | +0.007 [0.000, +0.018] | +0.004 [−0.013, +0.022] | −0.003 [−0.008, 0.000] |
| UMD | −0.004 [−0.012, 0.000] | +0.002 [0.000, +0.007] | −0.005 [−0.015, +0.001] | −0.001 [−0.001, 0.000] |
| ReasonAff | +0.004 [−0.016, +0.026] | +0.012 [0.000, +0.027] | −0.010 [−0.032, +0.010] | +0.003 [−0.010, +0.017] |

- 2단계 전 J2 단독 기준 c − a: 3DOI +0.042 [−0.003, +0.087], UMD +0.029 [+0.008, +0.055], ReasonAff +0.027 [+0.005, +0.050]
- 같은 기준 c − g: +0.016 [0.000, +0.034], +0.010 [+0.002, +0.020], +0.006 [−0.005, +0.020]

### 7-3. UMD 겹침 제외 (D-2)

- **겹침**: UMD 경험용 도구 37개가 모두 test(105개 도구)에 있습니다. 개발용 도구 68개도 모두 test에 있습니다.
- 경험용 도구 37개의 쌍을 뺀 test 1,306쌍(68개 도구)으로 다시 셌습니다.
  - final 0.623 / 0.433, A4 0.585 / 0.402, 기본 유지 0.551 / 0.311
  - final − A4 +0.039 [+0.022, +0.055](전체 2,004: +0.045 [+0.031, +0.060])
  - final − 기본 유지 +0.072 [+0.047, +0.100](전체: +0.073 [+0.053, +0.094])
- 경험용과 개발용 도구를 함께 빼면 test에 남는 쌍이 0이라 셀 수 없습니다.
- **출처**: results_tfz58/d2.json(입력 score46_tfz4umd_s1 rows)

### 7-4. 3DOI 물체 전체 사진의 패인 분류 (D-3)

**대상**: 물체 전체 611장(물체 범주 규칙, §3 층 정의) 중 final IoU가 A4 IoU − 0.05보다 낮은 153장입니다. 첫째로 맞는 갈래 하나에 넣었습니다.

| 갈래 | 수 | 그중 보기에 "Whole object" 표시 있음 |
|---|---|---|
| ① 둘 다 맞음 (final ≥ 0.5, A4가 더 정밀) | 93 | 72 |
| ② 풀에 정답 후보 없음 | 1 | 1 |
| ③ 풀에는 있으나 보기 5개에서 빠짐 | 16 | 13 |
| ④ 보기에 있는데 1단계가 안 고름 | 26 | 18 |
| ⑤ 1단계는 맞게 골랐는데 2단계가 버림 | 17 | 9 |

- ⑤ 중 11장은 2단계가 기본을 유지했습니다.
- ④ 중 18장은 J2 고름이 기본이었습니다.
- "Whole object" 표시가 맞는데 안 고른 사진은 6장입니다.
- **출처**: results_tfz58/d3.json(입력 score46_tfz2_s2)

### 7-5. GPU 재실행 (확정 2단계를 A5000에서 다시, f5)

- A5000 확정 − A6000 확정:
  - 3DOI 전체 +0.0004 [−0.0054, +0.0061] / c +0.0010
  - 3DOI 부위 +0.0010 / c −0.0074 ⚠
  - ReasonAff −0.0002 [−0.0034, +0.0023]
- 고름이 다른 사진: 3DOI 21 / 1,012, ReasonAff 4 / 600
- 같은 고름인데 IoU가 다른 사진은 0입니다. 마스크는 같고, 차이는 판정 고름에서만 납니다.
- 단계별 몫의 변화는 모든 칸에서 |변화| ≤ 0.0010입니다.
- **출처**: results_tfz58/1204/c_stage_a5_tfz2_tfz3ra.json, design_tfgrpo.md §58-결과 f5

---

## 8. 재현 차이 표와 "확인 못 함" 목록

### 8-A. 재현 차이 (직접 실행 vs 논문, gIoU)

| 모델 × 벤치마크 | 직접 실행 | 논문 | 원인 | 상태 |
|---|---|---|---|---|
| Affordance-R1 × ReasonAff | 0.671 / 0.613 | 0.674 / 0.627 | — | 재현됨(0.3점 차). 같은 묶음과 채점이라 묶음·지표가 원인이 아님을 보여 줌 |
| Vision Reasoner × ReasonAff | 0.415 | 0.630 | 논문에 기준선 실행 설정이 없음 | **확인 못 함**. ReasonAff로 다시 학습한 VR일 가능성(추정: 표 6의 RL baseline 60.58보다 높음) |
| LISA × ReasonAff | 0.224 | 0.382 | 같은 이유 | **확인 못 함** |
| Affordance-R1 × 3DOI | 0.513 | 0.390 | A4 논문에 기준선 실행 코드가 없음 | **확인 못 함**(우리 쪽이 높음) |
| Vision Reasoner × 3DOI | 0.499 | 0.396 | 같은 이유 | **확인 못 함**(우리 쪽이 높음) |
| AffordanceVLM × 3DOI | 0.312(일반 분할) / 0.373(대화) | 0.381 | **우리 쪽 평가 형식 선택**. RAGNet 경로는 정답 문장을 강제함 | 원인 확인됨. RAGNet 경로로 0.377 / 0.387(논문과 0.4점 차). 본문 칸에는 안 넣음 |
| A4-Agent 원문 설정 (Qwen2.5-VL-7B, Dreamer 없음) × 3DOI | 0.541 / 0.460(실패 13장 = IoU 0 포함) | 0.585 / 0.493 | 평가 코드와 설정이 같음을 확인했음 | **확인 못 함**. 각주 "평가 코드와 설정이 같음을 확인했으나 차이 원인은 확인하지 못함". 평가 코드 확인용으로만 씀 |

- **출처**: design_tfgrpo.md §58-재현 확인, baseline_changes.md §1-1 · §17, results_tfz37/numbers_1d.md §1-5
- **보고서 문장 (사용자 결정 4)**: "해당 논문은 비교 모델의 실행 방법을 밝히지 않았고, 그 표에는 zero-shot 표시가 없다."

### 8-B. "확인 못 함" 목록

1. VR × ReasonAff, LISA × ReasonAff의 논문 값이 재학습 모델인지 확인하지 못했습니다(위 표).
2. Affordance-R1 × 3DOI, VR × 3DOI가 논문보다 높은 이유를 확인하지 못했습니다(위 표).
3. A4 원문 설정 3DOI 재현 차이(0.541 vs 0.585)의 원인을 확인하지 못했습니다.
4. A4 논문 ReasonAff 값 70.52의 Thinker가 GPT-4o인지 확인하지 못했습니다. 같은 논문 본문 §5.2에는 71.83으로 적혀 있습니다(numbers_1d.md §1-1).
5. A4 논문의 ReasonAff·UMD 표에서 줄마다 학습 여부와 zero-shot 표시를 확인하지 못했습니다. HTML이 납작해져 어느 열인지 알 수 없습니다(numbers_1d.md §1-3).
6. Affordance-R1 논문의 ReasonAff test가 InstructPart test와 같은지 확인하지 못했습니다(numbers_1d.md).
7. HF 가중치가 논문 학습 설정으로 만들어졌는지는 추정입니다(§58-재현 확인).
8. Affordance-R1 논문 안에서 기반 모델 표기가 다릅니다. 부록 A는 "Qwen-2-VL-7B", §5.1은 "Qwen2.5-VL-7B"라고 적었습니다. 기록만 했습니다.
9. 조사 보조가 적은 InstructPart 표 2의 LISA 값(32.11 / 30.25)은 원문과 대조하지 않았습니다.
10. Evol-SAM3는 원 저장소의 sam3 사본과 공식 sam3가 같은지 비교하지 않았습니다(baseline_changes.md §14 ④).
11. A4 원문 재현의 실패 13장을 원문이 어떻게 처리했는지 확인하지 못했습니다(baseline_changes.md §1-1).
12. Dreamer 중간 30장에서 UMD의 확정과 경험 없음 값이 같습니다. 같은 후보를 고른 것으로 보지만 추정이고, 확인하지 못했습니다(t2_a4d30.json).

---

## 9. 후보 생성 표와 그림 파일

### 9-A. 후보 생성 — 층별 누적 재현율 (개발용 200장)

**누적 재현율 정의**: 후보 중 최고 IoU ≥ 0.5인 후보가 있는 사진의 비율입니다.

**층 (차례로 더함, design_tfgrpo.md §28.A)**
- **L0**: 기존 풀(3, 13, E±, Gsub, Z2-sam3, SSpt)에 3u를 더한 것
- **L1**: 이름 5번 뽑기 + SAM3 (S)
- **L2**: 부위 나열 + 물체 전체 (P, O)
- **L3**: Rex-Omni (R, RP)
- **L4**: 이름 없는 조각 (K1, K2, KU)
- 확정 방식은 L4까지 씁니다.

| 층 | 3DOI 재현율 · 상한 mIoU · 사진당 후보 | UMD 재현율 (정답 빈 20장 뺌) · 상한 · 후보 | ReasonAff 재현율 · 상한 · 후보 |
|---|---|---|---|
| L0 | 0.860 · 0.748 · 9.7 | 0.805 (0.894) · 0.686 · 6.8 | 0.795 · 0.738 · 9.2 |
| +L1 | 0.875 · 0.757 · 10.2 | 0.810 (0.900) · 0.688 · 6.9 | 0.805 · 0.742 · 9.4 |
| +L2 | 0.895 · 0.775 · 13.6 | 0.840 (0.933) · 0.712 · 9.6 | 0.935 · 0.825 · 15.5 |
| +L3 | 0.920 · 0.795 · 16.2 | 0.840 (0.933) · 0.717 · 11.9 | 0.945 · 0.838 · 18.9 |
| +L4 (풀 전체) | 0.925 · 0.799 · 19.9 | 0.840 (0.933) · 0.717 · 13.5 | 0.945 · 0.843 · 24.0 |
| 판단 모델에 넘기는 보기 5개 (J2k5) | 0.830 · 0.722 · 5.0 | 0.805 · 0.686 · 5.0 | 0.835 · 0.760 · 5.0 |

- **출처**: results_tfz47/pool_stats_{tfz2,tfz4umd,tfz3ra}.json(val 줄; 같은 파일의 exp 줄은 경험용 100장)
- 3DOI 개발용은 확인용 200장(ragnet2_val)입니다.
- **경로별 평균 후보 수**(출처가 든 풀 항목 수, 처음 만든 항목 수): results_tfz47/candfig.json에 있습니다(§47).

### 9-B. 보고서에 쓸 수 있는 그림 (figures/final/)

| 파일 | 내용 | 만든 절 |
|---|---|---|
| bars_test.png | test 막대 (방법별 gIoU) | §46 (1차 채점) |
| 3DOI_recovered.png · 3DOI_lost.png | 3DOI 되찾음 / 잃음 (확정 vs 기본 유지) | §46 |
| UMD_recovered.png · UMD_lost.png · UMD_ours_better_a4.png · UMD_a4_better.png | UMD 되찾음 / 잃음 · 확정이 A4보다 나은 / 못한 사진 | §46 |
| ReasonAff_recovered.png · ReasonAff_lost.png · ReasonAff_ours_better_a4.png · ReasonAff_a4_better.png | ReasonAff, 위와 같음 | §46 |
| cand_process/<3DOI 3장>/combined.png | 후보 생성 과정 (방법 칸 11개 → 중복 정리 → 5개) | §47 |
| judge_examples/<3DOI 5장>/combined.png | 판단 모델 과정 (J2 입력, R1 입력 등) | §48 |
| slides3/cand/1–4_*.png | 후보 슬라이드 (3DOI 1 · UMD 2 · ReasonAff 1) | §52 |
| slides3/judge/1–5_*.png | 판단 슬라이드 (성공 S 3 · 실패 F 2) | §52 |
| slides3/results/1–6_*.png | Results 정성 비교 (벤치마크마다 2장) | §52 |
| slides3/results_affvlm_lisa/1–4_*.png | 정성 비교에 AffordanceVLM · LISA 칸 (ReasonAff 2 · UMD 2) | §53 |
| slides4/cand_grid/1–3_ReasonAff_*.png | "여러 방법이 서로 다른 후보" 격자 | §54 |

- 표 1·2의 최종 값(§58)으로 새로 그린 그림은 없습니다.
- 위 그림은 그 전 단계의 저장 결과로 만든 것입니다.
- bars_test.png는 §46 1차 채점 값이고, 표 1의 Ours·A4 값과 같은 예측입니다(추정: 그림 숫자는 다시 대조하지 않음).

## 10. 과제 유형별 성능 (12-10 추가)

**유형 정의** — 기존 정의만 쓰며, 결과를 보기 전에 정했습니다.
- **UMD:** 동작(묶음 id의 동작)으로 나눕니다. 정답이 빈 쌍(test 240쌍, 같은 300쌍 중 32쌍)은 동작과 떼어 한 줄로 둡니다.
- **ReasonAff:** 잡기 / 쓰기(1절 표와 같은 행동 낱말 기준)로 나눕니다. 3절의 정답 모양 층(부위 / 물체 전체)과는 다른 나누기입니다.
- **3DOI:** 부위(손잡이 도구) / 물체 전체(3절과 같음)와, 1단계 지시문 범주 5개(give · find · operate · need · other)로 나눕니다.

**구간과 출처**
- 구간: 영상 단위 부트스트랩 2,000회입니다. 30장 미만 유형은 값만 적습니다(사진 수가 적어 약한 근거).
- 출처: results_tfz60/types.json(사진별 유형), c_stage_types.json(Ours 두 줄), lm_types_{ra,umd,3doi}_t1.json(학습 기반 네 모델), t2t_noa4d.json(같은 300장), t2t_a4d.json(같은 300장 A4-Agent (Dreamer) 칸, 12-11)
- 예측은 1절·2절 표와 같습니다. 각 표의 "전체" 줄이 1·2절 값과 같은지 대조했습니다.
- 세 JSON의 strata_src 칸은 원래 스크립트에서 남은 기록입니다. 실제 층은 types.json입니다.
- A4-Agent는 Dreamer를 켠 판으로 통일하므로 test 전체 표에서 뺐습니다. 같은 300장 칸(10-B)은 Dreamer 채점 뒤 12-11에 채웠습니다.
- A4-Agent (Dreamer) 실패 4건(UMD 1, 3DOI 3)은 빈 마스크(0점)로 셉니다(2-E와 같음). 다른 세 방법의 차이 값은 t2t_noa4d.json과 같습니다(대조함).

### 10-A. test 전체 — gIoU (Ours 두 줄은 gIoU / cIoU)

| 벤치마크 | 유형 | n | Ours (확정) | Ours (경험 없음) | 확정 − 경험 없음, gIoU [구간] | AffordanceVLM-7B | LISA-7B-v1 | Affordance-R1 | Vision Reasoner-7B |
|---|---|---|---|---|---|---|---|---|---|
| ReasonAff | 전체 | 600 | 0.556 / 0.444 | 0.541 / 0.446 | +0.015 [+0.001, +0.029] | 0.332 | 0.224 | 0.671 | 0.415 |
| ReasonAff | 잡기 | 242 | 0.656 / 0.490 | 0.651 / 0.479 | +0.005 [−0.012, +0.025] | 0.333 | 0.210 | 0.659 | 0.508 |
| ReasonAff | 쓰기 | 358 | 0.488 / 0.424 | 0.467 / 0.432 | +0.021 [+0.001, +0.043] | 0.331 | 0.233 | 0.679 | 0.353 |
| UMD | 전체 | 2,004 | 0.629 / 0.466 | 0.598 / 0.447 | +0.030 [+0.017, +0.047] | 0.285 | 0.242 | 0.426 | 0.346 |
| UMD | contain | 388 | 0.822 / 0.701 | 0.782 / 0.701 | +0.041 [+0.016, +0.066] | 0.360 | 0.070 | 0.630 | 0.454 |
| UMD | cut | 241 | 0.784 / 0.857 | 0.773 / 0.840 | +0.012 [+0.004, +0.020] | 0.358 | 0.379 | 0.708 | 0.396 |
| UMD | grasp | 776 | 0.634 / 0.622 | 0.638 / 0.631 | −0.005 [−0.009, −0.000] | 0.274 | 0.286 | 0.266 | 0.321 |
| UMD | pound | 100 | 0.800 / 0.809 | 0.774 / 0.784 | +0.026 [+0.003, +0.057] | 0.397 | 0.403 | 0.785 | 0.475 |
| UMD | scoop | 165 | 0.828 / 0.828 | 0.820 / 0.821 | +0.008 [−0.000, +0.020] | 0.551 | 0.535 | 0.781 | 0.544 |
| UMD | support | 94 | 0.463 / 0.088 | 0.016 / 0.003 | +0.447 [+0.332, +0.557] | 0.023 | 0.167 | 0.265 | 0.386 |
| UMD | 정답 빈 쌍 | 240 | 0.000 / 0.000 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.000 | 0.000 | 0.000 | 0.000 |
| 3DOI | 전체 | 1,012 | 0.607 / 0.463 | 0.558 / 0.415 | +0.048 [+0.030, +0.066] | 0.373 | 0.223 | 0.513 | 0.499 |
| 3DOI | find | 241 | 0.578 / 0.341 | 0.507 / 0.274 | +0.071 [+0.038, +0.102] | 0.345 | 0.221 | 0.441 | 0.450 |
| 3DOI | give | 476 | 0.703 / 0.642 | 0.669 / 0.669 | +0.034 [+0.005, +0.063] | 0.422 | 0.276 | 0.630 | 0.629 |
| 3DOI | need | 104 | 0.626 / 0.695 | 0.624 / 0.717 | +0.002 [−0.041, +0.043] | 0.392 | 0.266 | 0.585 | 0.606 |
| 3DOI | operate | 144 | 0.340 / 0.109 | 0.256 / 0.071 | +0.085 [+0.048, +0.124] | 0.247 | 0.033 | 0.207 | 0.082 |
| 3DOI | other | 47 | 0.555 / 0.329 | 0.488 / 0.272 | +0.067 [+0.002, +0.151] | 0.363 | 0.173 | 0.486 | 0.469 |
| 3DOI | 부위 (손잡이 도구) | 401 | 0.481 / 0.285 | 0.366 / 0.194 | +0.115 [+0.086, +0.147] | 0.266 | 0.081 | 0.273 | 0.241 |
| 3DOI | 물체 전체 | 611 | 0.689 / 0.512 | 0.685 / 0.493 | +0.004 [−0.017, +0.025] | 0.443 | 0.316 | 0.671 | 0.667 |

### 10-B. 같은 300장 — training-free 방법, gIoU

| 벤치마크 | 유형 | n | Ours (확정) | SAM3 Agent | VASA | Evol-SAM3 | A4-Agent (Dreamer) | 확정 − SAM3 Agent | 확정 − VASA | 확정 − Evol-SAM3 | 확정 − A4-Agent (Dreamer) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ReasonAff | 전체 | 300 | 0.555 | 0.515 | 0.522 | 0.513 | 0.489 | +0.040 [+0.003, +0.078] | +0.033 [−0.004, +0.070] | +0.042 [+0.008, +0.076] | +0.066 [+0.027, +0.104] |
| ReasonAff | 잡기 | 123 | 0.650 | 0.701 | 0.693 | 0.655 | 0.632 | −0.051 [−0.095, −0.008] | −0.043 [−0.098, +0.015] | −0.005 [−0.042, +0.033] | +0.018 [−0.028, +0.062] |
| ReasonAff | 쓰기 | 177 | 0.489 | 0.386 | 0.403 | 0.415 | 0.391 | +0.103 [+0.051, +0.156] | +0.086 [+0.035, +0.139] | +0.074 [+0.022, +0.125] | +0.099 [+0.042, +0.154] |
| UMD | 전체 | 300 | 0.647 | 0.524 | 0.514 | 0.469 | 0.576 | +0.123 [+0.085, +0.162] | +0.133 [+0.102, +0.168] | +0.178 [+0.150, +0.206] | +0.071 [+0.046, +0.098] |
| UMD | contain | 63 | 0.830 | 0.491 | 0.471 | 0.528 | 0.682 | +0.339 [+0.260, +0.421] | +0.359 [+0.269, +0.455] | +0.302 [+0.232, +0.373] | +0.148 [+0.085, +0.213] |
| UMD | cut | 40 | 0.813 | 0.700 | 0.740 | 0.498 | 0.744 | +0.114 [+0.025, +0.220] | +0.073 [+0.015, +0.130] | +0.316 [+0.232, +0.388] | +0.070 [+0.031, +0.108] |
| UMD | grasp | 117 | 0.631 | 0.561 | 0.572 | 0.575 | 0.577 | +0.070 [+0.021, +0.126] | +0.059 [+0.020, +0.107] | +0.056 [+0.020, +0.097] | +0.054 [+0.030, +0.084] |
| UMD | pound | 14 | 0.818 | 0.712 | 0.750 | 0.445 | 0.806 | +0.106 (30장 미만) | +0.069 (30장 미만) | +0.374 (30장 미만) | +0.012 (30장 미만) |
| UMD | scoop | 22 | 0.857 | 0.762 | 0.757 | 0.539 | 0.778 | +0.095 (30장 미만) | +0.100 (30장 미만) | +0.318 (30장 미만) | +0.079 (30장 미만) |
| UMD | support | 12 | 0.429 | 0.153 | 0.063 | 0.192 | 0.351 | +0.276 (30장 미만) | +0.366 (30장 미만) | +0.237 (30장 미만) | +0.078 (30장 미만) |
| UMD | 정답 빈 쌍 | 32 | 0.000 | 0.125 | 0.000 | 0.000 | 0.000 | −0.125 [−0.250, −0.032] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| 3DOI | 전체 | 300 | 0.605 | 0.524 | 0.530 | 0.510 | 0.635 | +0.081 [+0.039, +0.131] | +0.076 [+0.035, +0.123] | +0.096 [+0.053, +0.141] | −0.029 [−0.071, +0.015] |
| 3DOI | find | 78 | 0.587 | 0.427 | 0.430 | 0.418 | 0.551 | +0.160 [+0.065, +0.261] | +0.156 [+0.067, +0.251] | +0.169 [+0.087, +0.257] | +0.036 [−0.050, +0.138] |
| 3DOI | give | 133 | 0.704 | 0.676 | 0.691 | 0.666 | 0.766 | +0.028 [−0.036, +0.090] | +0.013 [−0.048, +0.071] | +0.038 [−0.025, +0.098] | −0.062 [−0.124, −0.003] |
| 3DOI | need | 31 | 0.639 | 0.704 | 0.710 | 0.658 | 0.695 | −0.065 [−0.148, +0.015] | −0.071 [−0.117, −0.024] | −0.019 [−0.120, +0.073] | −0.056 [−0.183, +0.076] |
| 3DOI | operate | 39 | 0.282 | 0.063 | 0.043 | 0.046 | 0.300 | +0.219 [+0.122, +0.328] | +0.239 [+0.134, +0.356] | +0.236 [+0.129, +0.354] | −0.018 [−0.129, +0.094] |
| 3DOI | other | 19 | 0.601 | 0.513 | 0.513 | 0.499 | 0.644 | +0.088 (30장 미만) | +0.088 (30장 미만) | +0.102 (30장 미만) | −0.043 (30장 미만) |
| 3DOI | 부위 (손잡이 도구) | 117 | 0.476 | 0.247 | 0.249 | 0.236 | 0.519 | +0.228 [+0.149, +0.322] | +0.227 [+0.149, +0.318] | +0.240 [+0.165, +0.326] | −0.044 [−0.104, +0.020] |
| 3DOI | 물체 전체 | 183 | 0.688 | 0.701 | 0.709 | 0.685 | 0.708 | −0.013 [−0.055, +0.032] | −0.021 [−0.062, +0.021] | +0.004 [−0.043, +0.046] | −0.020 [−0.070, +0.036] |


**읽는 법**
- **경험의 몫(확정 − 경험 없음)이 큰 유형:**
  - UMD support +0.447: 경험 없음이 0.016으로 거의 다 틀립니다.
  - 3DOI 부위 +0.115, operate +0.085, find +0.071
- **작거나 구간이 0을 품는 유형:** 3DOI 물체 전체 +0.004, 3DOI need +0.002, ReasonAff 잡기 +0.005
- **작게 손해인 유형:** UMD grasp −0.005 [−0.009, −0.000]
- **같은 300장, 앞서는 폭이 큰 유형:** UMD contain(+0.30 ~ +0.36), 3DOI 부위·operate(+0.22 ~ +0.24)
- **같은 300장, 뒤지거나 구간이 0을 품는 유형:**
  - ReasonAff 잡기는 SAM3 Agent보다 낮습니다(−0.051 [−0.095, −0.008]).
  - 3DOI need는 VASA보다 낮습니다(−0.071 [−0.117, −0.024]).
  - 3DOI 물체 전체·give는 세 방법 모두와 구간이 0을 품습니다.
- **정답 빈 쌍:** 채점 규칙상 예측도 비어야 1점입니다.
  - Ours 두 줄과 학습 기반 네 모델은 모두 0입니다.
  - SAM3 Agent는 32쌍 중 4쌍이 빈 예측이라 0.125입니다. 이 4쌍이 실패(빈 마스크로 처리)에서 왔는지는 확인 못 함입니다.
- **같은 300장, A4-Agent (Dreamer) 대비 (12-11):**
  - 앞섬: ReasonAff 쓰기 +0.099, UMD contain +0.148 · cut +0.070 · grasp +0.054
  - 구분 안 됨: ReasonAff 잡기 +0.018 [−0.028, +0.062], 3DOI find · need · operate · 부위 · 물체 전체
  - 뒤짐: 3DOI give −0.062 [−0.124, −0.003]
  - 30장 미만(값만): UMD pound +0.012 · scoop +0.079 · support +0.078, 3DOI other −0.043
- **30장 미만 유형(사진 수가 적어 약한 근거):** 같은 300장의 UMD pound 14 · scoop 22 · support 12, 3DOI other 19
- **영상 수가 적은 유형:** test 전체 UMD pound·support는 영상(도구 폴더)이 10개뿐이라 구간이 넓습니다.

## 11. 후보 꼬리표 비율과 쏠림 문장 (12-10 추가)

### 11-A. 정리 전 풀과 보기 5개의 물체 전체 / 부위 / 물체 밖 비율 (test 전체)

**정의**
- **꼬리표 규칙:** 데이터 준비 코드의 규칙을 그대로 씁니다. 물체 마스크를 덮는 비율 ≥ 0.8이면 물체 전체, 후보의 ≥ 0.5가 물체 안이면 부위, 그 밖이면 물체 밖입니다. 물체 마스크가 없으면 따로 셉니다.
- **풀:** 보기 5개로 줄이기 전의 후보 전부입니다. 사진당 평균 후보 수는 ReasonAff 24.4, UMD 13.5, 3DOI 20.3이며, 9-A의 개발용 값(24.0 · 13.5 · 19.9)과 비슷합니다.
- **IoU ≥ 0.5:** 정답과 IoU ≥ 0.5인 후보입니다.
- **출처:** results_tfz60/candprop.json

| 벤치마크 | 묶음 | 후보 수 | 물체 전체 | 부위 | 물체 밖 | 물체 마스크 없음 |
|---|---|---|---|---|---|---|
| ReasonAff | 풀 전체 | 14,659 | 7.8% | 85.5% | 6.7% | 0.0% |
| ReasonAff | 풀 중 IoU ≥ 0.5 | 1,945 | 15.3% | 84.0% | 0.8% | 0.0% |
| ReasonAff | 보기 5개 전체 | 3,000 | 19.5% | 76.9% | 3.6% | 0.0% |
| ReasonAff | 보기 중 IoU ≥ 0.5 | 769 | 22.6% | 76.8% | 0.5% | 0.0% |
| UMD | 풀 전체 | 27,081 | 19.1% | 68.7% | 12.2% | 0.0% |
| UMD | 풀 중 IoU ≥ 0.5 | 5,674 | 9.1% | 84.0% | 6.9% | 0.0% |
| UMD | 보기 5개 전체 | 9,987 | 33.6% | 57.1% | 9.3% | 0.0% |
| UMD | 보기 중 IoU ≥ 0.5 | 2,530 | 14.5% | 76.7% | 8.8% | 0.0% |
| 3DOI | 풀 전체 | 20,548 | 10.8% | 71.4% | 17.8% | 0.03% |
| 3DOI | 풀 중 IoU ≥ 0.5 | 3,253 | 17.3% | 71.7% | 10.9% | 0.09% |
| 3DOI | 보기 5개 전체 | 5,030 | 20.0% | 66.0% | 13.9% | 0.08% |
| 3DOI | 보기 중 IoU ≥ 0.5 | 1,289 | 22.0% | 67.0% | 10.9% | 0.08% |

**읽는 법**
- **풀 전체:** 세 벤치마크 모두 부위 후보가 대부분입니다(69–86%). 물체 전체는 8–19%, 물체 밖은 7–18%입니다.
- **보기 5개로 줄인 뒤:** 물체 전체 비율이 오릅니다(ReasonAff 7.8 → 19.5%, UMD 19.1 → 33.6%, 3DOI 10.8 → 20.0%). 이유는 이번 집계로 확인 못 함입니다.
- **UMD:** 보기의 물체 전체는 33.6%인데, 정답과 맞는 보기에서는 14.5%입니다. UMD에서는 물체 전체 후보가 덜 맞습니다. ReasonAff·3DOI는 두 비율이 비슷합니다(19.5 → 22.6%, 20.0 → 22.0%).
- **맞는 후보 중 물체 밖:** ReasonAff 0.8%, UMD 6.9%, 3DOI 10.9%입니다. 물체 마스크가 정답 부위를 담지 못한 경우로 추정합니다.

### 11-B. 출처 기호와 보고서 표 1 경로 이름

| 출처 기호 | 표 1 경로 | 큰 갈래 |
|---|---|---|
| 3 | 기본 | 이름 → SAM 3 |
| 3u | 낮은 임계값 | 이름 → SAM 3 |
| S | 이름 재샘플링 | 이름 → SAM 3 |
| P, O | 부위 나열 | 이름 → SAM 3 |
| E± | 예시 상자 | 이름 → SAM 3 |
| Z2-sam3 | 확대 | 이름 → SAM 3 |
| 13, SSpt | 점 | 점 → SAM / Semantic-SAM |
| R, RP | 검출 모델 | 상자 → Rex-Omni + SAM 2.1 |
| Gsub | 기본 내 분할 | 조각 |
| K1, K2, KU | 물체 내 분할 | 조각 |

### 11-C. 보고서 문장 초안 (6-A 값)

- **(1) 후보 정리:**
  - 후보를 보기 5개로 정리할 때, 세 벤치마크 모두에서 기본·낮은 임계값·예시 상자·이름 재샘플링·검출 모델 경로의 후보는 정답 후보 중 차지하는 비율보다 적게 남았다(차이 3DOI −0.05~−0.10, UMD −0.07~−0.11, ReasonAff −0.06~−0.10).
  - 이 밖에 3DOI에서는 점 경로, UMD에서는 기본 내 분할과 확대, ReasonAff에서는 부위 나열과 확대 경로가 덜 남았다.
  - 반대로 물체 내 분할(K1)은 3DOI와 ReasonAff에서 정답 비율보다 더 남았다(+0.10).
- **(2) 1단계 판단:**
  - 보기 목록의 첫 자리를 더 고르는 쏠림은 없었다.
  - 대신 "기본 후보" 표시가 붙은 후보를 오답일 때도 고르는 쏠림(log 배수 3DOI 0.97, UMD 1.48, ReasonAff 1.26)과, 여러 경로가 함께 찾은 후보를 고르는 쏠림(0.75, 1.30, 1.06)이 세 벤치마크 모두에서 있었다.
  - 틀린 고름의 크기는 3DOI·UMD에서 정답보다 넓은 쪽(log2 +1.61, +0.41), ReasonAff에서 좁은 쪽(−0.84)으로 기울었다.

---

## 12. 1단계 경험 재현 진단 (12-13 추가)

**절차**
- 1단계 경험(교훈과 유사 사례)을 확정 때와 같은 쌓기(J2, 표 k5, 회차 1·2·3)로 처음부터 두 번 다시 쌓았습니다. 코드는 쌓기 코드의 사본이고, 난수 세 곳에 seed(1, 2)만 더했습니다.
- 평가: test 전체에서 1단계는 새 경험으로 다시 돌리고, 2단계는 확정 2단계 경험을 그대로 씁니다. 모두 A5000입니다.
- 기준 조건 z1: 1단계 경험 없음 + 확정 2단계 경험(§4의 z1, A5000)입니다.
- 1단계 경험의 몫: (새 1단계 경험 + 확정 2단계 경험) − z1입니다.
- **GPU:** 새 경험 − z1은 두 단계 모두 A5000입니다. 확정 − z1은 §4와 같이 확정의 1단계 출력이 A6000(3DOI·ReasonAff 전체, UMD 조각 1–3)이라 1단계 GPU가 섞입니다.
- **판정 (결과 전 고정, §5와 같은 기준):** test 전체에서 gIoU 몫의 구간이 0보다 크면 "재현됨"입니다.
- **출처:** results_tfz58/1213/q_test.json(test 전체), q_a4d300.json(같은 300장). 채점 코드(tfz58_qtest.py)는 5-D의 채점 코드 사본이고, 조건 이름(z2 → z1, r → q)과 출력 이름만 다릅니다.

### 12-A. 남은 1단계 교훈 수 (전체 / 살아남음)

| 벤치마크 | seed 1 | seed 2 |
|---|---|---|
| 3DOI | 69 / 38 | 69 / 41 |
| UMD | 24 / 13 | 20 / 5 |
| ReasonAff | 48 / 26 | 47 / 32 |

### 12-B. 1단계 경험의 몫 — gIoU [구간] / cIoU [구간] · 판정

몫 = 이 경험 − z1입니다. "확정" 줄은 본 실험 값이고, 같은 코드로 다시 셌습니다.

| 벤치마크 | 경험 | test 전체 | test 부위 g / c | 이 경험 − 확정 (전체) g [구간] / c |
|---|---|---|---|---|
| 3DOI | 확정 (본 실험) | +0.027 [+0.016, +0.039] / +0.027 [+0.013, +0.043] · 재현됨 | +0.038 / +0.019 | — |
| | seed 1 | +0.036 [+0.024, +0.050] / +0.041 [+0.024, +0.061] · 재현됨 | +0.051 / +0.023 | +0.009 [+0.003, +0.017] / +0.014 |
| | seed 2 | +0.030 [+0.019, +0.042] / +0.041 [+0.021, +0.062] · 재현됨 | +0.038 / +0.023 | +0.003 [−0.001, +0.008] / +0.014 |
| UMD | 확정 (본 실험) | +0.001 [−0.002, +0.003] / +0.003 [−0.022, +0.027] · 재현 안 됨 (0 걸침) | +0.001 / +0.013 | — |
| | seed 1 | +0.000 [−0.003, +0.003] / −0.009 [−0.029, +0.011] ⚠ · 재현 안 됨 (0 걸침) | +0.000 / −0.002 ⚠ | −0.001 [−0.002, +0.001] / −0.012 |
| | seed 2 | +0.000 [−0.003, +0.003] / +0.001 [−0.029, +0.028] · 재현 안 됨 (0 걸침) | +0.000 / +0.006 | −0.000 [−0.002, +0.001] / −0.003 |
| ReasonAff | 확정 (본 실험) | +0.013 [+0.003, +0.022] / +0.013 [−0.010, +0.037] · 재현됨 | +0.011 / +0.012 | — |
| | seed 1 | +0.009 [−0.001, +0.021] / +0.003 [−0.024, +0.028] · 재현 안 됨 (0 걸침) | +0.008 / +0.000 | −0.003 [−0.011, +0.005] / −0.010 |
| | seed 2 | +0.014 [+0.003, +0.025] / +0.015 [−0.011, +0.041] · 재현됨 | +0.012 / +0.014 | +0.001 [−0.005, +0.007] / +0.002 |

- **값 대조:** 확정 줄은 §4의 1단계 몫(final − z1)과 같습니다(3DOI +0.027, ReasonAff +0.013).
  - UMD는 §4 값이 +0.000 [−0.003, +0.003]입니다. §4는 조각 1–3의 확정에 A6000 판을 썼고, 여기서는 A5000 판(f5)을 썼기 때문에 다릅니다.
- **test 부위 구간:**
  - 3DOI: seed 1 +0.051 [+0.027, +0.078], seed 2 +0.038 [+0.019, +0.058]
  - UMD: 두 seed 모두 [−0.003, +0.004]
  - ReasonAff: seed 1 +0.008 [−0.003, +0.020], seed 2 +0.012 [+0.001, +0.024]

### 12-C. 최종 점수 (gIoU / cIoU)

| 벤치마크 | 층 (n) | 확정 (A5000 판) | seed 1 | seed 2 | 1단계 경험 없음 (z1) |
|---|---|---|---|---|---|
| 3DOI | 전체 1,012 | 0.607 / 0.464 | 0.617 / 0.478 | 0.610 / 0.478 | 0.580 / 0.437 |
| | 부위 401 | 0.482 / 0.278 | 0.494 / 0.282 | 0.481 / 0.281 | 0.444 / 0.259 |
| UMD | 전체 2,004 | 0.629 / 0.472 | 0.629 / 0.460 | 0.629 / 0.469 | 0.628 / 0.469 |
| | 부위 1,671 | 0.715 / 0.529 | 0.715 / 0.514 | 0.715 / 0.522 | 0.714 / 0.516 |
| ReasonAff | 전체 600 | 0.556 / 0.444 | 0.552 / 0.434 | 0.557 / 0.446 | 0.543 / 0.430 |
| | 부위 562 | 0.564 / 0.409 | 0.561 / 0.398 | 0.565 / 0.411 | 0.553 / 0.397 |

**확정과 고름이 다른 사진 수 (test 전체)**
- 3DOI: seed 1 34, seed 2 31 / 1,012 (확정과 z1은 96)
- UMD: seed 1 22, seed 2 18 / 2,004 (확정과 z1은 54)
- ReasonAff: seed 1 31, seed 2 14 / 600 (확정과 z1은 27)

### 12-D. 같은 300장 — 이 경험 − A4-Agent (Dreamer), gIoU [구간] / cIoU [구간]

굵게 = gIoU 구간이 0을 안 걸침입니다. "확정"은 같은 GPU(A5000) 판이라 2-E의 위쪽 표(A6000 확정)와 조금 다르고, 2-E 아래쪽 표(rs_a4d300)와 같습니다.

| 벤치마크 | 층 | 확정 − A4 | seed 1 − A4 | seed 2 − A4 | z1 − A4 |
|---|---|---|---|---|---|
| ReasonAff | 전체 300 | **+0.066 [+0.029, +0.105]** / +0.057 [−0.007, +0.129] | **+0.066 [+0.028, +0.105]** / +0.047 [−0.018, +0.117] | **+0.070 [+0.031, +0.108]** / +0.061 [−0.002, +0.130] | **+0.053 [+0.014, +0.091]** / +0.041 [−0.022, +0.111] |
| | 부위 279 | **+0.074 [+0.036, +0.114]** | **+0.074 [+0.036, +0.112]** | **+0.077 [+0.039, +0.115]** | **+0.062 [+0.025, +0.101]** |
| UMD | 전체 300 | **+0.071 [+0.046, +0.098]** / +0.221 [+0.025, +0.429] | **+0.071 [+0.045, +0.098]** / +0.208 [+0.021, +0.424] | **+0.071 [+0.046, +0.098]** / +0.221 [+0.025, +0.429] | **+0.073 [+0.048, +0.102]** / +0.210 [+0.022, +0.429] |
| | 부위 259 | **+0.082 [+0.053, +0.113]** | **+0.082 [+0.052, +0.113]** | **+0.082 [+0.053, +0.113]** | **+0.085 [+0.056, +0.117]** |
| 3DOI | 전체 300 | −0.023 [−0.065, +0.020] / −0.083 [−0.162, +0.012] | −0.021 [−0.060, +0.021] / −0.083 [−0.161, +0.011] | −0.024 [−0.066, +0.020] / −0.090 [−0.170, +0.005] | **−0.044 [−0.088, −0.000]** / −0.095 [−0.176, −0.005] |
| | 부위 117 | −0.043 [−0.104, +0.020] | −0.038 [−0.098, +0.020] | −0.043 [−0.105, +0.021] | **−0.083 [−0.143, −0.019]** |

- **판정:** seed 1·2 모두 확정과 같습니다. ReasonAff·UMD는 앞섬, 3DOI는 구분 안 됨입니다.
- z1 − A4의 3DOI 전체 구간 위 끝은 −0.0004입니다. 그래서 뒤짐으로 셉니다.
- UMD seed 2는 같은 300쌍에서 확정과 고름이 하나도 다르지 않습니다(0 / 300). seed 1은 3쌍이 다릅니다.

### 12-E. 판정 요약

- **3DOI:** 두 seed 모두 재현됨입니다. 몫(+0.036, +0.030)이 확정(+0.027)과 비슷하거나 큽니다.
- **ReasonAff:** 1 / 2입니다. seed 2는 재현됨, seed 1은 아래 끝이 −0.001로 0을 조금 걸칩니다. cIoU는 세 경우 모두 0을 걸칩니다. "gIoU에서만 보이는 작은 값이고 cIoU에서는 확인되지 않음".
- **UMD:** 두 seed 모두 재현 안 됨입니다. 확정도 0을 걸칩니다. 따라서 "UMD의 몫은 모두 2단계에서 나온다"는 §4의 결론과 같습니다.
- **같은 300장의 A4-Agent (Dreamer) 대비 판정:** seed가 바뀌어도 그대로입니다.
- **확정 방식은 그대로입니다.** 3DOI seed 1이 test에서 확정보다 높지만(+0.009 [+0.003, +0.017]), test 결과 방화벽에 따라 바꾸지 않습니다.

---

## 13. A-Harness 같은 300장 (12-13 추가)

**설정**
- **코드:** A-Harness 공개 저장소(37d2be1)의 사본입니다. 바꾼 곳은 13-G 표에 있습니다.
- **사진:** 표 2의 같은 300장입니다(UMD 300쌍). 입력은 사진과 지시문만입니다. 정답 물체·부위 이름은 넣지 않습니다.
- **모델:** 판단·점·상자는 Qwen3.5-27B NF4(생각 끔, 탐욕 디코딩, 다른 비교군과 같음)이고, 분할은 SAM2.1-L입니다.
- **GPU · 시간:** RTX 6000 Ada 1장, 12-11 18:08 – 12-13 06:57입니다.
- **시험 단계:** 벤치마크마다 앞 3장, 9장 모두 정상으로 끝났습니다. 판정 기준은 결과 전에 고정했습니다.
- **실패 처리:** 다른 비교군과 같습니다(빈 마스크 = 0점). 실패한 사진을 뺀 비교도 함께 적습니다.
- **출처:** results_tfz58/1213/ah58_s51_300.json. 채점 코드(tfz58_ahscore.py)는 2-E 채점 코드의 사본입니다. A-Harness 칸, UMD 나누기, 은행 검색 세기만 더했습니다.

### 13-A. 점수 (gIoU / cIoU, 300장)

| 방법 | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| A-Harness | 0.476 / 0.364 (실패 7) | 0.488 / 0.318 (실패 1) | 0.531 / 0.341 (실패 6) |
| A-Harness, 실패 뺀 사진 | 0.487 / 0.369 (293장) | 0.489 / 0.318 (299쌍) | 0.542 / 0.345 (294장) |
| **Ours (확정)** | **0.555 / 0.424** | **0.647 / 0.496** | 0.605 / 0.420 |
| Ours (경험 없음) | 0.544 / 0.413 | 0.622 / 0.460 | 0.540 / 0.371 |
| A4-Agent (Dreamer, 2-E) | 0.489 / 0.369 | 0.576 / 0.275 | **0.635 / 0.517** |

- **값 대조:** Ours 두 줄이 2-E 표와 같습니다.

### 13-B. 짝 차이 — gIoU [구간] / cIoU [구간]

| 짝 | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| **Ours − A-Harness** (300) | **+0.080 [+0.040, +0.121]** / +0.060 [−0.014, +0.140] | **+0.159 [+0.122, +0.195]** / +0.178 [−0.022, +0.406] | **+0.074 [+0.033, +0.119]** / +0.079 [−0.003, +0.171] |
| Ours − A-Harness (실패 뺀 사진) | **+0.068 [+0.030, +0.107]** / +0.051 [−0.023, +0.129] (293) | **+0.159 [+0.121, +0.194]** / +0.178 [−0.022, +0.406] (299) | **+0.066 [+0.024, +0.112]** / +0.069 [−0.013, +0.163] (294) |
| 경험 없음 − A-Harness (300) | **+0.068 [+0.030, +0.109]** / +0.049 [−0.019, +0.123] | **+0.135 [+0.092, +0.176]** / +0.142 [−0.050, +0.377] | +0.009 [−0.025, +0.043] / +0.030 [−0.039, +0.098] |
| 경험 없음 − A-Harness (실패 뺀 사진) | **+0.056 [+0.019, +0.096]** / +0.040 [−0.029, +0.114] | **+0.134 [+0.090, +0.176]** / +0.142 [−0.050, +0.377] | +0.002 [−0.033, +0.038] / +0.022 [−0.044, +0.090] |

- **gIoU 판정:** Ours (확정)는 세 벤치마크 모두 A-Harness를 앞섭니다. 실패한 사진을 빼도 같습니다.
- **cIoU:** 세 벤치마크 모두 점추정은 +이지만 구간이 0을 걸칩니다(판정에 안 씀).
- **Ours (경험 없음):** ReasonAff·UMD는 앞서고, 3DOI는 구분 안 됨입니다.

### 13-C. 부위 / 물체 전체 층 (2-E와 같은 정의) — gIoU / cIoU

| 벤치마크 · 층 | n | A-Harness | Ours (확정) | Ours − A-Harness g [구간] / c [구간] |
|---|---|---|---|---|
| ReasonAff 부위 | 279 | 0.485 / 0.360 | 0.571 / 0.406 | **+0.086 [+0.047, +0.128]** / +0.047 [−0.019, +0.122] |
| UMD 부위 | 259 | 0.548 / 0.374 | 0.727 / 0.537 | **+0.178 [+0.137, +0.219]** / +0.163 [−0.081, +0.446] |
| 3DOI 부위 | 117 | 0.296 / 0.104 | 0.476 / 0.247 | **+0.179 [+0.102, +0.263]** / +0.142 [+0.042, +0.324] |
| 3DOI 물체 전체 | 183 | 0.681 / 0.440 | 0.688 / 0.464 | +0.007 [−0.040, +0.053] / +0.024 [−0.073, +0.113] |
| ReasonAff 물체 전체 | 21 | 0.346 / 0.387 | 0.337 / 0.526 | −0.010 / +0.139 ⚠ (사진 수가 적어 약한 근거) |

- **3DOI:** A-Harness는 물체 전체 사진에서 Ours와 비슷합니다(0.681 vs 0.688). 차이는 부위 사진에서 납니다(0.296 vs 0.476).

### 13-D. UMD — 은행 도구 폴더에 속한 쌍과 나머지 쌍

- 은행에 든 도구 폴더 34개 중 30개가 같은 300쌍에 나옵니다. 은행을 만들 때 센 값과 같습니다.
- 300쌍 중 이 30개 폴더에 속한 쌍은 78쌍입니다. 300쌍 전체의 도구 폴더는 98개입니다.

| 묶음 | n | A-Harness | Ours (확정) | Ours (경험 없음) | Ours − A-Harness g [구간] / c [구간] | 경험 없음 − A-Harness g [구간] |
|---|---|---|---|---|---|---|
| 은행 폴더 쌍 | 78 | 0.485 / 0.347 | 0.629 / 0.604 | 0.599 / 0.564 | **+0.143 [+0.067, +0.219]** / +0.257 [+0.062, +0.428] | **+0.114 [+0.025, +0.200]** |
| 나머지 쌍 | 222 | 0.489 / 0.310 | 0.653 / 0.468 | 0.630 / 0.434 | **+0.165 [+0.123, +0.209]** / +0.158 [−0.066, +0.448] | **+0.142 [+0.094, +0.192]** |

- A-Harness gIoU는 두 묶음에서 거의 같습니다(0.485 vs 0.489). 은행에 같은 물건의 다른 사진이 있어도 A-Harness 점수가 높지 않았습니다.
- Ours도 은행 폴더 쌍에서 더 높지 않습니다(0.629 vs 0.653). Ours의 경험도 같은 경험용 사진에서 쌓았습니다.
- 두 묶음은 도구 종류 구성이 달라, 이것만으로 은행의 효과를 말할 수는 없습니다.

### 13-E. 은행 검색

| | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| 검색이 된 사진 | 300 / 300 | 300 / 300 | 300 / 300 |
| 검색된 항목 수 (사진당 평균 2개) | 600 | 600 | 600 |
| 같은 벤치마크 은행에서 온 항목 | 322 (54%) | 600 (100%) | 548 (91%) |
| test 쌍과 같은 도구 폴더(UMD)·같은 묶음에서 온 항목 | 0 | 113 / 600 (18.8%) | 0 |
| 같은 폴더 항목을 1개 이상 받은 사진 | 0 | 72 (은행 폴더 쌍 78 중) | 0 |
| 은행 밖 항목 | 0 | 0 | 0 |

- ReasonAff·3DOI는 은행과 test의 묶음이 겹치지 않게 나뉘어 있어, 같은 묶음 항목은 예상대로 0입니다.
- 은행은 세 벤치마크를 한 덩어리로 검색합니다(원 코드 그대로). ReasonAff 사진이 받은 항목의 46%는 다른 벤치마크 은행에서 왔습니다. ReasonAff 은행이 33항목뿐이라서로 보입니다(추정).

### 13-F. 실패 (14 / 900)

| 벤치마크 | 실패 | 종류 |
|---|---|---|
| ReasonAff | 7 | 입력 길이 초과 6 (41,874–48,681 토큰 > 최대 40,960) · 마스크 없음 1 (198) |
| UMD | 1 | 마스크 없음 1 (scissors_05_00000153_cut) |
| 3DOI | 6 | 입력 길이 초과 5 (41,449–46,976 토큰) · 마스크 없음 1 (0727_EK_0113_P01_14_frame_0000024947, A4-Agent (Dreamer)도 실패한 사진) |

- **입력 길이 초과:** 서버가 HTTP 400으로 답했고, 5번 다시 시도한 뒤 실패로 끝났습니다. A-Harness가 확인 그림을 대화에 쌓아 입력이 길어진 경우로 보입니다(추정).
- **마스크 없음:** 에이전트는 끝났지만 마스크가 없거나 비어 있습니다.
- 방법 자체의 반복 한도 실패("Max iterations")는 0건입니다.

### 13-G. 원 논문 설정 대비 다른 점

| 항목 | 원 논문 · 저장소 | 이번 실행 | 이유 |
|---|---|---|---|
| 상식 은행 사진 | 논문: 200 범주 × 5 예시. 저장소 은행 목록에는 UMD 평가 폴더와 AGD20K test가 들어 있음 | 우리 경험용 사진 300장(벤치마크마다 100장)만. 194항목, 84범주, 범주당 ≤ 5 | test·개발용 사진을 넣지 않음 (사용자 12-10) |
| 은행 임베딩 | 은행 준비: SigLIP-SO400M · DINOv3-L. 검색 코드: SigLIP2-base · DINOv2-base 고정 | 은행과 검색 모두 SigLIP-SO400M · DINOv2-L | DINOv3-L은 승인이 필요한 모델이라 받지 못함(403). 은행과 검색의 인코더를 맞춤 |
| ReasonAff 은행의 물체 이름 | 저장소 함수(지시문에서 물체 이름 추정) | 같은 함수. 많은 사진이 "unknown_object"가 되어 ReasonAff 항목 33개, 범주 27개 중 24개는 예시 1개 | 원 함수 그대로 씀 |
| 시험 중 메모리(에피소드 기억) | 저장소 코드: 켬 | 끔 | test 사진끼리 배우지 않게 (사용자 12-10) |
| 웹 검색 · 상상 장면 편집 도구 | 켬 | 끔. 시스템 프롬프트의 두 도구 언급도 뺌 | 사용자 12-10 |
| 정답 부위 이름 | ReasonAff 평가 스크립트가 정답 부위 이름을 물체 이름 칸으로 넘김 | 넘기지 않음 | 정답 힌트 |
| 탐지 | Rex-Omni 선택 가능 | 기본 경로(같은 VLM의 점·상자) + SAM2.1-L | 저장소에 Rex-Omni 탐지 스크립트가 없음 |
| 판단 모델 | 확인 못 함 | Qwen3.5-27B NF4, 생각 끔, 탐욕 디코딩 | 다른 비교군과 같은 모델 |
| 최대 입력 길이 | 확인 못 함 | 40,960 토큰 (11장이 초과로 실패) | 다른 비교군과 같은 vLLM 설정. 요청당 사진 한도만 8 → 32 |
| GPU | 확인 못 함 | RTX 6000 Ada 1장 | |

### 13-H. 과제 유형별 — Ours − A-Harness (같은 300장, gIoU, 12-13 추가)

- **셈:** 10-B와 같습니다.
  - 유형: results_tfz60/types.json
  - 차이: 사진별 짝 차이
  - 구간: 영상 단위 부트스트랩 2,000회(seed 0)
  - 30장 미만 유형은 값만 적습니다.
- **A-Harness 실패 14건:** 13-A와 같이 빈 마스크(0점)로 셉니다.
- **출처:** results_tfz60/t2t_ah.json
  - 채점 코드 tfz60_t2_types_ah.py는 10-B 채점 코드의 사본이고, 비교군만 A-Harness로 바꿨습니다.
  - 그림 대조에 쓴 사진별 IoU도 들어 있습니다.

| 벤치마크 | 유형 | n | Ours (확정) | A-Harness | 확정 − A-Harness | 판정 |
|---|---|---|---|---|---|---|
| ReasonAff | 전체 | 300 | 0.555 | 0.476 | +0.080 [+0.040, +0.121] | 앞섬 |
| ReasonAff | 잡기 | 123 | 0.650 | 0.634 | +0.016 [−0.037, +0.070] | 구분 안 됨 |
| ReasonAff | 쓰기 | 177 | 0.489 | 0.365 | +0.124 [+0.070, +0.183] | 앞섬 |
| UMD | 전체 | 300 | 0.647 | 0.488 | +0.159 [+0.122, +0.195] | 앞섬 |
| UMD | contain | 63 | 0.830 | 0.654 | +0.176 [+0.112, +0.253] | 앞섬 |
| UMD | cut | 40 | 0.813 | 0.637 | +0.176 [+0.107, +0.248] | 앞섬 |
| UMD | grasp | 117 | 0.631 | 0.438 | +0.193 [+0.140, +0.249] | 앞섬 |
| UMD | pound | 14 | 0.818 | 0.569 | +0.250 (30장 미만) | — |
| UMD | scoop | 22 | 0.857 | 0.573 | +0.284 (30장 미만) | — |
| UMD | support | 12 | 0.429 | 0.653 | −0.224 (30장 미만) | — |
| UMD | 정답 빈 쌍 | 32 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | — |
| 3DOI | 전체 | 300 | 0.605 | 0.531 | +0.074 [+0.033, +0.119] | 앞섬 |
| 3DOI | find | 78 | 0.587 | 0.431 | +0.155 [+0.061, +0.257] | 앞섬 |
| 3DOI | give | 133 | 0.704 | 0.641 | +0.063 [−0.005, +0.130] | 구분 안 됨 |
| 3DOI | need | 31 | 0.639 | 0.696 | −0.057 [−0.133, +0.009] | 구분 안 됨 |
| 3DOI | operate | 39 | 0.282 | 0.240 | +0.042 [−0.033, +0.127] | 구분 안 됨 |
| 3DOI | other | 19 | 0.601 | 0.495 | +0.105 (30장 미만) | — |
| 3DOI | 부위 (손잡이 도구) | 117 | 0.476 | 0.296 | +0.179 [+0.102, +0.263] | 앞섬 |
| 3DOI | 물체 전체 | 183 | 0.688 | 0.681 | +0.007 [−0.040, +0.053] | 구분 안 됨 |

- **값 대조:**
  - "전체" 줄이 13-B와 같습니다(+0.080, +0.159, +0.074).
  - Ours 칸은 10-B와 같습니다.
  - 3DOI 부위 · 물체 전체 줄은 13-C와 같습니다.
- **판정 (30장 이상 유형):**
  - 앞섬 9: ReasonAff 쓰기, UMD contain · cut · grasp, 3DOI find · 부위, 세 벤치마크 전체
  - 구분 안 됨 5: ReasonAff 잡기, 3DOI give · need · operate · 물체 전체
  - 뒤짐 0
- **30장 미만 유형 (사진 수가 적어 약한 근거):** UMD pound 14 · scoop 22 · support 12, 3DOI other 19
  - UMD support는 A-Harness가 높습니다(0.653 vs 0.429, 12쌍).
- **A4-Agent (Dreamer) 대비 판정(10-B)과 다른 유형:**
  - 3DOI give는 A4-Agent 대비 뒤짐(−0.062)이었는데, A-Harness 대비로는 구분 안 됨(+0.063)입니다.
  - 3DOI 부위 · find는 A4-Agent 대비 구분 안 됨이었는데, A-Harness 대비로는 앞섭니다.
