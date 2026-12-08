# 베이스라인 실행 — 공식 코드에서 바꾼 곳 목록 (design_tfgrpo.md §30.3 · §30.4)

규칙: 공식 코드와 설정은 바꾸지 않고, MLLM 만 Qwen3.5-27B 로 바꾼다. 바꾼 곳은 모두 여기에 적는다. 저장소 안 코드를 고치면 줄 번호와 이유를 적는다.

## 0. 같은 표에 놓는 설정 (MLLM 부분)

| 방법 | MLLM | 생각 모드 | 양자화 · 서빙 | 생성 설정 | 근거 |
|---|---|---|---|---|---|
| 우리 (v1 이름 · 판단 모델) | Qwen3.5-27B | 끔 | NF4 (bitsandbytes), HF transformers 5.18, A5000 | 판단: 탐욕 (확인용 5 번, k ≥ 1 은 순서 섞기), 경험 롤아웃 온도 0.7 | §18.21 · §28.3 |
| A4-Agent (재현) | Qwen2.5-VL-7B-Instruct (원문 그대로) | 해당 없음 (생각 모델 아님) | bf16, 공식 서버 qwen_2_5vl_server.py | 모델 기본 생성 설정 (do_sample, temperature 1e-6 → 사실상 탐욕), max_new_tokens 1280 | AG1 |
| A4-Agent (Qwen3.5) | Qwen3.5-27B | **끔** (원문 Thinker = GPT-4o · Qwen2.5-VL-Instruct, 생각 모델 아님) | NF4 (vLLM ≥ 0.17 bitsandbytes 예정, 스모크로 확인) | A4 API 모드 기본 (temperature 0.7, max_tokens 8192) | AG1, 사용자 결정 2026-11-24 |
| SAM3 Agent (Qwen3.5) | Qwen3.5-27B | **켬** (공식 노트북 = Qwen3-VL-8B-Thinking) | NF4 (vLLM ≥ 0.17, 스모크로 확인) | 공식 client_llm.py 그대로 (max_tokens 4096) | sam3_agent_changes.md, 사용자 결정 2026-11-24 |

## 1. A4-Agent 원문 설정 재현 (Qwen2.5-VL-7B, 장면 생성 없음, 3DOI test) — 2026-11-24

**용도 (사용자 규칙 2026-11-24)**: 원문 숫자와의 비교 (평가 코드 검증) 에만 쓴다. 3DOI test 실패 사례로 우리 방법을 설계 · 수정하지 않는다. 차이 원인 확인은 평가 규약 (사진 수 · 빈 정답 · IoU 계산) 쪽에서만.

저장소: EnVision-Research/A4-Agent @cb83d39 (`$AFF_ROOT/ext/A4-Agent`). 저장소 안 코드는 한 줄도 바꾸지 않는다.

| 곳 | 원래 | 바꾼 것 | 이유 |
|---|---|---|---|
| 환경 | README: torch 2.5.1 cu121, flash-attn 2.7.4.post1, transformers 4.57.3, Rex-Omni --no-deps, sam2 git | 새 env `a4agent` = rexsam env 복제 (같은 고정 버전, §22 에서 README 순서대로 만든 것) + fastapi · uvicorn · python-multipart · python-dotenv · openai · matplotlib 3.10.6 | 서버 · 에이전트가 import 하는 것 |
| diffusers | requirements: git main (버전 없음) | 릴리스 고정 (설치 로그의 STEP diffusers 줄), `--no-deps` | 장면 생성은 안 쓰지만 agent.py:9 가 import 한다. git main 은 날마다 달라 재현이 안 되므로 QwenImageEditPlusPipeline 이 있는 첫 릴리스로 고정 |
| 데이터 경로 | pkl 안 frame_path 는 `./data/3doi/...` 상대 경로 (작업 폴더 기준) | 저장소 안에 `data` → `$DATA_ROOT/ragnet/3doi_val/data` 연결 (symlink). pkl 은 RAGNet data.zip 의 `data/3doi_easy_reasoning_val.pkl` 그대로 | 코드 수정 없이 같은 사진 · 정답을 읽게 함 |
| 모델 받기 | 서버가 HF 에서 `Qwen/Qwen2.5-VL-7B-Instruct` 를 받음 | 미리 HF 캐시 (`hf_cache`, 스냅샷 cc59489) 에 받아 둠. 온라인 그대로 (처음엔 `HF_HUB_OFFLINE=1` 을 줬는데, transformers 4.57.3 토크나이저가 model_info 를 불러 서버가 죽었다 — 잡 500404, 내 실수. 뺌) | 계산 노드에서 매번 받지 않게. 같은 가중치 |
| diffusers 실제 버전 | — | **0.36.0** (QwenImageEditPlusPipeline 이 있는 첫 릴리스; 0.35.x 에는 없음) + httpx (0.36.0 이 필요로 하는데 `--no-deps` 로 빠졌던 것). git main (0.44.dev) 은 torch ≥ 2.6 · 새 huggingface_hub 를 요구해 못 씀 | 장면 생성은 안 쓰고 import 만 |
| GPU | 여러 GPU 가정 없음 (device_map auto) | A6000 48 GB 한 장에 Thinker 서버와 에이전트 (Rex-Omni + SAM2) 를 같이 | A5000 24 GB 에는 Qwen2.5-VL-7B bf16 + Rex-Omni 가 같이 안 들어감 |
| 실패 표본 | agent.py 주 반복에 예외 처리 없음 (Thinker 출력에 JSON 이 없으면 post_process 에서 멈춤) | 잡 스크립트가 멈춘 표본에 빈 mask.png + FAILED.txt 를 남기고 `--resume` 으로 이어감 (grpo_pipeline/a4_mark_fail.py) | 코드 수정 없이 끝까지 돌리기. 빈 마스크 = IoU 0 (Affordance-R1 평가 코드의 파싱 실패 규칙과 같음). 실패 수를 보고함 |
| 스모크 | — | 같은 pkl 의 앞 20 개 (깨진 사진 뺀 뒤) 로 먼저 돌림 | 출력 폴더가 같아 본 실행이 `--resume` 으로 이어받음 |
| 평가 | 저장소에 평가 코드 없음 ("We follow their implementation") | 우리 RAGNet 평가 (grpo_pipeline/a4_eval.py): gIoU = I / (U + 1e-5) 평균, 둘 다 비면 1, cIoU = ΣI / ΣU, 정답 = 우리 3doi_samples.json 1,012 | RAGNet 원 코드 규칙 (references W3) |

### 1-1. A4 재현 결과 확인 (2026-11-24, results_tf30.md §14 · §16 · §17)
- 재현 54.07 / 45.98 (원문 58.48 / 49.26). RAGNet 원 평가 코드 (AffordanceNet @bf5a171) 를 그대로 돌려도 같다. 정답 > 127 이면 56.34 / 46.65.
- 공식 설정과 다른 곳: pydantic 2.14.4 (공식 2.10.6), diffusers 0.36.0 (공식 git main, import 만), 실패 13 장 = 빈 마스크 (원문 처리 확인 못 함). 결과를 바꿀 설정 차이는 찾지 못해 다시 돌리지 않음.
- 표에는 원문 (58.48 / 49.26) 과 재현 (54.07 / 45.98, 실패 13 장 포함) 을 둘 다 적는다. 각주: "평가 코드와 설정이 같음을 확인했으나 차이 원인은 확인하지 못함". 재현은 여기서 멈춤 (사용자 2026-11-24, design §30.15). 주 규약 = 정답 > 0 (> 127 은 부록 참고값).

## 2. A4-Agent, Thinker = Qwen3.5-27B, 장면 생성 없음 — 새 RAGNet 확인용 200 (설계 묶음, 2026-11-25, design §30.18-5)

저장소는 §1 과 같다 (cb83d39, 한 줄도 안 바꿈). env `a4agent` 그대로 (Rex-Omni + SAM2.1-L Spotter).

| 곳 | 원래 | 바꾼 것 | 이유 |
|---|---|---|---|
| MLLM 서빙 | API 길 = OpenAI 호환 서버 (GPT-4o) | 새 env `vllmq35` (vLLM ≥ 0.17, 설치 잡 vllmq35_setup.sh 가 실제 판을 적음) 로 우리 bf16 가중치 `models/Qwen3.5-27B` 를 `--quantization bitsandbytes` (NF4, 우리 판단 모델과 같은 양자화) 로 띄움. A6000 한 장에 Spotter 와 같이 (`--gpu-memory-utilization 0.55`, `--max-model-len 16384`, `--max-num-seqs 4`) | §30.3 1 안 |
| 서버 transformers 판 (2026-11-25 추가) | — | 실제 판: vLLM 0.19.1, torch 2.10.0+cu128, bitsandbytes 0.50.2. env 의 transformers 5.24.1 로는 서버가 못 뜸 (잡 502372: vLLM 이 그림 없는 자리표 글 `<\|vision_start\|><\|image_pad\|><\|vision_end\|>` 를 처리기에 넣는데 5.24.1 이 "no images were passed" 로 막음. A6000 약 6 분 씀). → transformers **5.18.0** (우리 판단 모델 env `qwen35` 와 같은 판, vLLM 요구 범위 `>=4.56, !=5.0–5.4, !=5.5.0` 안) 을 `a4/tf518` 에 `--no-deps` 로 따로 깔고 `vllm serve` 에만 `PYTHONPATH` 로 앞세움. env 는 안 바꿈. 같은 호출이 5.24.1 실패 · 5.18.0 통과임을 CPU 잡 502447 로 확인 | 판 맞춤. 모델 · 가중치 · 양자화 · 틀은 그대로 |
| 모델 이름 | `--model-name gpt-4o` | `--model-name gpt-qwen3.5-27b` (서버 `--served-model-name` 도 같게) | 이름에 gpt 가 있어야 OpenAI 길 (utils/model_utils.py:252). "gpt-4o" 가 든 이름은 gpt-4o 로 바뀌므로 (:244) 피함 |
| 서버 주소 · 키 | .env 의 API_BASE_URL · API_KEY | `--api-url http://127.0.0.1:<포트>/v1 --api-key EMPTY` (agent.py 인자, :172–173) | 코드 수정 없이 로컬 서버로 |
| 생각 모드 | GPT-4o 는 생각 모델 아님 | **끔**: 모델 chat_template.jinja 앞에 `{%- set enable_thinking = false %}` 한 줄을 붙인 틀을 `--chat-template` 으로 줌 (a4q_prep.py). 잡이 "hello" 요청 응답에 `think>` 가 없는지 확인 | §0 표 (원문 Thinker 가 생각 모델이 아님). 클라이언트 코드는 안 건드림 |
| 생성 설정 | API 길 기본 temperature 0.7, max_tokens 8192 (model_utils.py:61) | 그대로 | — |
| 데이터 | 3DOI pkl | 새 RAGNet 확인용 200 (ragnet2_val.json) 을 3DOI 읽기 코드 꼴 pkl 로 옮김: image → frame_path, gt → mask_path, object → task_object_class, trps → question, answer → answer (a4q_prep.py). 사진 이름 = id 라 출력 폴더가 겹치지 않음 (확인) | 3DOI 길은 question 만 Thinker 에 넣음 (agent.py:244–254) |
| 실패 표본 | 예외 처리 없음 | §1 과 같음 (a4_mark_fail.py, 빈 마스크 = IoU 0, 실패 수 보고) | — |
| 스모크 문턱 | — | 묶음 순서 앞 20 장. 출력 실패 > 4/20 이거나 생각이 안 꺼졌으면 200 장으로 가지 않고 멈춤 (내 결정, 잡 a4q.sh) | — |
| 평가 | — | a4q_eval.py: a4_eval.py 와 같은 계산 (I / (U + 1e-5), 둘 다 비면 1, cIoU = ΣI / ΣU), 정답 > 0 주 · > 127 참고, 층별 (photo.json tool), v1 대비 좋아짐 · 나빠짐 (±0.05) · 손실 · 고침 | §30.18-5 |

## 3. A4-Agent (Qwen3.5) — UMD · ReasonAff 실행 · 나란히 돌리기 (2026-11-26, design_tfgrpo.md §33 · §35)

저장소 · 서버 · 생성 설정은 §2 와 같다 (cb83d39 한 줄도 안 바꿈, temperature 0.7 · max_tokens 8192 그대로).

| 곳 | 원래 | 바꾼 것 | 이유 |
|---|---|---|---|
| UMD 데이터 | A4 preprocess_umd_new.py 출력 (표준 2,004 쌍) | UMD 확인용 200 쌍 (설계 묶음) 을 A4 UmdDataset 꼴 (<도구>/<프레임>_rgb.jpg + <프레임>_<행동>_gt_mask.png, rank 1) 로 옮김 (a4u_prep.py). 지시문은 A4 코드가 만드는 그대로 | 확인용 베이스라인 |
| **ReasonAff** | **A4 공식 코드에 ReasonAff 읽기 길이 없음** (agent.py --dataset-type 선택지에는 있으나 UMD · 3DOI 밖은 ValueError) | **3DOI 길로 실행. 바꾼 것은 데이터 읽기뿐**: 3DOI pkl 꼴로 옮김 (question = Affordance-R1 의 problem 문장 그대로, frame_path = 사진, mask_path = 정답, task_object_class · answer = 빈 값 또는 부위 이름 — 둘 다 프롬프트에 안 쓰임). 결과 표에도 같은 주석 | 사용자 승인 2026-11-26 |
| 나란히 돌리기 | 사진 하나씩 (agent.py 한 프로세스) | 사진 목록을 K 갈래로 나눠 같은 vLLM 서버에 동시에 (갈래마다 agent.py 한 프로세스, 모델 이름만 …-b<k> 로 달라 출력 폴더가 갈림; 모델 이름은 경로 · "gpt" 판정에만 쓰임). 코드 · 프롬프트 · 설정 그대로 | 시간 (사용자 2026-11-26) |
| 적용 규칙 (미리 정함) | — | 3DOI 확인용 앞 10 장: 하나씩 다시 (…-s1) · 갈래 (…-b<k>) 를 기존 출력 (잡 502468) 과 마스크 화소 대조. 갈래 쪽 다른 사진 ≤ 2 장이면 적용 (다른 사진마다 IoU 기록), 3 장 이상이면 하나씩 · 차이 보고 | 사용자 2026-11-26 |
| A4 실행 간 흔들림 | — | **결과 (CPU 잡 504256, a4par_check.py, out/a4/par_check.json, 2026-11-27)**: 3DOI 확인용 앞 10 장, 하나씩 다시 돌린 것 (잡 503845 …-s1) vs 기존 (잡 502468). 마스크 화소가 같은 사진 **4/10**, 다른 6 장의 두 마스크 IoU = 0.9588 · 0.9934 · 0.9937 · 0.9982 · 0.9995 · **0.8029** (10 장 평균 0.975). Thinker 답 글은 10/10 모두 다름 (temperature 0.7 표집). 실패 0. 참고: 갈래 vs 기존 = 같은 사진 6/10 (최소 IoU 0.8029), 갈래 vs 하나씩 다시 = 6/10 (최소 0.9937) → 갈래로 생긴 차이는 다시 돌릴 때의 흔들림보다 크지 않음. 미리 정한 규칙 (갈래 쪽 다른 사진 ≤ 2 장) 은 4 장이라 안 맞음 → **하나씩 (공식 코드대로 한 프로세스)** 으로 감 (사용자 2026-11-26). 사진 수가 적어 약한 근거 | 사용자 2026-11-26 |
| 그림 저장 (2026-11-27~, A4 UMD 개발용부터) | inference/agent.py 132–134 줄: 사진마다 마스크 그림 image_with_mask.png 저장 (save_image_with_mask 호출 한 문장, 사진당 약 3.4 s = 8 %) | **속도 때문에 그림 저장 한 줄을 막음, 마스크와 채점에 영향 없음.** 공식 파일은 그대로 두고, 잡 안에서 그 한 문장 (3 줄) 만 주석 처리한 사본 inference/agent_nofig.py 를 만들어 돌림 (잡이 diff 로 3 줄만 다른지 확인, 아니면 멈춤). 채점에 쓰는 mask.png 는 그 앞 129 줄에서 그대로 저장. 스모크 뒤 mask.png 수 · image_with_mask.png 0 개 확인 (아니면 멈춤). 검출 그림 (Rex-Omni) 저장은 그대로 | 사용자 승인 2026-11-27 |
| 잡 수 (2026-11-27~) | — | 모델 올리기 횟수를 줄이려고 잡을 적게: UMD 개발용 = 잡 하나 (vLLM 한 번). test 는 벤치마크마다 잡 하나 (QOS 한 잡 최대 6 일, MaxWallPJ 8640 min) 로 낼 계획 — vLLM 올리기 7 번 → 3 번 (약 0.6–1.4 h 절약, 추측). 멈춤 감시 (sw_run.sh) 그대로 | 사용자 승인 2026-11-27 |

- 코드 읽기 (2026-11-26): A4 의 3DOI 길에서 3DOI 전용 처리 = (1) 읽기: <dir>/3doi_easy_reasoning_val.pkl, 깨진 사진 EK_frame_0000040462.jpg 하나만 뺌, 정답 마스크는 출력 폴더에 gt_mask.png 로 복사만 (2) 지시문: question → TASK (3) 출력 폴더 이름 = 사진 파일 이름. 크기 조정 · 후처리 (post_process · Spotter) · 물체 종류 사용은 데이터 종류와 무관 (agent.py 300–315, 종류별 분기 없음). answer 는 읽기만 하고 안 씀. → ReasonAff 에 그대로 써도 됨 (사진 파일 이름이 겹치지 않는지만 확인).

## 4. A4-Agent (Qwen3.5) — test 예측 (2026-11-27, design_tfgrpo.md §39.4, 채점은 최종 단계에서 한 번)

저장소 · 서버 · 생성 설정은 §2 · §3 과 같다 (cb83d39 한 줄도 안 바꿈, temperature 0.7 · max_tokens 8192 그대로, Dreamer 없음, 그림 저장 한 문장만 막은 사본, 하나씩).

| 곳 | 원래 | 바꾼 것 | 이유 |
|---|---|---|---|
| 정답 자리 | 3DOI 길: pkl mask_path 를 Image.open + gt_mask.png 로 복사. UMD 길: *_gt_mask.png 로 (사진, 행동) 을 정하고 복사 | 모두 빈 자리표 PNG (8×8 검정, 링크). 입력 = test 묶음 (id · image · trps 만, 정답 경로 없음) | test 정답을 여는 길을 아예 없앰 (사용자 규칙) |
| 사진 이름 | 3DOI: 원래 파일 이름 = 출력 폴더 | 3DOI: <id>.jpg 링크, ReasonAff: rat_<id>.png 링크 (출력 폴더가 겹치지 않게), UMD: 원래 이름 그대로 | 출력 폴더 이름만 달라짐, 프롬프트 · 사진 내용 같음 |
| task_object_class · answer | 3DOI pkl 값 | "" (프롬프트에 안 쓰임; 읽기 코드의 묶음 순서만 바뀜) | test 묶음에 칸이 없음 |
| 출력 폴더 | output/<종류>/<모델 이름> | 그 자리를 $AFF_ROOT/a4test/out/<벤치마크> 로 잇는 링크, 모델 이름 gpt-qwen3.5-27b-t<벤치마크> (서빙 이름도 같게) | test 전용 폴더 |
| 조각 | 한 번에 | 150 개씩 조각, 조각마다 --resume, 조각 경계에서 멈춤 표시 · 첫 조각 뒤 문턱 (그림 0 · 실패 ≤ 30) | 우선순위 양보 · 이어 하기 |
| 난수 | API 기본 (seed 없음) | 그대로 (클라이언트 seed 없음), vLLM 서버 seed 는 기본값 — 잡이 서버 로그의 값을 적음 | 개발용과 같은 설정, 한 번만 돌림 |

## 5. A4-Agent Dreamer (장면 생성) — 돌리지 않은 이유 (2026-11-28, 사용자 "A4 온도 점검 후속" 2, design_tfgrpo.md §42.4 · §43-2)

- 공식 설정 (device_map="balanced") 은 A6000 (48 GB) 한 장에서 오류로 멈춤: 스모크 잡 505165 (2026-11-27 22:05–23:31, <노드>), 218 s 뒤 RuntimeError (cpu · cuda:0 텐서 섞임) → 편집 0 장.
- 모델을 차례로 CPU 에 내리는 방식 (순차 CPU 오프로드 사본) 으로는 돌아감: 장당 약 24 분 (1,464 s, 그중 편집 1,424 s). 개발용 200 장이면 약 81 시간 (추측, 2 장에서 늘려 셈).
  - 메모리: GPU 최대 37.6 GB (같은 GPU 의 Thinker vLLM 25.5 GB 포함) · 프로세스 RSS 62 GB. 내려받기 54 GB (475 s) · vLLM 올리기 672 s. 90 분 마감 (DREAM_TIMEOUT) 까지 2 장 끝.
- 그래서 우리가 돌린 A4 는 모든 벤치마크에서 Dreamer 없이 돌림 (표기: "A4-Agent (Qwen3.5-27B NF4, Thinker+Spotter, Dreamer 없음)").
- 논문 보고값 (함께 인용): A4-Agent 논문 (arXiv 2512.14442) 표 4 "Ablation on Imagination on RAGNet-3DOI" — Dreamer (T-w-I) 있음 − 없음, gIoU: Qwen-2.5-VL-7B 58.48 → 63.02 (+4.54) · GPT-4o 62.30 → 63.94 (+1.64). cIoU 는 +0.61 · +3.87. → 3DOI gIoU 에서 +1.6 ~ +4.5.
  - 논문 표 5 의 차 표시 (+4.54 · +5.17) 는 표 4 의 차와 맞지 않음 (논문 안 불일치, 인용은 표 4 로).
- 2 장 비교 (Dreamer 있음 / 없음 IoU 0.746 / 0.747 · 0.839 / 0.006) 는 사진 수가 적어 근거로 쓰지 않음 (기록만).

## 6. A4-Agent 뽑기 설정 — 공식 코드의 두 길과 우리가 고른 설정 (2026-11-28, design_tfgrpo.md §43.4)

| 설정 | 온도 | 반복 벌점 | 출력 한도 | 어디서 |
|---|---|---|---|---|
| 공식 Qwen 길 | 탐욕 (1e-6) | 1.05 | 1,280 | inference/qwen_2_5vl_server.py + Qwen2.5-VL generation_config |
| 공식 API 길 | 0.7 | 없음 | 8,192 | utils/model_utils.py OpenAIInterface (우리 A4 실행 §2–§4 = 이 길 그대로) |
| 점검: 탐욕 8192 | 탐욕 (1e-6) | 1.05 | 8,192 | Qwen 길의 뽑기 값 + API 길의 출력 한도 (a4t0_patch.py, 요청 인자만 바꿈) |

- 점검 순서: (1) 공식 Qwen 길 값 그대로 (a4temp) → 1,280 에서 25 장 잘림 · 실패 26, 0.7 보다 −0.038. (2) 잘리지 않은 174 장만 비교 → 탐욕 +0.019. (3) 탐욕 8192 (a4g8) 로 개발용 200 → 규칙 (≥ +0.01 → 탐욕 8192, 아니면 0.7) 으로 하나를 골라 세 벤치마크에 씀.
- 고른 설정: **탐욕 8192** (temperature 1e-6 · repetition_penalty 1.05 · max_tokens 8192). 점검 a4g8 (잡 505878, A6000, 2026-11-29 02:36): 탐욕 8192 0.606 − 온도 0.7 8192 0.594 = +0.012 [−0.020, +0.042] ≥ +0.01 → 규칙대로 (구간은 0 을 포함; 규칙은 점 추정에 걸었음). 8192 에서 잘린 장 0 · 실패 1.
  - 공식 코드와의 관계: 뽑기 값 (온도 · 반복 벌점) = 공식 Qwen 길, 출력 한도 = 공식 API 길. 공식 두 길 어느 쪽과도 글자 그대로 같지는 않음 — 공식 Qwen 길의 1,280 한도는 우리 Qwen3.5-27B (생각 끈 채) 에서 25 / 200 장을 자름 (§6 점검 순서 1).
  - 표기: "A4-Agent (Qwen3.5-27B NF4, Dreamer 없음, 탐욕 · 출력 한도 8192)". 세 벤치마크 모두 이 설정 (UMD → ReasonAff → 3DOI 순으로 다시 돎).
  - 민감도 줄: 이미 끝난 온도 0.7 test 예측 (3DOI 1,012 장 · ReasonAff c01 150 장) 은 지우지 않고 민감도 줄로 ($AFF_ROOT/a4test/out/<벤치마크>; 탐욕 8192 는 $AFF_ROOT/a4test/out_g8/<벤치마크>).
- 보고서 문장 (사용자 2026-11-29): "두 설정은 3DOI 개발용에서 구분되지 않았다 (+0.012 [−0.020, +0.042]). 미리 정한 규칙에 따라 비교군에 유리한 쪽 (탐욕, 출력 한도 8192) 을 골랐다."
- A4 실패 처리 (test 채점 전에 정함, design §42.3): 오류로 마스크가 없는 항목 = 빈 마스크로 채점, 벤치마크별 실패 수를 표 주석에, 다시 돌려 채우지 않음.

## 7. SAM3 Agent — test 비교군에서 뺌 (2026-11-29, 사용자 "A4 설정 확정 후속" 4, design_tfgrpo.md §43.5)

- 스모크도 돌리지 않음. SAM3 Agent (Qwen3.5-27B NF4, 생각 켬) 는 48 GB GPU 가 필요했고 (A5000 24 GB 에서는 무게 18.05 GiB 뒤 KV 자리가 모자람, s3q_a5) 그 자리가 A4 에 쓰여서 비교하지 못함. 위 §0 표의 SAM3 Agent 줄은 계획 기록으로만 남김.
- **되돌림 (2026-11-30, 사용자 "최종 보고서용 보강" 0 · 3, design §44.3)**: SAM3 Agent (Qwen3.5) 를 비교군 줄에 다시 넣음 — 예측이 준비된 벤치마크에서만 싣고, 첫 채점 뒤 같은 채점 코드로 추가 채점. 먼저 A6000 에서 스모크 (3DOI 개발용 20 장, s3q.sh), A4 test 와 Dreamer 측정 뒤.
  - 바꾼 부분 = LLM 만 Qwen3.5-27B (NF4 vLLM, 생각 켬) 로. 그 밖 공식 sam3/agent 그대로 — 자세한 것은 sam3_agent_changes.md.

## 8. A4-Agent Dreamer — 실행 방식만 바꿔 다시 잼 (2026-11-30, 사용자 "최종 보고서용 보강" 1, design §44.1)

- 방법 · 공식 값은 그대로: Qwen/Qwen-Image-Edit-2509 bf16, dreamer 시스템 프롬프트 + 지시문으로 MLLM 이 쓴 편집 글, 30 걸음 · true_cfg_scale 4.0 · guidance_scale 1.0 · negative_prompt " " · torch.manual_seed(0) · 해상도 = 파이프라인 기본.
- 바꾼 것 (실행 방식만):
  - 공식 agent.py 는 사진마다 ① Dreamer 글 → ② 편집 → ③ Thinker + Spotter 를 한 프로세스에서 차례로 하고, 편집 모델을 device_map="balanced" 로 올림 (한 장 GPU 에서 오류, §5).
  - 우리는 ① 을 모든 사진에 먼저 (vLLM) → ② 편집 모델만 GPU 에 올려 enable_model_cpu_offload (컴포넌트 단위: 글 인코더 · 변환기 · VAE 를 하나씩 GPU 로) 로 모든 사진 → ③ 편집 그림 (PNG) 을 읽어 Thinker + Spotter. 글 · 그림은 $DATA_ROOT 에 저장.
  - 사본: agent_dr44_text.py (편집 · Thinker 앞에서 멈춤) · agent_dr44_think.py (글 · 그림을 파일에서 읽음) — 공식 agent.py 와 diff 는 design §44.1 에 적음. 편집 = a4dr44_edit.py (공식 dreamer() 와 같은 입력).
  - 뽑기 설정 = 확정한 탐욕 + 8192 (a4t0_patch, §6) — ① 의 글과 ③ 모두.
- A5000 (24 GB): 안 맞음 (변환기 bf16 40.86 GB, 잡 507537 OOM). A6000 측정 = A4 test 뒤 (a4dr44a.sh, 저장소에 없음 §21).
- 지난 스모크 (505165, 장당 24 분) 와의 차이: 그때는 Thinker vLLM (25.5 GB) 과 같은 GPU 에 편집 모델을 층 단위 (enable_sequential_cpu_offload) 로 옮김.

## 9. SAM3 Agent (Qwen3.5) — 스모크 다시 (2026-11-30 밤, 사용자 "SAM3 Agent — 내일 Results 표" A, design_tfgrpo.md §49)
- §7 (뺌) 은 사용자가 §44.3 에서 되돌렸고, 이번에 A4-Agent 와 같은 조건으로 맞춰 스모크부터 (본 실행은 사용자 승인 뒤).
- 공식 구현 (facebookresearch/sam3 sam3/agent, examples/sam3_agent.ipynb) 과 다른 점:
  1. MLLM: 공식 Qwen3-VL-8B-Thinking (vLLM) → Qwen3.5-27B, A4 와 같은 무게 · vLLM bitsandbytes NF4 (s3q.sh 와 같음).
  2. 생각: 공식 모델은 생각 모델 → 생각 끔 틀 (qwen35_nothink.jinja, A4 와 같음). §30.7-3 의 "SAM3 Agent 켬" 기록과 다름 — 사용자 "A4-Agent 와 같은 조건" 에 따름 (보고에 적음).
  3. 뽑기: 공식 send_generate_request 는 온도를 안 보냄 (서버 기본) → vLLM 서버 기본을 temperature 0 (탐욕) 으로 (--override-generation-config). 출력 한도 = 공식 기본 4,096 그대로 (A4 는 공식 OpenAI 길 8,192).
  4. 실행 자리: A5000 한 장에는 안 들어감 (§7 · §41.7) → A5000 두 장 (vLLM GPU 0 비율 0.90, SAM3 + 에이전트 GPU 1). 문맥 40,960 · 사진 8 장 · 로컬 경로 허용은 s3q.sh 그대로.
     → (2026-12-01 05:3x) A5000 두 장 설정은 vLLM 시작에서 실패 (GPU 0 KV 0.75 GiB < 2.68 GiB, 내 계산 실수) → A6000 한 장 (s3q3.sh, 비율 0.6, SAM3 같은 GPU = s3a_a6.sh 설정). 실행 자리만 바뀜.
  5. 마스크: 공식 출력 pred_masks (RLE) 의 합집합 (s3q_run.py, 예전 SAM3 Agent 실행과 같음). 마스크가 없으면 빈 마스크로 채점 (A4 실패 처리와 같음, §6).
- 그대로: 프롬프트 · 도구 · 반복 상한 100 · SAM3 신뢰도 0.5 · TF32 · bf16 autocast (공식 노트북 5 번 셀).
- (사용자 결정 2026-11-30 밤) **생각 끔으로 확정** — A4-Agent · 우리 방법이 모두 생각 끔이라 조건을 맞춤. design_tfgrpo.md §30.7-3 의 "SAM3 Agent 켬" 기록과 다름 (그 기록은 원래 MLLM 이 생각 모델이라 켠다는 계획이었음).
- 본 실행 (사용자 미리 승인): 스모크 (3DOI 개발용 20) 가 끝까지 · 실패 (상태 ok 아님) ≤ 10 % · 같은 입력 같은 답 (같은 글 두 번 · 앞 2 장 다시 → pred_masks 같음) 이면 같은 잡에서 바로 시작, 아니면 시작 안 함.
  순서 = 벤치마크마다 id 정렬 → random.Random(0).shuffle, 25 개씩 번갈아 ReasonAff → UMD → 3DOI. 마감 2026-12-01 09:20 (새 항목 안 맡음). 마감까지 끝난 것 = 벤치마크마다 Random(0) 순서의 앞 k 장 (고정 부분집합) — 채점은 이어진 앞부분만.
  A5000 ×2 (s3q2) + A4 3DOI · 2 차 채점 뒤 A6000 (s3a_a6) 이 같은 순서를 나눠 맡음. 정답을 읽지 않는 실행기 (s3a_run.py), 채점 = tfz49_s3a_score.py (1 차 채점과 같은 정답 · IoU · 영상 단위 붓스트랩, 같은 k 장에서 확정 · A4 · 기본 유지 · v1 나란히).

## 10. AffordanceVLM-7B · LISA-7B-v1 — Results 정성 비교 그림 사진에만 (2026-11-30 밤, 사용자 "다른 방법들의 실제 결과도", design_tfgrpo.md §53)
- 수치 표의 비교 줄이 아님 — 정성 비교 그림 (tfz52 그림 3 이 고른 test 사진 + 따로 그린 사진) 에만 돌림. 그림 칸 IoU 는 test 채점과 같은 셈 (정답 크기, I / (U + 1e-5)).
- 우리가 직접 돌린 설정 = 예전 실행 (InstructPart 600 · RAGNet 3DOI 100 · AED · Ego, SERAPH_STATUS §22–28) 과 같은 스크립트를 고치지 않고 씀 ($AFF_ROOT/code/affvlm_infer.py · lisa_infer.py):
  1. 정밀도: bf16, **양자화 없음** (A5000 24 GB 한 장, 예전 최대 17.1–17.2 GB). 환경 affvlm (torch 2.4.1+cu121, transformers 4.31.0, peft 0.4.0), flash-attn 없음.
  2. 가중치: AffordanceVLM-7B (HF Dongming97/AffordanceVLM, sha256 대조됨) · LISA-7B-v1 (HF xinlai/LISA-7B-v1). 시각 탑 openai/clip-vit-large-patch14.
  3. 프롬프트 = 각 저장소 chat.py 와 같음: AffordanceVLM = "You are an embodied robot. " + 지시문, LISA = 지시문 그대로 (llava_v1 대화 틀). 지시문 = test 묶음의 trps 그대로 (벤치마크 원문).
  4. 생성: 탐욕 (num_beams 1), max_new_tokens 512, 이미지 긴 변 1024. 마스크 = 첫 [SEG] (AffordanceVLM 은 [SEG]/[AFF]) 토큰의 마스크 (chat.py 와 같음), 로짓 > 0. 토큰이 없으면 빈 마스크.
- 논문 평가 코드와 다를 수 있는 점 (확인 못 함): 벤치마크별 공식 평가 프롬프트 · 후처리. UMD · ReasonAff 는 두 모델의 공식 평가 대상이 아님.

## 11. AffordanceVLM-7B · LISA-7B-v1 — UMD test 2,004 쌍 (→ 남으면 ReasonAff 600) 수치 비교 (2026-12-01 00:50~, 사용자 "우리 평가 설정으로 직접", design_tfgrpo.md §56)
- 잡 lmu 508331 (A5000 한 장, <노드>), 실행기 grpo_pipeline/lmrun.py, 잡 grpo_pipeline/lmu.sh, 채점 grpo_pipeline/tfz55_lmscore.py.
- 모델 · 설정 = §10 과 같음 (예전 실행 스크립트 $AFF_ROOT/code/affvlm_infer.py · lisa_infer.py 의 모델 부분을 그대로 옮김):
  1. 정밀도 bf16, 양자화 없음. 환경 affvlm (torch 2.4.1+cu121, transformers 4.31.0), flash-attn 없음.
  2. 가중치 AffordanceVLM-7B (Dongming97/AffordanceVLM) · LISA-7B-v1 (xinlai/LISA-7B-v1), 시각 탑 openai/clip-vit-large-patch14.
  3. 프롬프트 = 각 저장소 chat.py: AffordanceVLM = "You are an embodied robot. " + 지시문, LISA = 지시문 그대로, llava_v1 대화 틀. 지시문 = test 묶음의 trps (우리 UMD 지시문 · ReasonAff 원문).
  4. 탐욕 (num_beams 1), max_new_tokens 512, 이미지 긴 변 1024 (SAM 입력), CLIP 전처리 기본. 마스크 = 첫 [SEG] (AffordanceVLM 은 [SEG] 또는 [AFF]) 토큰의 SAM 디코더 마스크, 원래 크기에서 로짓 > 0. 토큰이 없으면 빈 마스크.
- 예전 스크립트와 다른 점: 정답을 읽어 IoU 를 바로 세던 줄과 겹쳐 그리기를 뺌 (실행기는 묶음 id · image · trps · group 만 읽음, assert). 출력 = 사진마다 마스크 png + json.
- 순서: 벤치마크마다 id 정렬 → Random(0) (SAM3 Agent 본 실행 · 채점과 같은 규칙). 두 모델이 한 장에 같이 안 올라가서 (각 약 16 GB) 200 장 구간마다 AffordanceVLM → LISA 번갈아 (같은 사진, 같은 순서). 끊기면 두 모델이 모두 끝낸 사진만 씀.
- 채점 = 1 차 채점과 같은 정답 (tfz46_lib.gt_of, > 0) · IoU (I / (U + 1e-5), 예측을 정답 크기로 최근접 맞춤) · 영상 단위 부트스트랩 (2,000 번, seed 0). 마스크 없음 · OOM · 오류 = 빈 마스크.
- 원 구현 · 논문 평가와 다를 수 있는 점 (확인 못 함): 두 모델의 공식 평가 대상은 UMD · ReasonAff 가 아님 → 공식 평가 프롬프트 · 후처리 · 여러 마스크 합치기 규칙이 없음; 우리는 chat.py 대화 방식 그대로.
  UMD 지시문은 우리 규칙 ("Find the part of the object in the center of the image that can <행동>") 이라 두 모델이 학습 때 본 형식과 다름.
- 결과 뒤 확인 (2026-12-01 04:40, 결과를 보고 설정을 바꾸지 않음 · 기록만): 저장소의 **검증 코드는 chat.py 와 다름** — LISA/utils/dataset.py 398–409 줄 · AffordanceNet/utils/dataset.py 434–445 줄 = 지시문 뒤에 " Please output segmentation mask." 를 붙이고, 답을 생성하지 않고 "[SEG]." (AffordanceNet/utils/aff_seg_dataset.py 420 줄은 "[AFF].") 로 강제해 마스크를 늘 만듦.
  우리 실행 (chat.py 방식 = 자유 생성) 에서는 ReasonAff 에서 [SEG] 없이 글로만 답한 사진이 LISA 254/600 (42%), AffordanceVLM 44/600 → 빈 마스크로 셈. UMD 는 두 모델 모두 2,004/2,004 마스크 있음.
  → ReasonAff 의 LISA 수치 (gIoU 0.127) 는 원 검증 방식보다 낮게 나왔을 수 있음. 다시 잴지는 사용자 결정 (실행 안 함).
- 실행 결과: UMD 2,004 · ReasonAff 600 모두 끝 (04:34). 사진당 평균 AffordanceVLM 2.8 초 (UMD) · 3.5 초 (RA), LISA 1.2 초 (UMD) · 4.3 초 (RA, 글 답이 길어짐). 결과 out/tfz55/lm_score.json (1 차 채점 s1 기준; 2 차 채점 뒤 side46_2 가 s2 기준으로 다시 냄).
- (사용자 2026-12-01 09:4x 결정) ① ReasonAff 를 원 검증 형식 (지시문 뒤 " Please output segmentation mask.") 으로 다시 재는 것 = 미팅 뒤에 (급하지 않음, 아직 대기열에 안 넣음). ② UMD 지시문 형식 각주를 닮 — 아래 문구.
  - 고침: 위 "UMD 지시문은 우리 규칙" 의 문장은 A4-Agent 공개 코드 (inference/agent.py 240 줄) 가 만드는 문장이고, test 묶음 trps 가 그것과 같음 (a4t_prep.py 39 줄에서 대조). 모든 방법에 같은 문장.
  - 각주 (한): "UMD 지시문은 모든 방법에 같은 문장('Find the part of the object in the center of the image that can <행동>', A4-Agent 공개 코드의 문장)을 주었다. 이 형식은 AffordanceVLM·LISA가 학습 때 본 지시문 형식과 다르다."
  - 각주 (영): "UMD: all methods receive the same instruction, 'Find the part of the object in the center of the image that can <action>' (from the A4-Agent public code); this differs from the instruction format AffordanceVLM and LISA were trained on."

## 12. AffordanceVLM-7B · LISA-7B-v1 — 3DOI test 추가 · ReasonAff 원 검증 형식 (사용자 2026-12-02 "C-1", design_tfgrpo.md §58-C1)
- 잡 lmu58.sh (A5000 한 장), 실행기 lmrun.py (aa46e56896432d48: --bench tfz2 · --fmt val 추가), 채점 tfz55_lmscore.py (71bbee5987365dbd: --models · --tag 3doi 추가, 셈은 그대로).
- 3DOI test 1,012: §11 과 같은 chat.py 방식 (자유 생성, 첫 [SEG]/[AFF] 토큰 마스크, 토큰 없으면 빈 마스크). 지시문 = test 묶음 trps (RAGNet 3DOI 질문 원문).
- ReasonAff 600 원 검증 형식 (--fmt val): 두 저장소의 검증 데이터 코드 (LISA/utils/dataset.py 398–409 · AffordanceNet/utils/dataset.py 434–445, ValDataset 의 is_sentence 길) 그대로
  = 프롬프트 "<image>\n {지시문} Please output segmentation mask." (llava_v1 틀, 이미지 토큰 앞뒤 표시) + 답 "[SEG]." 를 넣고, 생성 없이 model(…, inference=True) 한 번 (train_ds.py validate 와 같은 forward). 마스크 = pred_masks[0][0] > 0.
  - 원 검증과 다른 점: 정답 마스크 대신 같은 크기의 빈 자리를 넘김 (forward 는 정답 모양만 씀, 실행기는 정답을 안 읽음). 한 사진에 지시문 하나.
  - AffordanceVLM 의 다른 검증 형식 (aff_seg_dataset.py AffValDataset: "You are an embodied robot. What is the affordance map of {물체} in this image?" + "[AFF].") 은 물체 이름을 받는 꼴이라 ReasonAff 질문 문장에는 안 맞아 쓰지 않음 (두 모델 모두 ValDataset 형식).
- 보고: ReasonAff 는 chat 형식 (§11) 과 검증 형식 두 값을 같이.

- 두 형식 값 (gIoU / cIoU, 1 차 채점 코드, 전체 사진; 대화 형식 값은 지우지 않고 둠. 검증 형식 UMD · 3DOI = lmv58 511630, 12-03 21:01, 모두 ok · no_pred 0):

  | 벤치마크 | AffordanceVLM 대화 | AffordanceVLM 검증 | LISA 대화 | LISA 검증 |
  |---|---|---|---|---|
  | ReasonAff 600 | 0.259 / 0.195 (no_pred 44) | 0.332 / 0.313 | 0.127 / 0.111 (no_pred 254) | 0.224 / 0.200 |
  | UMD 2,004 | 0.268 / 0.159 | 0.285 / 0.137 | 0.242 / 0.080 | 0.212 / 0.070 |
  | 3DOI 1,012 | 0.373 / 0.362 | 0.312 / 0.235 | 0.221 / 0.154 (no_pred 10) | 0.223 / 0.149 |

  표 1 (최종보고서) 에는 검증 형식 (= 저장소 검증 코드 형식) 을 쓰고, 대화 형식은 이 문서에만 둠 (사용자 2026-12-03).
  두 형식 차이 (검증 − 대화, gIoU): AffordanceVLM RA +0.073 · UMD +0.017 · 3DOI −0.061, LISA RA +0.097 · UMD −0.030 · 3DOI +0.002. 형식이 어느 쪽에 유리한지는 벤치마크마다 다름 (구간 안 셈, 기록만).

## 13. VASA — training-free 비교군 (사용자 2026-12-02 "B" · 저녁 일정 조정 2, design_tfgrpo.md §58-B2)
- 코드: Wayne2Wang/VASA 커밋 7310a0b (MIT), SAM3 2345a4ad (SAM3 Agent 와 같은 커밋). 저장소 파일은 바꾸지 않음 ($AFF_ROOT/vasa_repo, 실행기 vas58_run.py 가 불러 씀).
- 모델: Qwen3.5-27B NF4 (vLLM, SAM3 Agent 와 같은 서버 설정, 생각 끔 틀, temperature 0). 원 저장소 권장 = API 모델 또는 Qwen3-VL-32B-Thinking.
- 그대로: 프롬프트 · 도구 · 반복 한도 (max_rounds 20) · 출력 한도 (max_tokens 10,000) · 그림 축소 (2) · 오류 복구 (demo.py · src/inference.py segment() 기본값).
- 바꾼 점 (예측 내용에는 안 닿음): ① SAM3 · VLM 연결을 사진마다 새로 만들지 않고 재사용 ② VLM 요청 시간 한도 120 s → 1,200 s (로컬 서버는 10,000 토큰 출력이 120 s 를 넘을 수 있음)
  ③ trace html 안 만들고, 사진마다 중간 그림은 지움 (대화 기록 · SAM3 출력 json 은 남김) ④ 오류 · 마스크 없음 = 빈 마스크 (다른 비교군과 같음).
- 사진: 벤치마크마다 Random(0) 고정 목록 앞 200 장 (세 벤치마크 모두) → 300 장. 채점 = SAM3 Agent 와 같은 코드.
- 알려진 위험 (가짜 시험에서 봄, 원 동작 그대로 둠): 첫 답에 읽을 수 있는 도구 호출이 없으면 경고가 잘려 나가고, 탐욕 디코딩이라 같은 답을 되풀이해 20 번을 다 쓰고 빈 마스크로 끝날 수 있음. 스모크가 budget_exhausted 수를 찍음.

## 14. Evol-SAM3 — training-free 비교군 (사용자 2026-12-02 "B" · 저녁 일정 조정 2, design_tfgrpo.md §58-B2)
- 코드: AHideoKuzeA/Evol-SAM3 @29b46c2 (2512.24702, LICENSE 파일 = MIT; README 배지는 Apache). 원 코드를 evo58_upstream.py 로 글자 그대로 옮기고 고친 곳마다 "# EVO58" (생성 때 고침이 한 번씩 들어갔는지 확인). 받은 사본에 빠진 src/utils.py 는 같은 커밋에서.
- ① 모델: Qwen2.5-VL-7B → Qwen3.5-27B NF4 (HF transformers, bitsandbytes nf4, bf16 계산 = 우리 판단 모델과 같은 적재), 생각 끔, 탐욕 (do_sample=False), 새 토큰 256 (원과 같음). 그림은 임시 jpg 대신 바이트 → PIL, 해상도 = Qwen3.5 processor 기본.
- ② 상자 좌표: 원 프롬프트 ("ABSOLUTE PIXEL COORDINATES … {width}x{height}") 그대로. Qwen3.5 가 0–1000 으로 답하면 화소로 바꿈 — 개발용 ReasonAff 5 장 규칙으로 정함 (결과 out/evo58/coord.json; 1000 넘는 값이 있으면 절대 화소, 아니면 정답 상자와 더 맞는 해석, 같으면 0–1000). 원 파서 (정수 4 개 정규식) 그대로.
- ③ 겉보기 판정 3 갈래 동시 처리 (ThreadPoolExecutor 3) → 차례로 (같은 물음, 탐욕이라 답 같음). eval(query) → ast.literal_eval. 사진마다 random.seed(0).
- ④ SAM3: 원 저장소의 sam3 사본 대신 공식 sam3 + sam3.pt (SAM3 Agent 와 같음). predict · predict_box 본체는 원과 같고 bf16 autocast 안에서 (공식 예제 · SAM3 Agent 와 같음; 원은 fp32). 원 사본과 공식판이 같은지는 비교 안 함.
- ⑤ 설정: configs/ReasonSeg_7B.yaml evolution 값 · main.py 기본값 (arena, double, hybrid) · reason_seg 프롬프트. 사진 = SAM3 Agent 와 같은 Random(0) 앞 200 장 (→ 300 장), 실패 · 마스크 없음 = 빈 마스크, 채점 같은 코드.
- ⑥ 환경: sam3 env + qwen35 env 의 bitsandbytes · fla 링크 (설치 없음). causal_conv1d 없음 → transformers torch 대체 구현 (속도만 다름).

## 15. Affordance-R1 — 학습 기반 비교군 (사용자 2026-12-02 "C-1" · 저녁 "A5000 에 VR 나 Affordance-R1 하나", design_tfgrpo.md §58-C1)
- 코드 hq-King/Affordance-R1 @9471404 (Apache-2.0), 가중치 hqking/affordance-r1 @a6834094 (MIT), SAM2 facebook/sam2-hiera-large @e6a8e880 (공식 기본값).
- 그대로 따름: evaluation_scripts/evaluation_aff_r1.py (ReasonAff) · zero_shot.py process_image (UMD · 3DOI) — Qwen2.5-VL bf16 + flash_attention_2, 사진 840×840 BILINEAR, QUESTION_TEMPLATE · 예시 답 글자 그대로, 탐욕, max_new_tokens 1024,
  `<answer>` JSON 의 상자 · 점 → 원 크기, SAM2 상자 + 점 → 점수 1 위 마스크 합집합 (bf16 autocast).
- 지시문 = 우리 test 묶음 trps. ReasonAff 는 `.lower().strip(".\"?!")` (평가 코드), UMD · 3DOI 는 `.lower().strip(".")` (zero_shot.py). UMD 문장은 모든 방법에 같은 A4 공식 문장 (논문의 "What part of the {category} …" 아님).
- 다른 점: ① transformers 4.51.3 (공식 requirements 판), torch 2.5.1 cu121 (README 는 2.6.0) ② 묶음 크기 8 (공식 50, 왼쪽 채움이라 출력이 아주 조금 다를 수 있음), 메모리 부족이면 한 장씩
  ③ 정답 IoU 계산 줄을 빼고 채점은 tfz55 (1 차 채점 코드) ④ 답을 못 읽음 / 상자 0 개 = 빈 마스크 (공식도 교집합 0), SAM 오류 = 빈 마스크 (공식은 그 사진을 건너뜀).
- Vision Reasoner 는 저장소 작업 분배기 · 자체 모델 클래스까지 들여와야 해 준비가 더 커서 하지 않음 (사용자 "둘 중 하나만 해도 돼").

## 16. Vision Reasoner — 학습 기반 비교군 (사용자 2026-12-03 "Vision Reasoner 추가, 원래 평가 형식", design_tfgrpo.md §58-C1 VR)
- 코드 JIA-Lab-research/VisionReasoner @c013132276d8 (Apache-2.0), 가중치 Ricky06662/VisionReasoner-7B @d27f35b2, SAM2 facebook/sam2-hiera-large (Affordance-R1 과 같은 캐시).
- 그대로 따름: evaluation/evaluation_segmentation.py → VisionReasonerModel.segment_objects_batch — Qwen2.5-VL bf16 + flash_attention_2, 사진 840×840 BILINEAR, DETECTION_TEMPLATE · 예시 답 글자 그대로,
  지시문 .lower().strip(".\"?!"), 탐욕, max_new_tokens 2048, `<answer>` JSON 의 상자 · 점 → 원 크기, SAM2 상자 + 점 → 점수 1 위 마스크 합집합 (autocast 없음, 원과 같음). 세 벤치마크 모두 이 형식 (affordance 전용 평가 형식 없음).
- 지시문 = 우리 test 묶음 trps (UMD 는 모든 방법에 같은 A4 공식 문장).
- 다른 점: ① 작업 분배기 TaskRouter-1.5B 를 안 올림 (분할 평가 경로 segment_objects_batch 는 안 씀) ② env = Affordance-R1 과 같은 affr1 (transformers 4.51.3, torch 2.5.1; 저장소 requirements 는 판 고정 없음, 가중치 config 4.49.0)
  ③ 묶음 크기 8 (원 16, 왼쪽 채움이라 출력이 아주 조금 다를 수 있음), 메모리 부족이면 한 장씩 (원은 그 묶음 전체 빈 마스크) ④ 정답 IoU 줄 빼고 채점 tfz55 ⑤ 답을 못 읽음 / 상자 0 개 · SAM 오류 = 빈 마스크 (원과 같음).

## 12 더함. AffordanceVLM · LISA — 3DOI · UMD 도 검증 형식 (2026-12-03, 사용자 "각 모델의 원래 평가 형식" — 학습 기반 4 개 모두에 적용, 사용자 확인함)
- lmv58.sh: §12 의 검증 형식 (" {지시문} Please output segmentation mask." + "[SEG]." 강제, 생성 없이 forward) 을 3DOI 1,012 · UMD 2,004 에. 출력 out/lmu/{affvlm,lisa}_val/, 채점 lm_score_{3doi,umd}_val.json. chat 형식 값은 같이 둠.

## 17. 학습 기반 모델 — 원래 평가 형식 다시 확인 (2026-12-04, design_tfgrpo.md §58-재현 확인)
- AffordanceVLM: 표 1 에 쓴 "검증 형식" (§12) 은 AffordanceNet 저장소의 ReasonSeg 용 ValDataset 경로 (" Please output segmentation mask." + "[SEG].") 로, RAGNet 이 affordance 숫자를 낸 경로가 아님.
  RAGNet 3DOI 공식 경로 = ReasonAffValDataset (bf5a171 utils/reason_aff_dataset.py 313–317): "You are an embodied robot. " + 질문, 답 = pkl answer 문장 + " [AFF]." 강제. → lmrun.py --fmt ragval 로 3DOI 다시 (lmr58.sh).
  answer 문장은 부위를 말로 알려 주는 주석이라 이 값에는 각주. ReasonAff · UMD 에는 RAGNet 공식 평가가 없음 (answer 문장 없음) → 칸 표기는 사용자 결정 대기.
- LISA (저장소 ValDataset) · Affordance-R1 (zero_shot.py) · Vision Reasoner (segment_objects_batch) 는 원 평가 경로와 같음 (§12 · §15 · §16).
- 벤치마크 학습 사용: Affordance-R1 만 ReasonAff 로 학습 (논문 §5.1). 나머지 셋은 세 벤치마크 모두 학습에 안 씀 (근거 design_tfgrpo.md §58-재현 확인).
- (12-04 16:42 결과) AffordanceVLM 3DOI RAGNet 공식 경로 (lmr58 512550, A5000, 586 s, 1,012 장 실패 0): gIoU 0.377 · cIoU 0.387 (part 0.266 / 0.162 · whole 0.451 / 0.438) → 논문 38.1 과 0.4 점 차. out/tfz55/lm_score_3doi_ragval.json.
  표 1 (사용자 결정 4): 이 값은 본문 칸에 안 넣음 — 부록 · 각주 "주석된 정답 문장을 입력으로 받는 형식", 논문 값 38.1 에도 같은 각주. 본문 칸은 힌트 없는 두 형식 중 높은 값 (3DOI 대화 형식 0.373) 그대로.

## 18. 저장소에 넣지 않은 고친 사본 두 개 — 링크 · 커밋 · 바꾼 곳 (2026-12-07, 사용자 "저장소 질문에 대한 답" 추가 1)
원 저장소 코드를 옮긴 파일은 공개 저장소에 넣지 않는다. 아래 설명대로 각자 원 저장소에서 만든다.

**(1) a4t0_patch.py — A4-Agent 뽑기 설정 (§6 "탐욕 8192")**
- 원 코드: github.com/EnVision-Research/A4-Agent @cb83d39. 저장소에 LICENSE 파일이 없다 (서버 사본 확인, 2026-12-07).
- 바꾸는 함수: `utils/model_utils.py`의 `OpenAIInterface.generate`. 원 함수를 같은 이름의 함수로 바꿔 끼운다 (`mu.OpenAIInterface.generate = generate`).
- 바꾼 곳은 요청 인자 셋뿐이다.
  - `temperature` 0.7 → 1e-6
  - `max_tokens` 8192 → 환경 변수 `A4T0_MAXTOK` (최종 실행 8192, 기본 1280)
  - `repetition_penalty` 1.05 추가 (vLLM `extra_body`)
- 메시지 만들기 · 그림 처리 (`_process_image`) · 재시도 (`_retry_operation`)는 원 함수 그대로다.
- 더한 곳: 부를 때마다 기록 한 줄 (환경 변수 `A4T0_LOG`의 jsonl): 시각 · 잡 번호 · 표본 폴더 (부르는 쪽 `output_dir`) · `finish_reason` · 출력 토큰 수.
- 쓰는 법: 이 모듈을 `inference/`에 두고, `inference/agent.py`를 복사하면서 14줄 뒤에 `import a4t0_patch` 한 줄을 넣는다. 그림 저장 132–134줄은 주석으로 막는다 (scripts/a4g8.sh 32줄. a4t.sh · a4d58.sh는 저장소에 없음, §21).
- 이 파일이 없으면 a4g8.sh · a4temp.sh가 `cp`에서 멈춘다 (a4t.sh · a4dr44a.sh · a4d58.sh도 그랬다. 이 셋은 §21).

**(2) evo58_upstream.py — Evol-SAM3 원 코드 + 고친 곳 (§14)**
- 원 코드: github.com/AHideoKuzeA/Evol-SAM3 @29b46c2 (LICENSE 파일 MIT). 원 파일을 그대로 옮기고 고친 곳마다 `# EVO58` 표시를 했다.
- 고친 곳은 §14 ①–⑥이다: 모델 적재 (Qwen3.5-27B NF4, 탐욕), 상자 좌표 0–1000 → 화소, 겉보기 판정 차례로 처리, `eval` → `ast.literal_eval`, 공식 sam3 사용, 설정값.
- 실행기 evo58_run.py가 `import evo58_upstream`으로 부른다. 이 실행기도 저장소에 넣지 않았다 (§20).

## 19. AffordanceVLM-7B · LISA-7B-v1 실행기 — 저장소에 넣지 않음, 다시 만드는 법 (2026-12-07, 사용자 "저장소 결정" 2 (c))
`lmrun.py` (표 1 숫자), `affvlm_infer.py` · `lisa_infer.py` (정성 그림)는 원 저장소의 `chat.py` · `evaluate()`를 이름만 바꿔 다시 쓴 줄이 있어 공개 저장소에 넣지 않는다. 결과 JSON은 그대로 둔다. 아래대로 각자 다시 만든다.

**원 저장소와 가중치**
- LISA: github.com/dvlab-research/LISA @3cb2d43 (Apache-2.0). 가중치 HF `xinlai/LISA-7B-v1`.
- AffordanceVLM: github.com/wudongming97/AffordanceNet @bf5a171 (LICENSE 파일 없음). 가중치 HF `Dongming97/AffordanceVLM` (AffordanceVLM-7B).
- 두 모델 모두 시각 탑 `openai/clip-vit-large-patch14`. bf16, 양자화 없음, A5000 24 GB 한 장 (모델 하나씩 올림).
- 환경: torch 2.4.1+cu121, transformers 4.31.0, peft 0.4.0, flash-attn 없음 (LISA requirements와 같은 판, results_lisa.md).

**따라 쓴 원 함수** (저장소 폴더를 `sys.path`에 넣고 cwd로 둔 채 `model.*` · `utils.utils`를 import해서 씀)
- 모델 적재: 각 저장소 `chat.py`의 `main()` 앞부분. 토크나이저 (`use_fast=False`, `model_max_length=512`, `padding_side="right"`, pad = unk) → `add_tokens("[SEG]")` (AffordanceVLM은 `"[AFF]"`도) → `*ForCausalLM.from_pretrained(..., vision_tower, seg_token_idx[, aff_token_idx])` → `initialize_vision_modules` → bf16 · cuda.
- 사진 전처리: `chat.py`의 `preprocess()` (화소 평균 · 표준편차 정규화, 1024 정사각으로 채움), `ResizeLongestSide(1024)`, `CLIPImageProcessor`.
- 대화 형식의 마스크: 모델의 `evaluate()` (LISA.py · AffordanceVLM.py)와 같은 계산. 탐욕 (`num_beams=1`), `max_new_tokens=512`.
- 일반 분할 형식의 마스크: 모델 `forward(..., inference=True)`. 입력은 `utils/dataset.py`의 `ValDataset` 문장 형식 (LISA 398–409줄, AffordanceNet 434–445줄).

**입력 형식 두 가지** (대화 틀 `llava_v1`, `<image>`는 `<im_start><image><im_end>`로 바꿈, 지시문 = test 묶음의 문장 그대로)
1. 대화 형식 (`chat.py`와 같음)
   - 사람: `<image>\n` + 지시문 (AffordanceVLM은 앞에 `"You are an embodied robot. "`)
   - 모델: 빈 칸 → 자유 생성
   - 마스크 = 첫 `[SEG]` (AffordanceVLM은 `[SEG]` 또는 `[AFF]`) 토큰의 SAM 디코더 출력, 원래 크기에서 로짓 > 0. 토큰이 없으면 빈 마스크.
2. 일반 분할 형식 (`ValDataset`과 같음)
   - 사람: `<image>\n {지시문} Please output segmentation mask.` (지시문 앞뒤 공백 제거)
   - 모델: `[SEG].`로 채워 둠 → 생성 없이 forward
   - 마스크 = 첫 마스크, 로짓 > 0.
- (부록 표 1-D, 3DOI · AffordanceVLM만) RAGNet 공식 경로: 사람 `<image>\nYou are an embodied robot. ` + 질문, 모델 = 주석된 answer 문장 + `" [AFF]."` (`utils/reason_aff_dataset.py` 313–317줄, `scripts/evaluate.sh --eval_reason_aff`). 정답 문장을 입력으로 받으므로 본문 칸에는 쓰지 않았다.
- 표 1 본문 칸은 두 형식 중 gIoU가 높은 쪽이다 (final_results.md §1 †).

**출력과 채점**
- 사진마다 `<id>.json` (status = ok · no_pred · oom · error, 토큰 수, 걸린 시간)과 마스크 `<id>.png` (0 · 255)를 `$AFF_ROOT/out/lmu/<모델>[_val|_ragval]/<벤치마크>/`에 쓴다.
- 채점: `grpo_pipeline/tfz55_lmscore.py` (저장소에 있음). 우리 방법과 같은 코드다.
  - 정답 = `tfz46_lib.gt_of` (정답 > 0).
  - 예측을 정답 크기로 최근접 보간.
  - IoU = I / (U + 1e-5), 둘 다 비면 1.
  - no_pred · oom · error = 빈 마스크.
  - gIoU = 사진별 IoU 평균, cIoU = ΣI / ΣU, 영상 단위 부트스트랩 2,000번 (seed 0, `groups42.json`).
- 이 실행으로 나온 결과 파일: `results_tfz58/1204/lm_score_{ra,umd,3doi}_val.json`, `results_tfz58/1203/lm_score_chat_ra.json`, `results_tfz58/1203/lm_score_3doi.json`, `results_tfz55/lm_score_umd_s1.json`, `results_tfz58/1204/lm_score_3doi_ragval.json`.
- `scripts/lmu.sh` · `lmu58.sh` · `lmv58.sh` · `lmr58.sh` · `lmfig.sh`는 이 실행기를 부르므로, 위대로 만든 뒤에 돈다.

## 20. Affordance-R1 · Vision Reasoner · Evol-SAM3 실행기 — 저장소에 넣지 않음, 다시 만드는 법 (2026-12-08, 사용자 "복사본 3개는 (가)")
`affr1_run.py` · `vr58_run.py` · `evo58_run.py`에는 원 저장소의 프롬프트 틀과 함수 본문을 글자 그대로 옮긴 줄이 있어 공개 저장소에 넣지 않는다. 이 실행기를 부르던 잡 스크립트 `affr58.sh` · `vr58.sh` · `evo58.sh`도 함께 뺐다. 결과 JSON과 채점 코드(`grpo_pipeline/tfz55_lmscore.py`, `grpo_pipeline/evo58_score.py`)는 그대로 둔다. 아래대로 각자 다시 만든다.

**세 실행기 공통**
- 입력: test 묶음(`tp_bundle.py`가 만든 `$AFF_ROOT/test_pools/bundles/*.json`)의 `id` · `image` · `trps` · `group`만 읽는다. 정답은 읽지 않는다.
- 사진 순서: 벤치마크마다 id 정렬 → `random.Random(0).shuffle`.
- 실패(답을 못 읽음 · 상자 0개 · 오류 · 메모리 부족)는 빈 마스크로 센다. 다른 비교군과 같다.

**(1) Affordance-R1 (표 1)**
- 원 저장소: github.com/hq-King/Affordance-R1 @9471404 (Apache-2.0). 가중치 HF `hqking/affordance-r1` @a6834094. SAM2 HF `facebook/sam2-hiera-large`.
- 환경: transformers 4.51.3, torch 2.5.1+cu121, `qwen_vl_utils`, sam2 @2b90b9f, flash-attn (없으면 sdpa).
- 따라 쓸 원 코드: `evaluation_scripts/evaluation_aff_r1.py` (ReasonAff), `zero_shot.py`의 `process_image` (UMD · 3DOI). 프롬프트 틀 `QUESTION_TEMPLATE`, 예시 답, `<answer>` 읽기 함수 `extract_bbox_points_think`는 원 파일의 것을 그대로 쓴다.
- 처리 순서: `Qwen2_5_VLForConditionalGeneration` bf16 → processor `padding_side="left"` → 사진 RGB를 840×840 BILINEAR로 → 지시문은 ReasonAff `trps.lower().strip(".\"?!")`, UMD · 3DOI `trps.lower().strip(".")` → 탐욕(`do_sample=False`), `max_new_tokens` 1024 → `<answer>` JSON의 `bbox_2d` · `point_2d`를 (원 너비/840, 원 높이/840)로 늘림(+0.5 내림) → SAM2 `set_image(원 사진)` → 상자 · 점마다 `predict`, 점수 1위 마스크의 합집합 (`inference_mode` + bf16 autocast).
- 바꾼 점: §15 ①–④ (정답 IoU 줄 뺌, 묶음 크기 8 (원 50), 메모리 부족이면 그 묶음을 한 장씩 다시, SAM 오류 = 빈 마스크).

**(2) Vision Reasoner (표 1)**
- 원 저장소: github.com/JIA-Lab-research/VisionReasoner @c013132276d8 (Apache-2.0). 가중치 HF `Ricky06662/VisionReasoner-7B` @d27f35b2. SAM2 HF `facebook/sam2-hiera-large`. 환경은 Affordance-R1과 같다.
- 따라 쓸 원 코드: `evaluation/evaluation_segmentation.py` → `vision_reasoner/models/vision_reasoner_model.py`의 `VisionReasonerModel.segment_objects_batch`. 프롬프트 틀 `DETECTION_TEMPLATE`, 예시 답, `extract_bbox_points_think`는 원 파일의 것을 그대로 쓴다.
- 처리 순서: (1)과 같되 지시문은 세 벤치마크 모두 `trps.lower().strip(".\"?!")`, `max_new_tokens` 2048, SAM2는 autocast 없음 (원 `generate_masks`와 같음).
- 바꾼 점: §16 ①–⑤ (작업 분배기 TaskRouter-1.5B를 올리지 않음, 묶음 크기 8 (원 16), 메모리 부족이면 한 장씩 다시, 정답 IoU 줄 뺌).

**(1) · (2) 출력과 실행 순서**
- 출력: 사진마다 `$AFF_ROOT/out/lmu/<affr1|vr>/<태그>/<id>.png` (마스크가 있을 때, 0 · 255)를 먼저, 그다음 `<id>.json` (`status` = ok · no_pred · oom · error, `sec` = 걸린 시간)을 쓴다. json이 있는 사진은 건너뛴다.
- 실행 순서
  1. 스모크: ReasonAff 순서의 앞 20장. error + oom > 2장 또는 no_pred > 10장이면 멈춘다. IoU는 보지 않는다.
  2. 본 실행: ReasonAff 600 → 3DOI 1,012 → UMD 2,004 순서로 세 벤치마크 전체.
  3. 채점: `T46_SCORE_OK=1 python grpo_pipeline/tfz55_lmscore.py --tag <ra|umd|3doi> --models affr1 --suffix affr1` (Vision Reasoner는 `--models vr --suffix vr`).
- 결과 파일: `results_tfz58/1204/lm_score_{ra,umd,3doi}_{affr1,vr}.json`.

**(3) Evol-SAM3 (표 2)**
- 원 저장소: github.com/AHideoKuzeA/Evol-SAM3 @29b46c2 (LICENSE 파일 MIT). 먼저 §18 (2)대로 `evo58_upstream.py`를 만든다.
- 실행기가 하는 일
  - 판단 모델: Qwen3.5-27B NF4 (HF transformers + bitsandbytes nf4, bf16 계산 = `grpo_pipeline/tfz36_gpu.py`의 적재와 같음), 생각 끔 틀(`enable_thinking=False`), 탐욕, `max_new_tokens` 256 (원 `generate`와 같음).
  - SAM3: 공식 sam3 @2345a4a + `sam3.pt` (SAM3 Agent와 같은 적재). `predict` · `predict_box`는 원 `SAM3Engine`의 본문을 그대로 쓰고, bf16 autocast 안에서 부른다.
  - 설정: 원 `configs/ReasonSeg_7B.yaml` (n_pop 4 · 세대 2 · r_init 0 · pei 1.0 · theta_pei 3 · theta_iou 0.95 · arena_skip 0.85 · 싸움 2 · sam_conf 0.6) + `main.py` 기본값 (arena · double · hybrid), `reason_seg` 프롬프트.
  - 상자 좌표: §14 ② 규칙. 본 실행 전에 개발용 ReasonAff 앞 5장으로 절대 화소인지 0–1000인지 정한다 (이때만 개발용 정답을 읽음).
- 사진: SAM3 Agent(`grpo_pipeline/s3a_run.py`)와 같은 순서의 앞 300장, ReasonAff → UMD → 3DOI.
- 출력: `$AFF_ROOT/a4test/evo58/<태그>/<id>/` 아래 `mask.png` (0 · 255, 마스크가 없으면 만들지 않음), `meta.json` (`status`), 실패면 `FAILED.txt`.
- 실행 순서
  1. 좌표 규칙 정하기.
  2. 스모크: ReasonAff 앞 20장. 실패(`status` ≠ ok)가 10% 이하면 통과.
  3. 본 실행: 벤치마크마다 앞 300장.
  4. 채점: `T46_SCORE_OK=1 python grpo_pipeline/evo58_score.py --upto 300`. 표 2 숫자는 `python grpo_pipeline/tfz58_t2.py --cap 300`이 다른 방법과 함께 계산한다.
- 결과 파일: `results_tfz58/1204/t2_1206b_final300.json`.

## 21. A4-Agent 실행 스크립트 5개와 RAGNet 방식 재채점 — 저장소에 넣지 않음, 다시 만드는 법 (2026-12-08, 사용자 "남은 복사 줄 정리")
아래 파일에는 A4-Agent(LICENSE 파일 없음) 또는 AffordanceNet · LISA의 원 코드 줄이 글자 그대로 들어 있어 공개 저장소에 넣지 않는다. 우리 방법의 실행 · 채점 · 데모는 이 파일들을 쓰지 않는다. 결과 JSON은 그대로 둔다. 원 코드 줄은 여기에도 옮기지 않고, 바꾼 내용만 말로 적는다.

**(1) A4-Agent 실행 스크립트 `a4t.sh` · `a4r.sh` · `a4u.sh`** (각각 test 예측(표 1), ReasonAff 개발용 200, UMD 개발용 200)
- 뺀 까닭: 그림 저장을 막은 사본이 원본과 정확히 그 줄만 다른지 확인하는 패턴에, 원 `inference/agent.py`의 그림 저장 호출 문장을 그대로 적어 두었다.
- 원 코드: github.com/EnVision-Research/A4-Agent @cb83d39. 원 파일은 바꾸지 않는다.
- 사본 만들기
  - 그림 저장 끔: `inference/agent.py`에서 132–134줄(겹친 그림 `image_with_mask.png`를 저장하는 호출 한 문장)만 주석으로 막은 사본 `inference/agent_nofig.py`를 만든다. 채점에 쓰는 `mask.png`는 그 앞에서 그대로 저장된다.
  - 확인: `diff`로 사본과 원본을 비교해 바뀐 줄이 3줄(탐욕 설정이면 §18 (1)의 `import a4t0_patch` 한 줄을 더해 4줄)뿐인지, 바뀐 줄이 모두 `#`으로 시작하는지 본다. 스모크 뒤에는 `mask.png` 수와 `image_with_mask.png` 0개를 확인한다.
- 판단 모델 서버: vLLM으로 Qwen3.5-27B를 bitsandbytes 양자화로 올린다. 생각 끔 대화 틀, `--max-model-len 16384`, `--max-num-seqs 4`, `--gpu-memory-utilization 0.55`, 사진 2장까지.
- 실행: 사본을 `--dataset-type 3DOI --resume`으로 돌린다. 입력은 `grpo_pipeline/a4t_prep.py` (test, 정답 자리는 빈 PNG) · `a4r_prep.py` · `a4u_prep.py`가 만든 3DOI pkl 꼴이다 (§3).
- 뽑기 설정: `t07` (온도 0.7, 출력 8192, 원 API 길 그대로) 또는 `g8` (탐욕 8192, §6 · §18 (1)). 표 1의 A4-Agent는 `g8`이다.
- 멈춤 문턱: test는 첫 조각 150장에서 실패 > 30이면 멈춤. 개발용은 스모크 20장에서 실패 > 4이면 멈춤.
- 채점: test는 우리 방법과 같은 채점 코드(`tfz46_score.py` · `tfz58_dec.py`), 개발용은 `a4r_eval.py` · `a4u_eval.py`.
- 같은 방식의 스크립트 `a4q.sh` · `a4g8.sh` · `a4temp.sh`는 원 줄을 인용하지 않으므로 저장소에 있다.

**(2) A4-Agent Dreamer 스크립트 `a4d58.sh` (표 2 Dreamer 줄, 앞 150장) · `a4dr44a.sh` (§8 Dreamer 측정 10장)**
- 뺀 까닭: 사본을 만들 때 바꿀 자리를 찾으려고 원 `inference/agent.py`의 줄 여러 개(편집 모델 적재, Dreamer 글 생성, 편집 그림 만들기, 마스크 경로)를 문자열로 그대로 적어 두었다.
- Dreamer를 세 단계로 나눠 돌린다 (§8). 방법과 원 설정값은 같고, 한 GPU에 판단 모델과 편집 모델을 함께 올리지 않으려고 나눴다.
  1. 글 단계 사본: 편집 모델을 올리지 않는다 (적재 줄과 진행 막대 설정 줄을 뺌). Dreamer 글을 만들어 `dreamer.txt`로 저장한 뒤, 그 사진의 나머지 단계는 건너뛴다. 이어 하기 기준 파일은 `mask.png` 대신 `dreamer.txt`다 (`a4d58.sh`는 `FAILED.txt`도).
  2. 편집 단계: `grpo_pipeline/a4dr44_edit.py`가 `dreamer.txt`로 편집 그림 `edited_image.png`를 만든다 (편집 모델만 GPU에, 저장소에 있음).
  3. 판단 단계 사본: Dreamer 글 생성 대신 `dreamer.txt`를 읽고, 편집 모델 호출 대신 `edited_image.png`를 읽은 뒤, 원래대로 Thinker와 Spotter를 돌린다 (사진 두 장).
- 두 사본 모두 (1)의 그림 저장 끔과 §18 (1)의 `import a4t0_patch`를 넣는다 (탐욕 8192).
- `a4d58.sh`: 벤치마크마다 고정 목록(`dr58_prep.py`, 표 2와 같은 Random(0) 순서)을 10장씩 바퀴로 ReasonAff → UMD → 3DOI 차례로 돌리고, `dr58_collect.py --final`로 모은 뒤 `tfz58_t2.py`로 표 2를 계산한다. 결과 `results_tfz58/1204/t2_a4d_final.json`. A6000 전용 (편집 모델 41.9 GB).

**(3) `a4_ragnet_eval.py` — A4 3DOI 재현 출력(§1)을 RAGNet 평가 방식으로 다시 센 것**
- 뺀 까닭: 검증 누적 줄이 LISA `train_ds.py` (Apache-2.0) · AffordanceNet `train_aff.py` (LICENSE 파일 없음)의 `validate()`와 글자 그대로 같다.
- 다시 만드는 법: AffordanceNet @bf5a171 `utils/utils.py`의 `intersectionAndUnionGPU` · `AverageMeter`를 불러 쓰고, 사진마다 gIoU = I / (U + 1e-5) (U = 0이면 1), 전체 cIoU = ΣI / (ΣU + 1e-10)으로 센다. 정답은 PIL → 배열 → 정수 → `label > 0`, 예측은 저장된 `mask.png` > 0.
- 결과(`out/a4/ragnet_eval_full.json`)는 표에 쓰지 않았다.
