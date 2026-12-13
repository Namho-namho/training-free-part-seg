# 학습 없는 어포던스 부위 분할 — 후보 생성 + 두 단계 판단 + 경험 축적

사진 한 장과 지시문(예: "Can you grab a plate for me?")을 받아, 지시문이 가리키는 **물체의 부위 마스크**를 냅니다.
모델은 새로 학습하지 않습니다. 이미 공개된 모델(Qwen3.5-27B, SAM 3, SAM, Semantic-SAM, Rex-Omni, SAM 2.1)을 그대로 쓰고,
경험용 사진 100장에서 쌓은 **글로 된 경험**(Training-Free GRPO 방식)을 판단 프롬프트에 넣습니다.

> **이 저장소에 없는 것**: 데이터셋 사진, 정답 마스크, 모델 가중치, 큰 예측 마스크.
> 다른 저장소의 파일 사본은 없습니다. sam3 공식 예제의 설정 줄 5개는 그대로 씁니다([참고한 코드와 라이선스](#참고한-코드와-라이선스)).
> 경험 파일과 결과 JSON에는 사진 ID, 지시문 문장, 후보 이름, 정답과의 IoU 같은 **숫자와 글만** 들어 있습니다.
> 사진과 정답 마스크는 각 데이터셋에서 직접 받아야 합니다([데이터 준비](#데이터-준비)).

---

## 결과 요약 (같은 300장, gIoU / cIoU)

벤치마크마다 id 정렬 → Random(0) 섞기 → 앞 300장입니다(UMD는 300쌍). 비교군 MLLM은 모두 Qwen3.5-27B NF4입니다.

| 방법 | ReasonAff 300 | UMD 300쌍 | 3DOI 300 |
|---|---|---|---|
| A4-Agent (Dreamer) | 0.489 / 0.369 | 0.576 / 0.275 | **0.635 / 0.517** |
| A-Harness | 0.476 / 0.364 | 0.488 / 0.318 | 0.531 / 0.341 |
| **Ours** | **0.555 / 0.424** | **0.647 / 0.496** | 0.605 / 0.420 |
| Ours − A4-Agent, gIoU [95% 구간] | +0.066 [+0.027, +0.104] | +0.071 [+0.046, +0.098] | −0.029 [−0.071, +0.015] |
| Ours − A-Harness, gIoU [95% 구간] | +0.080 [+0.040, +0.121] | +0.159 [+0.122, +0.195] | +0.074 [+0.033, +0.119] |

전체 표는 아래 [표 1](#표-1--test-전체)과 [표 2](#표-2--같은-300장)에 있습니다. 숫자의 기준 문서는 `results/final_results.md`입니다.

---

## 방법 개요

1. **후보 생성** — 한 사진에서 여러 경로로 후보 마스크를 많이 만듭니다.
   - 이름 → SAM 3: Qwen3.5-27B가 "물체의 부위" 이름을 말하면 SAM 3로 분할합니다. 기본 후보도 이 경로에서 나옵니다. 낮은 문턱값, 이름 5개 뽑기, 부위 나열, 확대 창, SAM 3 예시 상자도 이 경로에 속합니다.
   - 점 → SAM / Semantic-SAM: Qwen이 찍은 점으로 SAM ViT-H(마스크 3개)와 Semantic-SAM을 돌립니다.
   - 상자 → Rex-Omni + SAM 2.1: Rex-Omni가 찾은 상자를 SAM 2.1-L로 분할합니다.
   - 조각: 기본 후보 안을 자동 분할하거나 물체를 작은 조각으로 나눕니다.
2. **후보 정리** — 겹치는 후보를 합치고, 출처 수 순서로 **보기 5개**를 남깁니다. 후보마다 이름, 부위인지 물체 전체인지, 물체에서 차지하는 비율, 찾은 경로 수를 글로 적습니다.
3. **1단계 (후보 이름으로 선택)** — Qwen3.5-27B가 원본 사진과 후보 표를 보고 지시문에 맞는 후보를 고릅니다.
   - 프롬프트에는 그 벤치마크의 **1단계 경험 문장**과, 지시문이 비슷한 **유사 사례 3개**가 들어갑니다.
   - 순서를 섞어 5번 묻고 다수결로 1위를 정합니다. 이 1위가 **비교 후보**입니다.
4. **2단계 (그림 비교)** — 기본 후보 그림과 비교 후보 그림을 나란히 보여 주고 어느 쪽이 맞는지 묻습니다.
   - 두 그림의 순서를 바꿔 **두 번** 묻습니다. 두 번 모두 비교 후보를 고를 때만 바꾸고, 아니면 기본 후보를 유지합니다.
   - 기본 후보가 없는 사진은 앞 후보 4개를 같은 방식으로 서로 비교해 고릅니다.
   - 프롬프트에는 **2단계 경험 문장**이 들어갑니다.
5. **경험 축적 (test 전에 한 번)** — 벤치마크마다 경험용 사진 100장에서 Training-Free GRPO 방식으로 경험 문장을 쌓습니다.
   - 1단계: 온도 0.7로 여러 번 고르게 하고, 정답과의 IoU를 비교해 경험 문장을 더하고·고치고·지웁니다(3회).
   - 2단계: 쌍 비교 결과로 경험 문장을 만들고, 경험용 사진을 두 반쪽으로 나눠 걸러 남깁니다.
   - test 사진의 정답은 경험 축적과 설정 선택에 쓰지 않았습니다.

---

## 폴더 구조

```
README.md
configs/paths.env.example   경로 · 토큰 환경 변수 예시 (복사해서 .env로)
configs/paco_parts.json     PACO 물체별 부위 이름 목록 (후보 생성의 부위 나열에 씀)
grpo_pipeline/              파이썬 코드 전부: Ours (후보 생성 · 후보 정리 · 1단계 · 2단계 · 경험 축적 · 채점 · 데이터 준비) + 비교군 실행기
scripts/                    셸 스크립트 전부 (SLURM 잡 스크립트, sw_run.sh = 멈춤 감시)
demo/demo.py                사진 한 장 데모
experience/{3doi,umd,reasonaff}/   최종 실행에 쓴 경험 파일 (아래 표)
baselines/baseline_changes.md   비교군을 원 구현과 다르게 돌린 점, 저장소에 넣지 않은 실행기를 다시 만드는 법
results/                    final_results.md, 표에 쓴 결과 JSON, 해시 목록, 영상 묶음 (groups42.json)
```

### 경험 파일 (`experience/<벤치마크>/`)

| 파일 | 내용 | 3DOI · UMD · ReasonAff |
|---|---|---|
| `lessons_3.json` | 1단계 경험 문장(영어). 문장마다 행동 범주, 점수, 적용 범위, 쌓인 기록(회차 · 경험용 사진 ID · 동작) | 72 · 23 · 40문장 |
| `cases_3.json` | 유사 사례. 경험용 사진 ID, 지시문, 후보 목록 글, 맞는 선택, 이유 문장 | 72 · 83 · 65개 |
| `groups_exp_J2k5.json` | 경험용 사진 100장의 사진 ID, 사진 파일 경로(`$DATA_ROOT` 기준), 지시문, 행동 범주, 후보 목록(이름, 출처 경로, 비율, 정답과의 IoU) | 100장씩 |
| `diag_J2k5.json` | 후보마다 정답과 겹치는 정도(덮음 비율, 안쪽 비율, 종류)와 문턱값. 경험용 100장 + 개발용 200장 | 300장씩 |
| `L.json` | 2단계 경험 문장(영어)과 출처 반쪽 | 5 · 4 · 2문장 |

- **경험 파일에는 데이터셋의 지시문 원문과 사진 ID가 들어 있습니다** (ReasonAff · UMD · RAGNet). 사진과 정답 마스크는 들어 있지 않습니다.
- `groups_exp_J2k5.json` · `diag_J2k5.json`에는 정답 마스크에서 계산한 숫자(정답과의 IoU, 겹침 비율)가 들어 있습니다.
- test 사진은 들어 있지 않습니다 (경험용 100장과 개발용 200장뿐).

---

## 설치

**확인한 환경**: Linux, CUDA 12.x, NVIDIA RTX A5000 24 GB 한 장 (Qwen3.5-27B는 bitsandbytes NF4로 올립니다).

**conda 환경 5개** — 단계마다 다른 환경을 씁니다.

| 환경 | 쓰는 곳 |
|---|---|
| `ipeval` | CPU 단계 (묶음 · 후보 정리 · 채점) |
| `qwen35` | Qwen3.5-27B (이름 · 점 · 1단계 · 2단계 · 경험 축적) |
| `sam3` | SAM 3 |
| `semsam` | SAM ViT-H, Semantic-SAM |
| `rexsam` | Rex-Omni + SAM 2.1 (`scripts/rexsam_install.sh`) |

**모델 가중치**

| 모델 | 받는 곳 | 라이선스 |
|---|---|---|
| Qwen3.5-27B | HF `Qwen/Qwen3.5-27B` | Apache-2.0 (모델 카드) |
| SAM 3 | HF `facebook/sam3` (승인 필요), 코드 github.com/facebookresearch/sam3 | SAM License |
| SAM ViT-H | `sam_vit_h_4b8939.pth` (github.com/facebookresearch/segment-anything) | 확인 못 함. 원 저장소 참조 |
| Semantic-SAM | `swinl_only_sam_many2many.pth`, 코드 github.com/UX-Decoder/Semantic-SAM | 확인 못 함. 원 저장소 참조 |
| Rex-Omni | HF `IDEA-Research/Rex-Omni` @0e5693d, 코드 github.com/IDEA-Research/Rex-Omni @6508981 | IDEA License 1.0 (**비상업 연구용만**) |
| SAM 2.1-L | HF `facebook/sam2.1-hiera-large` @665f8e2, 코드 github.com/facebookresearch/sam2 @2b90b9f | Apache-2.0 |
| 문장 임베딩 | HF `sentence-transformers/all-mpnet-base-v2` | Apache-2.0 |
| 글꼴 (그림용) | Noto Sans CJK (`NotoSansCJK-Regular.ttc`) | SIL OFL |

가중치는 `$AFF_ROOT/models/` 아래에 둡니다: `Qwen3.5-27B/`, `sam3/`, `sam/sam_vit_h_4b8939.pth`. 코드 일부가 작업 디렉터리 기준 `models/sam3`을 읽으므로 `ln -s $AFF_ROOT/models $AFF_CODE/models`로 링크를 둡니다. Rex-Omni · SAM 2.1 · 문장 임베딩은 처음 실행 때 HF에서 받습니다.

**경로 설정** — 코드는 경로를 환경 변수로 읽습니다.

```bash
cp configs/paths.env.example .env    # 값을 채운 뒤
set -a; source .env; set +a
```

| 변수 | 뜻 |
|---|---|
| `AFF_ROOT` | 작업 폴더 (모델 · 출력 · 묶음이 이 아래에 생김) |
| `AFF_CODE` | 이 저장소의 자리 (모든 단계가 여기서 돎) |
| `DATA_ROOT` | 데이터셋 폴더 (아래 구조) |
| `CONDA_SH` | conda 초기화 스크립트 (`.../etc/profile.d/conda.sh`) |
| `NAS_ROOT` | 비교군의 큰 파일 자리 (우리 방법만 돌릴 때는 필요 없음) |
| `SAM_CKPT`, `SEMSAM_REPO`, `SEMSAM_CKPT` | SAM ViT-H 가중치, Semantic-SAM 코드와 가중치 |
| `VIZ_FONT` | 그림 글꼴 파일 |
| `HF_TOKEN` | 승인이 필요한 HF 모델용 (`.env`에만 적고 커밋하지 않음) |

---

## 데이터 준비

| 벤치마크 | 받는 곳 | 쓰는 부분 |
|---|---|---|
| ReasonAff | HF `hqking/affordance-R1` (승인 필요) | `test_new` 600장 (경험용: `train_new`에서 test와 같은 사진을 뺀 것) |
| 3DOI | RAGNet 데이터 HF `wudongming/RAGNet` (`data.zip`) | `3doi_easy_reasoning_val.pkl` 1,012장 (경험용: RAGNet egoobjects train) |
| UMD | UMD Part Affordance Dataset, users.umiacs.umd.edu/~fer/affordance/part-affordance-dataset/ | `part-affordance-dataset-tools.tar.gz`, test 2,004쌍 (A4-Agent 규칙: 도구 폴더마다 이름순 목록에서 위치 % 30 == 2) |

```
$DATA_ROOT/
  reasonaff/test_new/                 (HF load_from_disk 형식)
  reasonaff/eval/{images,masks}/      ← bench_prep.py가 풀어 만듦
  ragnet/3doi_val/data/3doi_easy_reasoning_val.pkl  (+ pkl 안 상대 경로대로 사진)
  umd/part-affordance-dataset/tools/<도구>/*_rgb.jpg, *_label_rank.mat
```

```bash
python grpo_pipeline/bench_prep.py reasonaff   # → $DATA_ROOT/reasonaff/reasonaff_samples.json
python grpo_pipeline/bench_prep.py 3doi        # → $DATA_ROOT/3doi/3doi_samples.json
python grpo_pipeline/tp_bundle.py              # → $AFF_ROOT/test_pools/bundles/{test3doi,testumd,testra}*.json (정답 없이 id · 사진 · 지시문만)
```

경험을 처음부터 다시 쌓을 때만 경험용 · 개발용 묶음(`tfx_bundle.py`)이 필요합니다. 최종 경험 파일로 test만 돌릴 때는 필요 없습니다.

---

## 실행

### 사진 한 장 데모

경험 파일을 아래 "경험 파일 놓기"대로 놓은 뒤:

```bash
conda activate ipeval
python demo/demo.py --image my_photo.jpg --instruction "Turn on the tap to fill the glass with water." \
    --exp 3doi --out demo_out [--gt my_mask.png] [--seed-index N]
```

- 19단계를 차례로 돌립니다(후보 생성 13 · 후보 정리 1 · 1단계 2 · 2단계 2 · 최종 고름 1). 단계마다 conda 환경을 바꿉니다.
- `--exp`: 어느 벤치마크의 경험을 쓸지 고릅니다(`reasonaff` · `umd` · `3doi`).
- 출력: `01_input.jpg` · `02_pool.jpg`(후보 전체) · `03_options.jpg`(보기 5개) · `04_stage1.jpg` · `05_stage2.jpg` · `06_final.jpg` · `final_mask.png` · `summary.json` · `logs/`.
- `--gt`를 주면 IoU를 적습니다.
- `--seed-index N`: 이름 5개 뽑기의 시드를 20000 + N으로 정합니다(기본 0). 데모는 사진 한 장 묶음이라 순번이 0이므로, 벤치마크 평가 때와 같은 후보 이름을 얻으려면 그 사진의 원래 순번(평가 묶음 파일 안에서 0부터 센 위치)을 줍니다. GPU 종류나 라이브러리 판이 다르면 그래도 다를 수 있습니다.
- 확인 (2026-12-07, A5000 한 장): 이 저장소 판으로 아래 3DOI test 사진을 `--seed-index 13`으로 돌렸습니다. 19단계 모두 정상 종료, 388초(모델 적재 포함). 보기 5개 이름, 1단계 5번, 2단계 두 답, 최종 고름, IoU가 벤치마크 평가 기록과 모두 같았습니다.
- 경험 파일 중 `groups_exp_J2k5.json` 또는 `diag_J2k5.json`이 없으면 1단계에서 멈춥니다(파일 없음 오류). 다섯 파일을 모두 놓아야 합니다.

**예상 출력 (위 확인에 쓴 싱크대 사진)** — 3DOI test 사진 `EK_0108_P22_07_frame_0000091642`, 지시문 "Turn on the tap to fill the glass with water.", `--exp 3doi --seed-index 13`

| 단계 | 출력 |
|---|---|
| 후보 생성 · 정리 | 후보 29개 → 보기 5개: C0 the faucet of the sink (기본 후보) · C1 the handle of the tap · C2 the button of the sink · C3 the body of the sink · C4 the mouth of the sink |
| 1단계 | 5번 모두 C1 → 비교 후보 = C1 |
| 2단계 | (C0, C1) 순서 → C1, (C1, C0) 순서 → C1 → 두 번 모두 비교 후보가 이겨 **C1로 교체** |
| 최종 | C1(수도꼭지 레버), **IoU 0.88**. 기본 후보 C0(수도꼭지 전체)의 IoU는 **0.24**였습니다. |

### 벤치마크 평가

1. **경험 파일 놓기** — 코드가 읽는 자리로 복사합니다(벤치마크 태그: 3DOI `tfz2`, UMD `tfz4umd`, ReasonAff `tfz3ra`).

   | 저장소 파일 | 놓을 자리 |
   |---|---|
   | `experience/<b>/lessons_3.json`, `cases_3.json` | `$AFF_ROOT/out/<태그>/run_J2k5/` |
   | `experience/<b>/groups_exp_J2k5.json`, `diag_J2k5.json` | `$AFF_ROOT/out/<태그>/` |
   | `experience/3doi/L.json` | `$AFF_ROOT/out/tfz2/vcheck31/L.json` |
   | `experience/{umd,reasonaff}/L.json` | `$AFF_ROOT/out/<태그>/vcheck36/aprime/L.json` |

2. **후보 생성 · 정리** — 묶음 조각마다 `scripts/tp_pool.sh`를 돌립니다(3DOI 4조각 · UMD 8조각 · ReasonAff 3조각).
3. **1단계 · 2단계** — `scripts/tfz41_test.sh` → 조각마다 `final41.json`(고른 후보).
   - 인자는 받지 않습니다. 벤치마크는 환경 변수 `T41_BENCH`(`tfz2` · `tfz4umd` · `tfz3ra`)로 고릅니다. 한 조각만 돌릴 때는 `T41_ONLY=<조각 번호>`를 더합니다.
   - 시작할 때 `$AFF_ROOT/tmp/h40_go` 파일이 비어 있지 않아야 합니다. 없으면 `NO_GO`를 찍고 끝납니다. 위 2번(후보 생성 · 정리)이 끝나지 않은 조각이 있어도(`$AFF_ROOT/out/<조각>/groups_test_J2k5.json` 없음) `NO_POOL`로 끝납니다.
   - 예: `echo go > $AFF_ROOT/tmp/h40_go; T41_BENCH=tfz2 sbatch --export=ALL scripts/tfz41_test.sh`
4. **채점** — `grpo_pipeline/tfz46_score.py --stage 1|2`(표 1 줄), `tfz58_dec.py`(Ours · 경험 없음 · A4, 단계별 몫), `tfz58_t2.py`(표 2).
   - 준비: `cp results/groups42.json $AFF_ROOT/test_pools/bundles/`, 채점 문 열기 `touch $AFF_ROOT/tmp/t46_score_ok` + `T46_SCORE_OK=1`.
   - 채점 코드는 정답을 열기 전에 코드 · 경험 파일 해시(`results/hash_release.txt`)와 영상 묶음 파일의 해시를 대조하고, 하나라도 다르면 멈춥니다.
   - 구간은 영상(묶음) 단위 부트스트랩 2,000번(seed 0)입니다.
   - 확인 (2026-12-07): 이 저장소 판의 `tfz46_score.py --stage 1`, `--stage 2`가 해시 대조를 통과했고, 저장된 결과(`results/results_tfz46/score46_*.json`)와 값이 모두 같았습니다.

모든 GPU 단계는 `scripts/sw_run.sh`(출력이 20분 멈추면 잡을 끝내는 감시)를 거쳐 SLURM 잡으로 돌렸습니다. 잡 스크립트의 `#SBATCH` 계정 · QOS 줄은 각자 환경에 맞게 바꿔야 합니다.

---

## 표 1 — test 전체

gIoU / cIoU. 실패(오류 · 마스크 없음 · 답 못 읽음)는 빈 마스크로 셉니다. Ours는 Qwen3.5-27B NF4를 씁니다. A4-Agent · A-Harness 같은 학습 없는 비교군은 [표 2](#표-2--같은-300장)(같은 300장)에서 비교합니다.

| 방법 | 학습 | ReasonAff 600 | UMD 2,004 | 3DOI 1,012 |
|---|---|---|---|---|
| AffordanceVLM-7B | RAGNet (세 벤치마크 아님) | 0.332 / 0.313 † | 0.285 / 0.137 † | 0.373 / 0.362 † |
| LISA-7B-v1 | 세 벤치마크 아님 | 0.224 / 0.200 † | 0.242 / 0.080 † | 0.223 / 0.149 † |
| Affordance-R1 | **ReasonAff로 학습** | 0.671 / 0.613 | 0.426 / 0.369 | 0.513 / 0.422 (답 못 읽음 11) |
| Vision Reasoner-7B | 세 벤치마크 아님 | 0.415 / 0.319 | 0.346 / 0.189 | 0.499 / 0.303 |
| **Ours** | 없음 | **0.556 / 0.444** | **0.629 / 0.466** | 0.607 / 0.463 |
| Ours (경험 없음) | 없음 | 0.541 / 0.446 | 0.598 / 0.447 | 0.558 / 0.415 |

† 대화 형식과 일반 분할 형식 중 gIoU가 높은 쪽. 두 형식 값과 논문 보고 값은 `results/final_results.md` §1에 있습니다.

## 표 2 — 같은 300장

벤치마크마다 id 정렬 → Random(0) 섞기 → 앞 300장. 비교군 MLLM은 모두 Qwen3.5-27B NF4입니다.

| 방법 | ReasonAff | UMD | 3DOI |
|---|---|---|---|
| SAM3 Agent | 0.515 / 0.348 | 0.524 / 0.214 | 0.524 / 0.321 |
| VASA | 0.522 / 0.448 | 0.514 / 0.166 | 0.530 / 0.297 |
| Evol-SAM3 | 0.513 / 0.356 | 0.469 / 0.249 | 0.510 / 0.295 |
| A4-Agent (Dreamer) | 0.489 / 0.369 | 0.576 / 0.275 | **0.635 / 0.517** |
| A-Harness | 0.476 / 0.364 | 0.488 / 0.318 | 0.531 / 0.341 |
| **Ours** | **0.555 / 0.424** | **0.647 / 0.496** | 0.605 / 0.420 |
| Ours (경험 없음) | 0.544 / 0.413 | 0.622 / 0.460 | 0.540 / 0.371 |

Ours − 비교군 15칸 중 13칸은 gIoU 구간이 0보다 큽니다. ReasonAff VASA(+0.033 [−0.004, +0.070])와 3DOI A4-Agent(−0.029 [−0.071, +0.015])는 0을 걸칩니다. ReasonAff VASA는 cIoU에서는 방향이 반대입니다(−0.024).

Dreamer를 끈 A4-Agent의 참고 값(test 전체, 같은 300장)은 `results/final_results.md` §1 · §2에 있습니다.

---

## final_results.md 표 → 결과 파일

경로는 `results/` 기준입니다. design_tfgrpo.md 같은 작업 기록과 그림 파일은 이 저장소에 넣지 않았습니다.

| final_results.md | 내용 | 결과 파일 |
|---|---|---|
| §1 표 1 (Ours · 경험 없음) | test 전체 점수, 짝 차이 | `results_tfz58/1204/c_stage_1206b.json` |
| §1 표 1 (실패 수) | 항목별 실패 · 빠짐 | `results_tfz46/score46_tfz3ra_s1.json`, `score46_tfz4umd_s1.json`, `score46_tfz2_s2.json` |
| §1 표 1 (학습 기반 모델) | AffordanceVLM · LISA · Affordance-R1 · Vision Reasoner | `results_tfz58/1204/lm_score_{ra,umd,3doi}_{val,affr1,vr}.json`, `results_tfz58/1203/lm_score_3doi.json`, `results_tfz55/lm_score_umd_s1.json` |
| §1 표 1 (논문 값) | 논문에 보고된 숫자 | `results_tfz37/numbers_1d.md` |
| §1-D 부록 | 두 형식 값, RAGNet 공식 경로 | `results_tfz58/1203/lm_score_chat_ra.json`, `results_tfz58/1204/lm_score_3doi_ragval.json` |
| §2 표 2 | 같은 300장 점수와 짝 차이 | `results_tfz58/1204/t2_1206b_final300.json` |
| §2-E | A4-Agent(Dreamer) 같은 300장 점수, 짝 차이, 부위 · 물체 전체 층 | `results_tfz58/1211/t2x_a4d300.json`, 층: `t2x_s51_a4d300.json`, 2단계 재축적 비교: `rs_a4d300.json` |
| §3 부위 사진 | 층 정의, 부위 · 물체 전체 | `results_tfz51/strata_s2.json`, `c_stage_1206b.json`, `results_tfz58/1204/t2_s51.json` |
| §4 단계별 경험 몫 | 경험 빼기 조건별 차이 | `c_stage_1206b.json`, `results_tfz58/1204/c_stage_a5_tfz2_tfz3ra.json`, `rs_test_tfz4umd.json` |
| §5 2단계 경험 재현 | 다시 쌓은 경험 문장, 몫 | `results_tfz58/1204/rs_<태그>_s{1,2}/`, `rs_dev_<태그>.json`, `rs_test*.json`, `rs_a4.json` |
| §6 편향 확인 | 후보 · 1단계 · 2단계 편향 | `results_tfz58/bias_{test,dev,exp}.json`, `results_tfz58/1204/a2_<태그>.json` |
| §7 그 밖의 진단 | 경험 합치기, 가짜 경험, UMD 겹침, 3DOI 물체 전체 | `results_tfz58/1204/a2m_<태그>.json`, `results_tfz37/ctrl39/ctrl39.json`, `results_tfz44/j2c_<태그>.json`, `results_tfz58/d2.json`, `d3.json` |
| §9 후보 재현율 | 층별 누적 재현율 | `results_tfz47/pool_stats_<태그>.json`, `results_tfz47/candfig.json` |
| §12 1단계 경험 재현 | 다시 쌓은 1단계 경험의 몫, 같은 300장 A4-Agent(Dreamer) 비교 | `results_tfz58/1213/q_test.json`, `q_a4d300.json` |
| §13 A-Harness | 같은 300장 점수, 짝 차이, UMD 나누기, 은행 검색, 실패 | `results_tfz58/1213/ah58_s51_300.json` |
| (채점 대조) | 코드 · 경험 해시, 영상 묶음 | `results_tfz37/hash41.txt`, `groups42.json` |

---

## 한계

- **3DOI에서는 A4-Agent보다 낫다고 말할 수 없습니다.** 같은 300장에서 Ours − A4-Agent(Dreamer)는 gIoU −0.029 [−0.071, +0.015]이고, cIoU는 −0.096 [−0.178, −0.002]로 A4-Agent가 높습니다. 부위가 정답인 사진(117장) −0.044 [−0.104, +0.020], 물체 전체가 정답인 사진(183장) −0.020 [−0.070, +0.036]도 모두 0을 걸칩니다.
- **ReasonAff의 경험 몫은 작습니다.** gIoU에서만 보이는 작은 값이고 cIoU에서는 확인되지 않습니다.
- **경험의 재현성**
  - 2단계: 같은 코드로 경험을 다시 쌓으면(반쪽 나누기 seed만 바꿈) test에서는 6번 모두 몫이 0보다 컸지만, 개발용 200장에서는 6번 중 1번만 구간이 0보다 컸습니다. 몫의 크기도 seed마다 다릅니다.
  - 1단계: 같은 쌓기를 seed만 바꿔 두 번 다시 하면, test에서 몫의 구간이 0보다 큰 경우는 6번 중 3번입니다(3DOI 2/2, ReasonAff 1/2, UMD 0/2). UMD는 본 실험의 1단계 몫도 0을 걸칩니다. 같은 300장에서 A4-Agent(Dreamer) 대비 판정은 두 seed 모두 본 실험과 같습니다(`final_results.md` §12).
- **UMD 경험용 도구 37개가 모두 test에도 있습니다.** 이 도구들의 쌍을 뺀 test 1,306쌍(68개 도구)에서 Ours는 0.623 / 0.433입니다(test 전체 2,004쌍: 0.629 / 0.466).
- **비교군은 원 논문 설정이 아닙니다.** MLLM을 모두 Qwen3.5-27B NF4로 바꿨습니다. A4-Agent는 장면 생성(Dreamer)을 켜고 같은 300장 전부에서 돌렸습니다. 바꾼 점은 `baselines/baseline_changes.md`에, A-Harness의 바꾼 점은 `results/final_results.md` §13-G에 있습니다.
- **GPU에 따라 고름이 조금 달라질 수 있습니다.** 최종 실행의 일부는 A6000, 일부는 A5000에서 돌렸습니다(`final_results.md` §4).
- **Rex-Omni 가중치는 비상업 연구용 라이선스**입니다. 후보 생성에 이 경로가 들어 있으므로 상업적으로 쓰려면 따로 확인해야 합니다.

---

## 참고한 코드와 라이선스

다른 저장소의 파일 사본은 없습니다. 실행할 때 각 저장소를 받아 씁니다. 우리가 바꾼 점은 `baselines/baseline_changes.md`에 있습니다.

- **그대로 쓴 줄**: sam3 공식 예제의 설정 줄 5개 — TF32 두 줄, 전역 bfloat16 autocast, 전역 inference_mode, `Sam3Processor(model, confidence_threshold=0.5)`. 출처는 facebookresearch/sam3 @2345a4a `examples/sam3_agent.ipynb`, SAM License입니다. 쓰는 곳: `grpo_pipeline/s3a_run.py` 31·32·35줄, `grpo_pipeline/s3q_run.py` 12–15·18줄 (SAM3 Agent 비교군).
- **원 함수를 부르는 줄**: `grpo_pipeline/vas58_run.py`의 `agent_inference(...)` 호출 한 줄은 반환값을 받는 꼴이 Wayne2Wang/VASA @7310a0b `src/inference.py`와 같습니다(MIT). 그 밖에 import 줄, `BitsAndBytesConfig(`·`torch.no_grad()` 같은 흔한 API 줄이 원 저장소와 같은 것은 따로 적지 않았습니다.
- **뺀 파일**: 원 코드 줄을 글자 그대로 옮긴 비교군 실행기와 스크립트(A4-Agent 실행 · Dreamer 스크립트, Affordance-R1 · Vision Reasoner · Evol-SAM3 실행기, RAGNet 방식 재채점)는 넣지 않았습니다. 다시 만드는 법은 `baselines/baseline_changes.md` §18–§21에 있습니다. 우리 방법의 실행 · 채점 · 데모는 이 파일들을 쓰지 않습니다.

| 저장소 | 커밋 | 쓰는 곳 | 라이선스 |
|---|---|---|---|
| facebookresearch/sam3 | 2345a4a | 후보 생성, SAM3 Agent | SAM License |
| IDEA-Research/Rex-Omni | 6508981 | 후보 생성 (상자) | IDEA License 1.0 |
| facebookresearch/sam2 | 2b90b9f | 후보 생성 (상자 → 마스크) | Apache-2.0 |
| UX-Decoder/Semantic-SAM | e11f8b5 | 후보 생성 (점) | 확인 못 함. 원 저장소 참조 |
| facebookresearch/segment-anything | 확인 못 함 (pip 설치, 커밋 기록 없음) | 후보 생성 (점) | Apache-2.0 (근거: 서버에 설치된 `segment_anything-1.0` 패키지의 LICENSE 파일. 클론이 아님) |
| TencentCloudADP/youtu-agent (Training-Free GRPO) | — | 경험 축적 방식 참고 (코드 사용 없음) | — |
| EnVision-Research/A4-Agent | cb83d39 | 비교군 (뽑기 설정 패치와 실행 스크립트 일부는 저장소에 없음, baseline_changes.md §18 · §21) | LICENSE 파일 없음 |
| tenplusgood/A-Harness | 37d2be1 | 비교군 (실행기 · 상식 은행 만들기 · 바꾼 원 코드는 저장소에 없음, 바꾼 점은 final_results.md §13-G) | LICENSE 파일 없음 |
| Wayne2Wang/VASA | 7310a0b | 비교군 | MIT |
| AHideoKuzeA/Evol-SAM3 | 29b46c2 | 비교군 (실행기와 고친 원 코드는 저장소에 없음, §18 · §20) | MIT |
| wudongming97/AffordanceNet (AffordanceVLM) | bf5a171 | 비교군 (실행기는 저장소에 없음, 다시 만드는 법 §19) | LICENSE 파일 없음 |
| dvlab-research/LISA | 3cb2d43 | 비교군 (실행기는 저장소에 없음, §19) | Apache-2.0 |
| PACO (부위 이름 목록 `configs/paco_parts.json`) | — | 후보 생성 (부위 나열) | 확인 못 함. 원 저장소 참조 |
| hq-King/Affordance-R1 | 9471404 | 비교군 (실행기는 저장소에 없음, §20) | Apache-2.0 |
| JIA-Lab-research/VisionReasoner | c013132 (근거: 설치 스크립트가 이 커밋의 압축 파일을 받아 풂. 클론이 아님) | 비교군 (실행기는 저장소에 없음, §20) | Apache-2.0 |

## 저장소 판에서 바꾼 줄

최종 실행(2026-11-28)의 코드에서 아래만 바꿨습니다. 방법 단계와 설정은 같습니다.

- **경로 줄**: 서버 경로 · 계정 · 노드 이름을 환경 변수(`AFF_ROOT` · `AFF_CODE` · `DATA_ROOT` · `CONDA_SH` · `NAS_ROOT`)와 자리값(`YOUR_QOS` · `YOUR_PARTITION` · `<노드>`)으로 바꿨습니다.
- **실행 수정 (경로 외)**:
  - `axes_ex.py` · `axes_zoom.py` · `axes_ss.py` · `axes_gran.py`: 벤치마크 실행(`AXES_XE=1`) 때는 옛 InstructPart 목록 파일을 읽지 않습니다. 원래 코드도 읽은 바로 다음 줄에서 이 목록을 실행 목록으로 바꿔 썼으므로 결과는 같습니다.
  - `tfz_parts.py`: PACO 부위 이름 목록을 `configs/paco_parts.json`에서 읽습니다(내용은 같음). 이름 5개 뽑기 시드에 환경 변수 `TFZ_SEED_INDEX`(데모 `--seed-index`, 기본 0)를 더합니다. 기본값이면 원래와 같습니다.
  - `tfz46_score.py`: 해시 대조에 `results/hash_release.txt`(바꾼 뒤 해시)를 씁니다.
  - `a4q_vs_keep.py`: 빠진 `import os` 한 줄.
- **해시 목록**: 원래 목록은 `results/results_tfz37/hash41.txt`, 바꾼 뒤 목록은 `results/hash_release.txt`입니다. `tfz41_test.sh`는 최종 실행 뒤 실행 틀만 바꾼 판(2026-11-30 허락)입니다.

## 이 저장소의 라이선스

라이선스 미정. 모델·데이터셋·비교군 원 코드는 각자의 라이선스를 따름.
