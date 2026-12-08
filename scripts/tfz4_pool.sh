#!/bin/bash
#SBATCH --job-name=tfz4_pool
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# 사용자 2026-11-26 (0 번 후속 1): UMD 지시문을 A4 틀로 통일 — UMD 설계 묶음 (경험용 100 + 확인용 200, 같은 쌍) 의 L4 후보 풀을 A4 지시문 (umd4_*) 으로 다시. tfz3_pool.sh 와 같은 단계 · 코드 · 설정, TFZ_TAG=tfz4umd.
# 예전 풀 (tfz3umd, 종류 이름 든 지시문) 은 지우지 않음. 맨 앞에서 umd4 묶음 (trps = trps_a4) 을 만들고, 맨 뒤에서 tfz_prep · tfz3_report (CPU) 를 이 잡 안에서 돌림 (사용자: 10 분 넘는 CPU 일은 GPU 잡 안에서).
# TFZ_TAG=tfz3umd (umd_exp · umd_val) | tfz3ra (ra_exp · ra_val). 정답 미사용 (풀 만들기), test 미사용, 판단 모델 없음. CPU 부분 (tfz_prep · tfz3_report) 은 GPU 를 잡지 않게 1 CPU 잡으로 따로 (afterok).
# 제출: TFZ_TAG=tfz4umd sbatch <노드> --export=ALL tfz4_pool.sh
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) tag=${TFZ_TAG:-없음}"; source ${CONDA_SH:?CONDA_SH}
case "${TFZ_TAG:-}" in tfz4umd) BN=umd4;; *) echo "TFZ_TAG 는 tfz4umd"; exit 1;; esac
conda activate ipeval; python - <<'PY' || exit 1
import json, os
P = os.environ["AFF_ROOT"]
for sp in ("exp", "val"):
    f = f"{P}/out/tfx/bundles/umd4_{sp}.json"
    if os.path.exists(f): continue
    S = json.load(open(f"{P}/out/tfx/bundles/umd_{sp}.json"))
    for s in S: s["trps_old"] = s["trps"]; s["trps"] = s["trps_a4"]
    assert all(s["trps"] == f"Find the part of the object in the center of the image that can {s['action']}" for s in S)
    json.dump(S, open(f, "w"), indent=0, ensure_ascii=False); print("UMD4_BUNDLE", sp, len(S), flush=True)
PY
IMG=$(grep -o '"image": "[^"]*"' $P/out/tfx/bundles/${BN}_exp.json | head -1 | cut -d'"' -f4)
timeout -s KILL 15 stat "$IMG" >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함 ($IMG)"; exit 1; }  # 사진이 $DATA_ROOT 에 있음
mkdir -p $P/tmp/triton_cache $P/tmp/xdg_cache  # 2026-11-26: <노드> 의 /home (노드 자체 디스크) 이 100 % 라 502979 가 triton 캐시 쓰기에서 실패 → 캐시를 $P 아래로. 다시 내면 있는 출력은 건너뜀
export TFZ_TAG TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8 VIZ_FONT=$P/fonts/NotoSansCJK-Regular.ttc
F="Traceback|Error|error|DONE|TFZ_|BENCH_"; S=$P/out/$TFZ_TAG/${TFZ_TAG}ragnet_samples.json; cd ${AFF_CODE:?AFF_CODE}; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
conda activate ipeval; python grpo_pipeline/tfz_pool.py samples 2>&1 | grep -E "$F"
conda activate qwen35; python grpo_pipeline/bench_gpu.py --stage gen --samples $S 2>&1 | grep -E "$F|gen 1/" | tail -4; python grpo_pipeline/tfz_parts.py list 2>&1 | grep -E "$F" | tail -4; echo "P1A_END $(date)"
bash $AFF_CODE/scripts/tfz_p1.sh 2>&1 | grep -vE "^#|Warn|warn"; echo "P1B_END $(date)"
conda activate rexsam; python grpo_pipeline/tfz_pool.py rex 2>&1 | grep -E "$F" | tail -4; echo "P2_END $(date)"
echo "TFZ3_POOL_END $(date)"
conda activate ipeval; python grpo_pipeline/tfz_prep.py > $P/logs/tfz4_prep_$SLURM_JOB_ID.log 2>&1; grep -E "$F|TFZ_LAYERS|TFZ_CHOSEN" $P/logs/tfz4_prep_$SLURM_JOB_ID.log | tail -6 | cut -c1-300; echo "PREP_END $(date)"
python grpo_pipeline/tfz3_report.py 2>&1 | grep -E "$F|TFZ3_REPORT" | cut -c1-400; echo "TFZ4_POOL_END $(date)"
