#!/bin/bash
#SBATCH --job-name=tfz3_pool
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §30.19-5 · §30.18-6: UMD · ReasonAff 설계 묶음 (경험용 100 + 확인용 200) 의 L4 후보 풀 — tfz2_pool.sh 와 같은 단계 · 코드 · 설정, TFZ_TAG 만 다름.
# TFZ_TAG=tfz3umd (umd_exp · umd_val) | tfz3ra (ra_exp · ra_val). 정답 미사용 (풀 만들기), test 미사용, 판단 모델 없음. CPU 부분 (tfz_prep · tfz3_report) 은 GPU 를 잡지 않게 1 CPU 잡으로 따로 (afterok).
# 제출: TFZ_TAG=tfz3umd sbatch <노드> --export=ALL tfz3_pool.sh
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) tag=${TFZ_TAG:-없음}"; source ${CONDA_SH:?CONDA_SH}
case "${TFZ_TAG:-}" in tfz3umd) BN=umd;; tfz3ra) BN=ra;; *) echo "TFZ_TAG 는 tfz3umd 또는 tfz3ra"; exit 1;; esac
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
