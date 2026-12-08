#!/bin/bash
#SBATCH --job-name=tfz36_j2
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §36.4: UMD · ReasonAff J2 (3DOI tfz2_j2.sh 와 같은 설정, 표 k5): 경험용 회차 0 (다수결) → 회차 1 시험 (--limit 4, _smoke) → 회차 1 · 2 · 3 → 개발용 회차 3.
# 3DOI 의 확인용 val 0–2 는 회차 3 결과와 무관해 안 돌림. 끊기면 같은 명령으로 (끝난 회차는 건너뜀, val 은 이어받음).
# 제출: TFZ_TAG=tfz3ra sbatch --export=ALL [GPU 깃발] tfz36_j2.sh
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; T=${TFZ_TAG:?TFZ_TAG}; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) tag=$T"; source ${CONDA_SH:?CONDA_SH}
mkdir -p $P/tmp/triton_cache $P/tmp/xdg_cache
export TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8
cd ${AFF_CODE:?AFF_CODE}; nvidia-smi --query-gpu=name --format=csv,noheader; [ -s $P/out/$T/groups_val_J2k5.json ] || { echo "NO_GROUPS"; exit 1; }
IMG=$(grep -o '"image": "[^"]*"' $P/out/$T/groups_val_J2k5.json | head -1 | cut -d'"' -f4); timeout -s KILL 15 stat "$IMG" >/dev/null 2>&1 || { echo "NAS2_DOWN"; exit 1; }
conda activate qwen35; G="TFZ_|Traceback|Error"; A="--cond J2 --tag $T --tbv k5"; RD=$P/out/$T/run_J2k5
step() { local T0=$(date +%s); python grpo_pipeline/tfz_gpu.py "$@" $A 2>&1 | grep --line-buffered -E "$G" | cut -c1-400; local rc=${PIPESTATUS[0]}; echo "SEC $* $(( $(date +%s) - T0 )) rc=$rc"; [ $rc -eq 0 ] || { echo "STOP $* rc=$rc"; exit 1; }; }
step val --it 0 --on exp
[ -s $RD/lessons_1.json ] || step round --it 1 --limit 4
for it in 1 2 3; do [ -s $RD/lessons_$it.json ] && { echo "회차 $it 있음 — 건너뜀"; continue; }; step round --it $it; done
step val --it 3; touch $RD/J2_DONE
echo "TFZ36_J2_END $T $(date)"
