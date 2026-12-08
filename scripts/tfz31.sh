#!/bin/bash
#SBATCH --job-name=tfz31
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §31.8 A′ (사용자 2026-11-26): R1 + 경험. 먼저 6 쌍 시험 (모든 단계) → 본 실행 (기준 · 반쪽 · 경험 쓰기 · 거르기 · 묶음 · 확인용 R1 · R1L) → 셈.
# 그림은 CPU 잡 (tfz31_prep.py ax) 이 먼저 만듦. 끊기면 같은 명령으로 다시 내면 이어서. 미사용 검증 묶음 안 엶.
# 제출: sbatch <노드> tfz31.sh
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"; source ${CONDA_SH:?CONDA_SH}
mkdir -p $P/tmp/triton_cache $P/tmp/xdg_cache
export TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8 VIZ_FONT=$P/fonts/NotoSansCJK-Regular.ttc
cd ${AFF_CODE:?AFF_CODE}; nvidia-smi --query-gpu=name --format=csv,noheader; [ -s $P/out/tfz2/vcheck31/manifest_ax.json ] || { echo "NO_MANIFEST"; exit 1; }
F="TFZ31|Traceback|Error|line [0-9]"
conda activate qwen35; T0=$(date +%s); python grpo_pipeline/tfz31_gpu.py --limit 6 2>&1 | grep --line-buffered -E "$F"; rc=${PIPESTATUS[0]}; echo "SMOKE_SEC $(( $(date +%s) - T0 )) rc=$rc"
[ $rc -eq 0 ] || { echo "STOP (시험 rc=$rc)"; exit 1; }
T1=$(date +%s); python grpo_pipeline/tfz31_gpu.py 2>&1 | grep --line-buffered -E "$F"; rc=${PIPESTATUS[0]}; echo "MAIN_SEC $(( $(date +%s) - T1 )) rc=$rc"
conda activate ipeval
if [ $rc -eq 0 ]; then
  for c in R1 R1L; do python grpo_pipeline/tfz_vc2_eval.py --val --cond $c --summary --fig 2>&1 | grep --line-buffered -E "TFZ_VC2EVAL .*(판정|그림)|Traceback|Error"; done
fi
[ $rc -eq 0 ] || [ $rc -eq 4 ] && python grpo_pipeline/tfz31_eval.py 2>&1 | grep --line-buffered -E "TFZ31EVAL|Traceback|Error"
echo "TFZ31_END rc=$rc $(date)"
