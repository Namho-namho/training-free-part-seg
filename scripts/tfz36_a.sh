#!/bin/bash
#SBATCH --job-name=tfz36_a
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §36.4: UMD · ReasonAff 에 3DOI A′ 절차 — 그림 (tfz36_aprep) → R3 경험용 fwd + rev (tfz_vc2_gpu.py 그대로, 경험 쓰기 재료) → A′ 시험 (--limit 6) → A′ 본 실행 (tfz36_aprime) → 개발용 표 (tfz36_dev).
# A′ 묶음 확인 STOP (rc 4) 이면 그 벤치마크는 멈춤 (L 없음 → 모든 쌍 잡도 안 돎). 끊기면 같은 명령으로 (물음 이어받음).
# 제출: TFZ_TAG=tfz3ra sbatch --export=ALL [GPU 깃발] tfz36_a.sh
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; T=${TFZ_TAG:?TFZ_TAG}; VD=$P/out/$T/vcheck36/aprime; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) tag=$T"; source ${CONDA_SH:?CONDA_SH}
mkdir -p $P/tmp/triton_cache $P/tmp/xdg_cache
export TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8 VIZ_FONT=$P/fonts/NotoSansCJK-Regular.ttc
cd ${AFF_CODE:?AFF_CODE}; nvidia-smi --query-gpu=name --format=csv,noheader; [ -s $P/out/$T/run_J2k5/val_3.json ] || { echo "NO_J2_VAL3"; exit 1; }
IMG=$(grep -o '"image": "[^"]*"' $P/out/$T/groups_val_J2k5.json | head -1 | cut -d'"' -f4); timeout -s KILL 15 stat "$IMG" >/dev/null 2>&1 || { echo "NAS2_DOWN"; exit 1; }
conda activate ipeval; [ -s $VD/manifest_val.json ] || python grpo_pipeline/tfz36_aprep.py --tag $T 2>&1 | grep -E "TFZ36APREP|Traceback|Error"; [ -s $VD/manifest_ax.json ] || { echo "NO_MANIFEST"; exit 1; }
conda activate qwen35; F="TFZ|Traceback|Error|line [0-9]"
T0=$(date +%s); python grpo_pipeline/tfz_vc2_gpu.py --conds R3 --man manifest_exp.json --vd $VD --pre vcexp 2>&1 | grep --line-buffered -E "TFZ_VC2_DONE|Traceback|Error"; rc=${PIPESTATUS[0]}; echo "R3_SEC $(( $(date +%s) - T0 )) rc=$rc"; [ $rc -eq 0 ] || exit 1
T0=$(date +%s); python grpo_pipeline/tfz36_aprime.py --tag $T --limit 6 2>&1 | grep --line-buffered -E "$F" | cut -c1-300; rc=${PIPESTATUS[0]}; echo "SMOKE_SEC $(( $(date +%s) - T0 )) rc=$rc"; [ $rc -eq 0 ] || { echo "STOP (시험 rc=$rc)"; exit 1; }
T0=$(date +%s); python grpo_pipeline/tfz36_aprime.py --tag $T 2>&1 | grep --line-buffered -E "$F"; rc=${PIPESTATUS[0]}; echo "MAIN_SEC $(( $(date +%s) - T0 )) rc=$rc"
conda activate ipeval
[ $rc -eq 0 ] && python grpo_pipeline/tfz36_dev.py --tag $T 2>&1 | grep -E "TFZ36DEV|Traceback|Error" | cut -c1-1200
echo "TFZ36_A_END $T rc=$rc $(date)"
