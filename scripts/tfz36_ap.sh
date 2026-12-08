#!/bin/bash
#SBATCH --job-name=tfz36_ap
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §36.1–36.2 모든 쌍 묻기 + 규칙 비교 (TAG 하나). TAG=tfz2 이면 §36.3 추가 분석 (CPU) 도 먼저, 개발용 점검 (A′ R1+L 기록과 같아야 함, 다르면 멈춤).
# 경험 L: tfz2 = out/tfz2/vcheck31/L.json, 그 밖 = out/<TAG>/vcheck36/aprime/L.json (tfz3ra 는 쓰기 층 거르기로 남는 묶음이 다르면 aprime_use/L.json, §36.10-3). 순서: 개발용 → 경험용. 끊기면 같은 명령으로 (물음 이어받음).
# 제출: TFZ_TAG=tfz2 sbatch --gres=gpu:high_perf:1 <노드> --export=ALL tfz36_ap.sh   (A5000 이면 --gres=gpu:normal:1 <노드>)
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; T=${TFZ_TAG:?TFZ_TAG}; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) tag=$T"; source ${CONDA_SH:?CONDA_SH}
mkdir -p $P/tmp/triton_cache $P/tmp/xdg_cache
export TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8 VIZ_FONT=$P/fonts/NotoSansCJK-Regular.ttc
cd ${AFF_CODE:?AFF_CODE}; nvidia-smi --query-gpu=name --format=csv,noheader
IMG=$(grep -o '"image": "[^"]*"' $P/out/$T/groups_val_J2k5.json | head -1 | cut -d'"' -f4); timeout -s KILL 15 stat "$IMG" >/dev/null 2>&1 || { echo "NAS2_DOWN"; exit 1; }
if [ $T = tfz2 ]; then L=$P/out/tfz2/vcheck31/L.json; else L=$P/out/$T/vcheck36/aprime/L.json; fi; [ -s $L ] || { echo "NO_L $L"; exit 1; }
conda activate ipeval
if [ $T = tfz3ra ]; then  # §36.10-3 (사용자 2026-11-27): 경험 거르기를 "쓰기 층 Δ ≥ 0" 으로 다시 셈 (저장된 기록만) → 남는 묶음이 다르면 새 묶음으로 개발용 R1+L 만 다시 → 모든 쌍은 새 묶음
  python grpo_pipeline/tfz36_refilt.py --tag $T 2>&1 | grep -E "TFZ36REFILT|Traceback|Error" | cut -c1-1500; rf=${PIPESTATUS[0]}; echo "REFILT rc=$rf"
  python grpo_pipeline/tfz36_dev.py --tag $T --out dev_table.json 2>&1 | grep -E "TFZ36DEV|Traceback|Error" | cut -c1-1200  # 전체 Δ 묶음 표 (기준 2 = 쓰기 층)
  case $rf in
    0) echo "REFILT 같음 — 전체 Δ 묶음 그대로";;
    10) VU=$P/out/$T/vcheck36/aprime_use; conda activate qwen35
        T0=$(date +%s); python grpo_pipeline/tfz36_r1l.py --tag $T --L $VU/L.json --out $VU/vcval_R1L.json 2>&1 | grep --line-buffered -E "TFZ31|Traceback|Error"; r=${PIPESTATUS[0]}; echo "R1L_USE_SEC $(( $(date +%s) - T0 )) rc=$r"; [ $r -eq 0 ] || exit 1
        conda activate ipeval; python grpo_pipeline/tfz36_dev.py --tag $T --r1l $VU/vcval_R1L.json --out dev_table_use.json 2>&1 | grep -E "TFZ36DEV|Traceback|Error" | cut -c1-1200
        L=$VU/L.json; echo "REFILT 다름 — 모든 쌍 묻기는 새 묶음 $L";;
    11) echo "STOP 새 조건으로 남는 경험 없음 (멈추고 보고)"; exit 11;;
    *) echo "REFILT 실패 rc=$rf — 전체 Δ 묶음으로 진행";;
  esac
fi
[ $T = tfz2 ] && python grpo_pipeline/tfz36_more.py 2>&1 | grep -E "TFZ36MORE|Traceback|Error" | cut -c1-900
for S in dev exp; do python grpo_pipeline/tfz36_prep.py --tag $T --set $S 2>&1 | grep -E "TFZ36PREP|Traceback|Error"; [ -s $P/out/$T/vcheck36/part_$S.json ] || { echo "NO_PART $S"; exit 1; }; done
conda activate qwen35; F="TFZ36|Traceback|Error|line [0-9]"
for S in dev exp; do
  CK=""; [ $T = tfz2 ] && [ $S = dev ] && CK="--check"
  T0=$(date +%s); python grpo_pipeline/tfz36_gpu.py --tag $T --set $S --L $L $CK 2>&1 | grep --line-buffered -E "$F"; rc=${PIPESTATUS[0]}; echo "ASK_SEC $S $(( $(date +%s) - T0 )) rc=$rc"
  [ $rc -eq 0 ] || { echo "STOP rc=$rc"; exit $rc; }
done
conda activate ipeval
for S in dev exp; do python grpo_pipeline/tfz36_rules.py --tag $T --set $S 2>&1 | grep -E "TFZ36RULES|Traceback|Error" | cut -c1-600; done
echo "TFZ36_AP_END $T $(date)"
