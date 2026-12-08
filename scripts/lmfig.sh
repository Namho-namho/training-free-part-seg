#!/bin/bash
#SBATCH --job-name=lmfig
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §53 (사용자 2026-11-30 밤): Results 정성 비교 그림 사진에만 AffordanceVLM-7B · LISA-7B-v1 (예전 스크립트 · 설정 그대로: bf16, 양자화 없음) → 칸을 늘린 그림.
# 대기열: SAM3 Agent 스모크 · 본 실행 · A4 3DOI 줄보다 뒤 (빈 자리에서만 — 그 잡들을 늦추지 않음). GPU = A5000 한 장 ({GPU}).
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; O=$P/out/lmfig; J=$SLURM_JOB_ID; mkdir -p $O; echo "host=$(hostname) job=$J start=$(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
source ${CONDA_SH:?CONDA_SH}; export OMP_NUM_THREADS=8
timeout -s KILL 15 stat $DATA_ROOT/ragnet/bundle/images >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; export T46_SCORE_OK=1 VIZ_FONT=$P/fonts/NotoSansCJK-Regular.ttc
python grpo_pipeline/tfz53_lmprep.py 2>&1 | cut -c1-1500
conda activate affvlm; (while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $P/logs/lmfig_${J}_vram.log; sleep 5; done) & MON=$!
for B in tfz3ra tfz4umd tfz2; do
  [ -s $O/samples_$B.json ] || { echo "LMFIG $B 목록 없음 — 건너뜀"; continue; }
  T0=$(date +%s); python $AFF_CODE/grpo_pipeline/affvlm_infer.py --samples $O/samples_$B.json --n 999 --mode trps --precision bf16 --out $O/affvlm_$B > $O/affvlm_${B}_$J.log 2>&1; echo "LMFIG affvlm $B rc=$? $(( $(date +%s) - T0 )) s"; grep -E "^\[load\]|SUMMARY|Traceback|Error" $O/affvlm_${B}_$J.log | cut -c1-400
  T0=$(date +%s); python $AFF_CODE/grpo_pipeline/lisa_infer.py --samples $O/samples_$B.json --n 999 --mode trps --precision bf16 --out $O/lisa_$B > $O/lisa_${B}_$J.log 2>&1; echo "LMFIG lisa $B rc=$? $(( $(date +%s) - T0 )) s"; grep -E "^\[load\]|SUMMARY|Traceback|Error" $O/lisa_${B}_$J.log | cut -c1-400
done
kill $MON; echo "nvidia-smi peak MiB: $(sort -n $P/logs/lmfig_${J}_vram.log | tail -1)"
conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}
python grpo_pipeline/tfz52_slides.py --only 3 --cols affvlm,lisa,a4,ours 2>&1 | grep -E "T52|Error|Traceback" | cut -c1-1200; echo "LMFIG_FIG rc=${PIPESTATUS[0]}"
if ls $P/a4test/s3a/*/*/meta.json >/dev/null 2>&1; then python grpo_pipeline/tfz52_slides.py --only 3 --cols affvlm,lisa,s3a,a4,ours 2>&1 | grep -E "T52_(FIG|END|FIG3_MISSING)|Error|Traceback" | cut -c1-1200; echo "LMFIG_FIG_S3A rc=${PIPESTATUS[0]}"; fi
echo "LMFIG_END $(date)"
