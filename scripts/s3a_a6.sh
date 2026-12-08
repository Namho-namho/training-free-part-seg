#!/bin/bash
#SBATCH --job-name=s3a_a6
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §49-A: SAM3 Agent 본 실행의 A6000 쪽 (사용자 2026-11-30 밤 4: A4 3DOI 가 끝나면 2 차 채점을 가장 먼저 (이 잡 뒤편 side46_2), 그 뒤 A6000 을 SAM3 Agent 에).
# 대기열 조건 = $P/tmp/s3a_go (스모크 통과 때 s3q2 가 씀). 같은 순서를 s3q2 (A5000 ×2) 와 나눠 맡음 (s3a_run.py). 서버 설정 = s3q.sh 의 A6000 설정 (한 장, 비율 0.6, SAM3 같은 GPU) + s3q2 와 같은 탐욕 · 생각 끔.
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; D=$P/a4; O=$P/out/s3a_a6; J=$SLURM_JOB_ID; M=gpt-qwen3.5-27b; PORT=$((19000 + J % 1000)); mkdir -p $O; echo "host=$(hostname) job=$J start=$(date) port=$PORT"
[ -s $P/tmp/s3a_go ] || { echo "S3A_A6_STOP s3a_go 없음"; exit 1; }
DL=$(date -d '2026-12-01 09:20' +%s); [ $(date +%s) -lt $(( DL - 1800 )) ] || { echo "S3A_A6_STOP 마감까지 30 분 미만"; exit 0; }
echo $J > $P/tmp/s3a_a6_running; trap "rm -f $P/tmp/s3a_a6_running" EXIT
source ${CONDA_SH:?CONDA_SH}; export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1
timeout -s KILL 15 stat $DATA_ROOT/ragnet/bundle/images >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
conda activate $P/miniconda3/envs/vllmq35; T0=$(date +%s); nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PYTHONPATH=$D/tf518 vllm serve $P/models/Qwen3.5-27B --served-model-name $M --quantization bitsandbytes --chat-template $D/qwen35_nothink.jinja --max-model-len 40960 --max-num-seqs 4 \
  --gpu-memory-utilization 0.6 --limit-mm-per-prompt '{"image": 8, "video": 0}' --allowed-local-media-path / --override-generation-config '{"temperature": 0.0}' --host 127.0.0.1 --port $PORT > $O/vllm_$J.log 2>&1 & SP=$!
UP=0; for i in $(seq 1 160); do curl -s -o /dev/null 127.0.0.1:$PORT/v1/models && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 15; done
[ $UP -eq 1 ] || { echo "VLLM_FAIL"; grep -iE "error|exception" $O/vllm_$J.log | tail -8 | cut -c1-300; kill $SP 2>/dev/null; exit 1; }
echo "VLLM ready after $(( $(date +%s) - T0 )) s"
conda activate sam3; cd $P/sam3_repo; python $AFF_CODE/grpo_pipeline/s3a_run.py --server http://127.0.0.1:$PORT/v1 --model $M --deadline $DL --worker a6_$J > $P/logs/s3a_a6_$J.log 2>&1
echo "S3A_A6_END rc=$? $(date) $(grep -c '^S3A a6' $P/logs/s3a_a6_$J.log) 항목"; kill $SP
