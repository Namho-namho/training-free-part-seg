#!/bin/bash
#SBATCH --job-name=s3b58
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:30:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §58-B3 (사용자 2026-12-02 "B-3"): SAM3 Agent 를 벤치마크마다 Random(0) 고정 300 장까지 (ReasonAff → UMD → 3DOI, ReasonAff 앞 89 장은 12-01 본 실행에서 끝남 → 이어서).
# 모델 · 서버 설정 · 도구 · 순서 = s3a_a6.sh · s3q3.sh 그대로 (A6000 한 장, 비율 0.6, Qwen3.5-27B NF4, 생각 끔 틀, temperature 0). 바뀐 것 = s3a_run.py --cap 300 --reclaim · 마감 = 시작 + S3B_HOURS (기본 5 h, 다른 일이 A6000 을 쓰도록 끊어 돌림).
# 300 × 3 이 다 끝나면 $P/tmp/s3b58_done → 다음 줄은 바로 끝. 끝날 때마다 tfz49_s3a_score.py (같은 300 장 앞부분에서 SAM3 · A4 · Ours · 기본 후보).
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; D=$P/a4; O=$P/out/s3b58; J=$SLURM_JOB_ID; M=gpt-qwen3.5-27b; PORT=$((19000 + J % 1000)); mkdir -p $O; echo "host=$(hostname) job=$J start=$(date) port=$PORT"
[ -e $P/tmp/s3b58_done ] && { echo "S3B58_SKIP 이미 300 × 3 끝"; exit 0; }
DL=$(( $(date +%s) + ${S3B_HOURS:-5} * 3600 )); echo "S3B58 마감 $(date -d @$DL)"
source ${CONDA_SH:?CONDA_SH}; export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1
timeout -s KILL 15 stat $DATA_ROOT/ragnet/bundle/images >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
conda activate $P/miniconda3/envs/vllmq35; T0=$(date +%s); nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PYTHONPATH=$D/tf518 vllm serve $P/models/Qwen3.5-27B --served-model-name $M --quantization bitsandbytes --chat-template $D/qwen35_nothink.jinja --max-model-len 40960 --max-num-seqs 4 \
  --gpu-memory-utilization 0.6 --limit-mm-per-prompt '{"image": 8, "video": 0}' --allowed-local-media-path / --override-generation-config '{"temperature": 0.0}' --host 127.0.0.1 --port $PORT > $O/vllm_$J.log 2>&1 & SP=$!
UP=0; for i in $(seq 1 160); do curl -s -o /dev/null 127.0.0.1:$PORT/v1/models && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 15; done
[ $UP -eq 1 ] || { echo "VLLM_FAIL"; grep -iE "error|exception" $O/vllm_$J.log | tail -8 | cut -c1-300; kill $SP 2>/dev/null; exit 1; }
echo "VLLM ready after $(( $(date +%s) - T0 )) s"
conda activate sam3; cd $P/sam3_repo; python $AFF_CODE/grpo_pipeline/s3a_run.py --server http://127.0.0.1:$PORT/v1 --model $M --deadline $DL --worker b58_$J --cap 300 --reclaim > $P/logs/s3b58_w_$J.log 2>&1
echo "S3B58_W_END rc=$? $(date) $(grep -c '^S3A b58' $P/logs/s3b58_w_$J.log) 항목"; kill $SP; sleep 5
N=0; for B in tfz3ra tfz4umd tfz2; do c=$(ls $P/a4test/s3a/$B/*/meta.json 2>/dev/null | grep -c .); echo "S3B58_COUNT $B $c"; N=$((N + (c >= 300 ? 300 : c))); done
[ $N -ge 900 ] && { date > $P/tmp/s3b58_done; echo "S3B58_ALL_DONE"; }
[ -e $P/out/tfz49/s3a_score_89.json ] || cp $P/out/tfz49/s3a_score.json $P/out/tfz49/s3a_score_89.json  # 12-01 의 89 장 채점 보관
conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; T46_SCORE_OK=1 python grpo_pipeline/tfz49_s3a_score.py 2>&1 | cut -c1-3000; echo "S3B58_SCORE rc=${PIPESTATUS[0]} $(date)"
echo "S3B58_END $(date)"
