#!/bin/bash
#SBATCH --job-name=a4temp
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=88G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §41-3a (사용자 2026-11-28 "방식 확정 + 최종 판정" 3a): A4 온도 민감도 — 3DOI 개발용 200 (ragnet2val, 지금 A4 개발용 값 0.594 와 같은 입력) 을
# 공식 Qwen 길의 뽑기 설정 (temperature 1e-6 · repetition_penalty 1.05 · max_tokens 1280) 으로 한 번. 나머지 = 지금 A4 실행과 같음 (vLLM NF4 · 생각 끔 틀 · 0.55 · Dreamer 없음 · 그림 저장 막은 사본 a4t.sh 와 같음).
# 바꾼 곳: agent_nofig_t0.py = agent_nofig.py + `import a4t0_patch` 한 줄 (OpenAIInterface 요청 인자 셋 + finish_reason 기록). 모델 이름 gpt-qwen3.5-27b-t0 (출력 폴더 따로).
# 끝에: a4q_eval.py (같은 채점) → a4temp_cmp.py (사진별 차 영상 단위 구간 · 층별 · 1280 에서 잘린 사진 수) → 미리 정한 규칙: 전체 차 < +0.01 이면 $P/tmp/a4t_resume_ok 를 쓰고 $P/tmp/a4t_yield 를 지움 (보류한 A4 test 조각 바로 다시), ≥ +0.01 이면 사용자가 정함 (보류 유지).
# 예상 (추측): vLLM 올리기 약 5–11 min + 200 장 × 약 30 s ≈ 1.8 h.
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; R=$P/ext/A4-Agent; D=$P/a4; G=$AFF_CODE/grpo_pipeline; J=$SLURM_JOB_ID; M=gpt-qwen3.5-27b-t0; PORT=$((18000 + J % 1000)); echo "host=$(hostname) job=$J start=$(date) port=$PORT"
source ${CONDA_SH:?CONDA_SH}
export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1 A4T0_LOG=$P/logs/a4temp_finish_$J.jsonl
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
timeout -s KILL 15 stat $DATA_ROOT/ragnet/bundle/images >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
conda activate $P/miniconda3/envs/vllmq35; T0=$(date +%s)
PYTHONPATH=$D/tf518 vllm serve $P/models/Qwen3.5-27B --served-model-name $M --quantization bitsandbytes --chat-template $D/qwen35_nothink.jinja --max-model-len 16384 --max-num-seqs 4 \
  --gpu-memory-utilization 0.55 --limit-mm-per-prompt '{"image": 2, "video": 0}' --host 127.0.0.1 --port $PORT > $P/logs/a4temp_vllm_$J.log 2>&1 & SP=$!
UP=0; for i in $(seq 1 160); do curl -s -o /dev/null 127.0.0.1:$PORT/v1/models && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 15; done
[ $UP -eq 1 ] || { echo "VLLM_FAIL after ~$((i * 15)) s"; grep -iE "error|exception" $P/logs/a4temp_vllm_$J.log | tail -10; exit 1; }
echo "VLLM ready after $(( $(date +%s) - T0 )) s · 서버 seed $(grep -oE 'seed=[0-9None]+' $P/logs/a4temp_vllm_$J.log | head -1)"
curl -s 127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\": \"$M\", \"messages\": [{\"role\": \"user\", \"content\": \"Reply with one word: hello\"}], \"max_tokens\": 64, \"temperature\": 1e-6, \"repetition_penalty\": 1.05}" > $P/logs/a4temp_hello_$J.json
echo "HELLO $(head -c 400 $P/logs/a4temp_hello_$J.json)"; grep -q "think>" $P/logs/a4temp_hello_$J.json && { echo "THINK_NOT_OFF"; kill $SP; exit 1; }
conda activate a4agent; cd $R; echo "REPO $(git rev-parse --short HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
cp $G/a4t0_patch.py inference/a4t0_patch.py
AG=inference/agent_nofig_t0.py; sed '132,134s/^/#/' inference/agent.py | sed '14a import a4t0_patch  # §41-3a 뽑기 설정만 (temperature 1e-6 · repetition_penalty 1.05 · max_tokens 1280)' > $AG
ND=$(diff inference/agent.py $AG | grep -c "^>"); echo "AGENT_DIFF $ND 줄 (그림 저장 3 + import 1 이어야 함)"; diff inference/agent.py $AG | grep "^>" | cut -c1-160
[ "$ND" = 4 ] || { echo "AGENT_COPY_FAIL"; kill $SP; exit 1; }
sed -n 14,15p $AG | grep -q "^from utils.model_utils import generate_response" || { echo "IMPORT_PLACE_FAIL"; sed -n 13,16p $AG; kill $SP; exit 1; }
OUTD=output/3DOI/$M
run() {  # a4q.sh 의 run 과 같음 (예외로 멈추면 그 표본을 실패로 적고 --resume)
  for t in $(seq 1 250); do
    L=$P/logs/a4temp_agent_${J}_$t.log; python $AG --dataset-type 3DOI --dataset-path $1 --model-name $M --api-url http://127.0.0.1:$PORT/v1 --api-key EMPTY --resume > $L 2>&1; rc=$?
    echo "RUN try $t rc=$rc $(date +%T) masks=$(ls $OUTD/*/mask.png 2>/dev/null | wc -l)"; [ $t -eq 1 ] && grep -m1 "A4T0_PATCH" $L
    [ $rc -eq 0 ] && break; grep -E "Error|Traceback" $L | tail -3
    curl -s -o /dev/null 127.0.0.1:$PORT/v1/models || { echo "SERVER_DOWN (실패 표시 안 함)"; tail -20 $P/logs/a4temp_vllm_$J.log; exit 1; }
    grep -q "APIConnectionError\|ConnectionError" $L && { echo "CONN_ERR (실패 표시 안 함)"; exit 1; }
    python $G/a4_mark_fail.py $OUTD $L | tail -2
  done; }
T3=$(date +%s); run $D/ragnet2val; T4=$(date +%s); echo "FULL_SEC $((T4 - T3)) ($(( (T4 - T3) / 200 )) s/장)"
grep -c "POST /v1/chat/completions" $P/logs/a4temp_vllm_$J.log; kill $SP
conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; python grpo_pipeline/a4q_eval.py $M t0 | cut -c1-900
python grpo_pipeline/a4temp_cmp.py --log $A4T0_LOG | cut -c1-1500
echo "A4TEMP_END $(date)"
