#!/bin/bash
#SBATCH --job-name=a4g8
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=88G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §43.4 (사용자 2026-11-28 "A4 뽑기 설정 확정: 지금 점검"): A4 를 3DOI 개발용 200 (ragnet2val, a4temp 와 같은 입력) 에 "탐욕 + 출력 한도 8192" 로 한 번.
# 뽑기 = 공식 Qwen 길 값 (temperature 1e-6 · repetition_penalty 1.05), 출력 한도만 8192 (A4T0_MAXTOK). 나머지 = a4temp.sh 와 글자 그대로 (vLLM NF4 · 생각 끔 틀 · 0.55 · Dreamer 없음 · 그림 저장 막은 사본).
# 바꾼 곳: agent_nofig_g8.py = agent_nofig.py + `import a4t0_patch` 한 줄. 모델 이름 gpt-qwen3.5-27b-g8 (출력 폴더 따로, 새로 — 1280 실행을 이어 받지 않음). 끊기면 같은 명령으로 --resume.
# 끝에: a4q_eval.py (같은 채점, evalq_g8) → tfz43_a4g8.py (탐욕 8192 − 온도 0.7 8192, 영상 단위 구간 · 층별 · 8192 에서 잘린 장 · 실패) → 미리 정한 규칙 자동 적용:
#   +0.01 이상 = $P/tmp/a4set_g8 (A4 test 를 탐욕 8192 로, UMD → ReasonAff → 3DOI) · 미만 = $P/tmp/a4set_t07 (온도 0.7 유지, 보류 조각 다시). 재개 문 · yield 는 안 건드림.
# 예상 (추측): vLLM 올리기 약 5 min + 200 장 (1280 때 54 s/장, 잘린 25 장은 더 길어짐) ≈ 4–5 h.
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; R=$P/ext/A4-Agent; D=$P/a4; G=$AFF_CODE/grpo_pipeline; J=$SLURM_JOB_ID; M=gpt-qwen3.5-27b-g8; PORT=$((18000 + J % 1000)); echo "host=$(hostname) job=$J start=$(date) port=$PORT"
source ${CONDA_SH:?CONDA_SH}
export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1 A4T0_LOG=$P/logs/a4g8_finish_$J.jsonl A4T0_MAXTOK=8192
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
timeout -s KILL 15 stat $DATA_ROOT/ragnet/bundle/images >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
conda activate $P/miniconda3/envs/vllmq35; T0=$(date +%s)
PYTHONPATH=$D/tf518 vllm serve $P/models/Qwen3.5-27B --served-model-name $M --quantization bitsandbytes --chat-template $D/qwen35_nothink.jinja --max-model-len 16384 --max-num-seqs 4 \
  --gpu-memory-utilization 0.55 --limit-mm-per-prompt '{"image": 2, "video": 0}' --host 127.0.0.1 --port $PORT > $P/logs/a4g8_vllm_$J.log 2>&1 & SP=$!
UP=0; for i in $(seq 1 160); do curl -s -o /dev/null 127.0.0.1:$PORT/v1/models && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 15; done
[ $UP -eq 1 ] || { echo "VLLM_FAIL after ~$((i * 15)) s"; grep -iE "error|exception" $P/logs/a4g8_vllm_$J.log | tail -10; exit 1; }
echo "VLLM ready after $(( $(date +%s) - T0 )) s · 서버 seed $(grep -oE 'seed=[0-9None]+' $P/logs/a4g8_vllm_$J.log | head -1)"
curl -s 127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\": \"$M\", \"messages\": [{\"role\": \"user\", \"content\": \"Reply with one word: hello\"}], \"max_tokens\": 64, \"temperature\": 1e-6, \"repetition_penalty\": 1.05}" > $P/logs/a4g8_hello_$J.json
echo "HELLO $(head -c 400 $P/logs/a4g8_hello_$J.json)"; grep -q "think>" $P/logs/a4g8_hello_$J.json && { echo "THINK_NOT_OFF"; kill $SP; exit 1; }
conda activate a4agent; cd $R; echo "REPO $(git rev-parse --short HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
cp $G/a4t0_patch.py inference/a4t0_patch.py
AG=inference/agent_nofig_g8.py; sed '132,134s/^/#/' inference/agent.py | sed '14a import a4t0_patch  # §43.4 뽑기 설정만 (temperature 1e-6 · repetition_penalty 1.05 · max_tokens = A4T0_MAXTOK 8192)' > $AG
ND=$(diff inference/agent.py $AG | grep -c "^>"); echo "AGENT_DIFF $ND 줄 (그림 저장 3 + import 1 이어야 함)"; diff inference/agent.py $AG | grep "^>" | cut -c1-160
[ "$ND" = 4 ] || { echo "AGENT_COPY_FAIL"; kill $SP; exit 1; }
sed -n 14,15p $AG | grep -q "^from utils.model_utils import generate_response" || { echo "IMPORT_PLACE_FAIL"; sed -n 13,16p $AG; kill $SP; exit 1; }
OUTD=output/3DOI/$M
run() {  # a4q.sh 의 run 과 같음 (예외로 멈추면 그 표본을 실패로 적고 --resume)
  for t in $(seq 1 250); do
    L=$P/logs/a4g8_agent_${J}_$t.log; python $AG --dataset-type 3DOI --dataset-path $1 --model-name $M --api-url http://127.0.0.1:$PORT/v1 --api-key EMPTY --resume > $L 2>&1; rc=$?
    echo "RUN try $t rc=$rc $(date +%T) masks=$(ls $OUTD/*/mask.png 2>/dev/null | wc -l)"; [ $t -eq 1 ] && grep -m1 "A4T0_PATCH" $L
    [ $rc -eq 0 ] && break; grep -E "Error|Traceback" $L | tail -3
    curl -s -o /dev/null 127.0.0.1:$PORT/v1/models || { echo "SERVER_DOWN (실패 표시 안 함)"; tail -20 $P/logs/a4g8_vllm_$J.log; exit 1; }
    grep -q "APIConnectionError\|ConnectionError" $L && { echo "CONN_ERR (실패 표시 안 함)"; exit 1; }
    python $G/a4_mark_fail.py $OUTD $L | tail -2
  done; }
T3=$(date +%s); run $D/ragnet2val; T4=$(date +%s); echo "FULL_SEC $((T4 - T3)) ($(( (T4 - T3) / 200 )) s/장)"
grep -c "POST /v1/chat/completions" $P/logs/a4g8_vllm_$J.log; kill $SP
conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; python grpo_pipeline/a4q_eval.py $M g8 | cut -c1-900
python grpo_pipeline/tfz43_a4g8.py --logs "$P/logs/a4g8_finish_*.jsonl" | cut -c1-3000
echo "A4G8_END $(date)"
