#!/bin/bash
#SBATCH --job-name=a4q
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §30.18-5: A4-Agent, Thinker = Qwen3.5-27B (vLLM, bitsandbytes NF4, 생각 끔), 장면 생성 없음. 새 RAGNet 확인용 200 (설계 묶음): 스모크 20 → 200.
# 공식 코드 cb83d39 한 줄도 안 바꿈 (바꾼 곳 = baseline_changes.md §2). API 길: 모델 이름에 gpt 가 있어야 OpenAI 길 (utils/model_utils.py:252) → 서버 이름 gpt-qwen3.5-27b.
# 스모크 문턱 (내 결정, 미리 고정): 출력 실패 > 4/20 이거나 생각이 안 꺼졌으면 200 장으로 가지 않고 멈춤.
# 제출: sbatch <노드> a4q.sh  (A6000 k1 · k2 만)
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; R=$P/ext/A4-Agent; D=$P/a4; G=$AFF_CODE/grpo_pipeline; J=$SLURM_JOB_ID; M=gpt-qwen3.5-27b; PORT=$((18000 + J % 1000)); echo "host=$(hostname) job=$J start=$(date) port=$PORT"
source ${CONDA_SH:?CONDA_SH}
export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1 VIZ_FONT=$P/fonts/NotoSansCJK-Regular.ttc
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# 2026-11-25: $DATA_ROOT (사진 · 정답, NFS hard) 가 멈추면 A4 가 사진을 읽다 GPU 를 잡은 채 멈춤 → 먼저 확인하고 안 되면 바로 끝냄
timeout -s KILL 15 stat $DATA_ROOT/ragnet/bundle/images >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
conda activate $P/miniconda3/envs/vllmq35
T0=$(date +%s)
# 2026-11-25 (502372 실패): vllmq35 의 transformers 5.24.1 은 vLLM 0.19.1 의 그림 없는 자리표 글 처리 (메모리 재기 · 글만 처리) 를 "no images were passed" 로 막음.
# → 서버에만 transformers 5.18.0 (qwen35 판단 모델 환경과 같은 판, $D/tf518 에 --no-deps 로 따로 깖) 을 앞세움. 같은 호출이 5.18.0 에서 통과함을 CPU 잡 502447 로 확인. 환경은 안 바꿈.
PYTHONPATH=$D/tf518 python -c "import transformers; print('SERVER_TRANSFORMERS', transformers.__version__, transformers.__file__)"
PYTHONPATH=$D/tf518 vllm serve $P/models/Qwen3.5-27B --served-model-name $M --quantization bitsandbytes --chat-template $D/qwen35_nothink.jinja --max-model-len 16384 --max-num-seqs 4 \
  --gpu-memory-utilization 0.55 --limit-mm-per-prompt '{"image": 2, "video": 0}' --host 127.0.0.1 --port $PORT > $P/logs/a4q_vllm_$J.log 2>&1 & SP=$!
UP=0; for i in $(seq 1 160); do curl -s -o /dev/null 127.0.0.1:$PORT/v1/models && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 15; done
[ $UP -eq 1 ] || { echo "VLLM_FAIL after ~$((i * 15)) s"; grep -iE "error|exception" $P/logs/a4q_vllm_$J.log | tail -10; exit 1; }
echo "VLLM ready after $(( $(date +%s) - T0 )) s"; nvidia-smi --query-gpu=memory.used --format=csv,noheader; grep -m3 -iE "quantization|bitsandbytes|version" $P/logs/a4q_vllm_$J.log
curl -s 127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\": \"$M\", \"messages\": [{\"role\": \"user\", \"content\": \"Reply with one word: hello\"}], \"max_tokens\": 64, \"temperature\": 0}" > $P/logs/a4q_hello_$J.json
echo "HELLO $(cat $P/logs/a4q_hello_$J.json | head -c 600)"
grep -q "think>" $P/logs/a4q_hello_$J.json && { echo "THINK_NOT_OFF"; kill $SP; exit 1; }
conda activate a4agent; cd $R; echo "REPO $(git rev-parse --short HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
OUTD=output/3DOI/$M
run() {  # a4_repro.sh 의 run 과 같음: 공식 agent.py 그대로, 예외로 멈추면 그 표본을 실패 (빈 마스크) 로 적고 --resume 으로 이어감
  for t in $(seq 1 250); do
    L=$P/logs/a4q_agent_${J}_$2_$t.log; python inference/agent.py --dataset-type 3DOI --dataset-path $1 --model-name $M --api-url http://127.0.0.1:$PORT/v1 --api-key EMPTY --resume > $L 2>&1; rc=$?
    echo "RUN $2 try $t rc=$rc $(date +%T) masks=$(ls $OUTD/*/mask.png 2>/dev/null | wc -l)"
    [ $rc -eq 0 ] && break; grep -E "Error|Traceback" $L | tail -3
    curl -s -o /dev/null 127.0.0.1:$PORT/v1/models || { echo "SERVER_DOWN (실패 표시 안 함)"; tail -20 $P/logs/a4q_vllm_$J.log; exit 1; }
    grep -q "APIConnectionError\|ConnectionError" $L && { echo "CONN_ERR (실패 표시 안 함)"; exit 1; }
    python $G/a4_mark_fail.py $OUTD $L | tail -2
  done; }
T1=$(date +%s); run $D/ragnet2val_smoke smoke; T2=$(date +%s); echo "SMOKE_SEC $((T2 - T1)) (사진당 $(( (T2 - T1) / 20 )) s)"
conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; python grpo_pipeline/a4q_eval.py $M smoke --only-present | tee $P/logs/a4q_smoke_eval_$J.txt
NF=$(grep -o '"failed": [0-9]*' $P/logs/a4q_smoke_eval_$J.txt | head -1 | grep -o '[0-9]*$'); echo "SMOKE_FAILED ${NF:-?}"
[ -n "$NF" ] && [ "$NF" -le 4 ] || { echo "SMOKE_GATE_STOP (출력 실패 > 4/20)"; kill $SP; exit 1; }
conda activate a4agent; cd $R; T3=$(date +%s); run $D/ragnet2val full; T4=$(date +%s); echo "FULL_SEC $((T4 - T3)) (새로 돈 사진 180 장 기준 $(( (T4 - T3) / 180 )) s/장)"
conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; python grpo_pipeline/a4q_eval.py $M full --fig
grep -c "POST /v1/chat/completions" $P/logs/a4q_vllm_$J.log; kill $SP; echo "A4Q_END $(date)"
