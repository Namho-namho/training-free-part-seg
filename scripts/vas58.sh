#!/bin/bash
#SBATCH --job-name=vas58
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:30:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §58-B2 (사용자 2026-12-02 "B" · 밤 일정 조정 2): VASA + Qwen3.5-27B NF4, 벤치마크마다 Random(0) 고정 목록 앞 VAS58_CAP 장 (ReasonAff → UMD → 3DOI).
# 서버 = s3b58.sh (SAM3 Agent B-3) 와 글자까지 같음 (A6000 한 장, 비율 0.6, NF4 bitsandbytes, 생각 끔 틀 qwen35_nothink.jinja, temperature 0, max-model-len 40960, 그림 8 장 한도).
# 예측 = vas58_run.py (env sam3, cwd $P/vasa_repo). 마감 = 시작 + VAS58_HOURS (기본 5 h, 끊어 돌림, 다음 잡이 이어 함). VAS58_NW = 같은 서버에 붙는 예측 프로세스 수 (기본 1 = B-3 과 같음).
# 스모크 (VAS58_SMOKE=20): ReasonAff 고정 목록 앞 20 장만 (본 실행에 그대로 셈) → 판정 (결과 전 고정: 20 장 모두 끝 · 실패 (status ≠ ok) ≤ 10 %, IoU 안 봄) → 통과면 $P/tmp/vas58_go.
#   VAS58_SMOKE_CONT=1 이면 통과 때 같은 잡에서 본 실행 (VAS58_CAP) 으로 이어 감 (기본 0 = 스모크만). 스모크 때는 채점 안 함.
# 본 실행: VAS58_CAP 장 × 3 이 다 끝나면 $P/tmp/vas58_done_<CAP> → 같은 CAP 줄은 바로 끝. 끝날 때마다 vas58_score.py (env ipeval).
# VAS58_FAKE=<가짜 서버 .py> 는 로컬 가짜 시험 전용 (conda · vLLM 대신 가짜 서버, 예측은 --mock).
set -uo pipefail; export PYTHONUTF8=1
P=${T36_P:-${AFF_ROOT:?AFF_ROOT}}; D=$P/a4; O=$P/out/vas58; J=${SLURM_JOB_ID:-mock}; M=gpt-qwen3.5-27b; PORT=$((19000 + ${SLURM_JOB_ID:-0} % 1000 + ${VAS58_PORT_ADD:-0}))
CAP=${VAS58_CAP:-200}; SM=${VAS58_SMOKE:-0}; NW=${VAS58_NW:-1}; CONT=${VAS58_SMOKE_CONT:-0}; G=${VAS58_G:-$AFF_CODE/grpo_pipeline}; VR=${VAS58_VR:-$P/vasa_repo}; FAKE=${VAS58_FAKE:-}
mkdir -p $O $P/a4test/vas $P/tmp; echo "host=$(hostname) job=$J start=$(date) port=$PORT cap=$CAP smoke=$SM nw=$NW cont=$CONT"
[ "$SM" -eq 0 ] && [ -e $P/tmp/vas58_done_$CAP ] && { echo "VAS58_SKIP 이미 $CAP × 3 끝"; exit 0; }
[ "$SM" -gt 0 ] && [ -s $P/tmp/vas58_go ] && [ "$CONT" -eq 0 ] && { echo "VAS58_SKIP 스모크 이미 통과"; exit 0; }
DL=$(( $(date +%s) + ${VAS58_HOURS:-5} * 3600 )); echo "VAS58 마감 $(date -d @$DL)"
if [ -z "$FAKE" ]; then
  source ${CONDA_SH:?CONDA_SH}; export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1
  timeout -s KILL 15 stat $DATA_ROOT/ragnet/bundle/images >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
  act() { conda activate $1; }; MOCK=""
  conda activate $P/miniconda3/envs/vllmq35; T0=$(date +%s); nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  PYTHONPATH=$D/tf518 vllm serve $P/models/Qwen3.5-27B --served-model-name $M --quantization bitsandbytes --chat-template $D/qwen35_nothink.jinja --max-model-len 40960 --max-num-seqs 4 \
    --gpu-memory-utilization 0.6 --limit-mm-per-prompt '{"image": 8, "video": 0}' --allowed-local-media-path / --override-generation-config '{"temperature": 0.0}' --host 127.0.0.1 --port $PORT > $O/vllm_$J.log 2>&1 & SP=$!
else
  act() { :; }; MOCK="--mock"; T0=$(date +%s); python $FAKE --port $PORT > $O/vllm_$J.log 2>&1 & SP=$!
fi
UP=0; for i in $(seq 1 160); do curl -s -o /dev/null 127.0.0.1:$PORT/v1/models && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep ${VAS58_POLL:-15}; done
[ $UP -eq 1 ] || { echo "VLLM_FAIL"; grep -iE "error|exception" $O/vllm_$J.log | tail -8 | cut -c1-300; kill $SP 2>/dev/null; exit 1; }
echo "VLLM ready after $(( $(date +%s) - T0 )) s"
act sam3; cd $VR
run() {  # $1 = smoke 수 (0 = 본 실행), $2 = 꼬리표
  python $G/vas58_run.py --cap $CAP --smoke $1 --reclaim --dry > $P/logs/vas58_r_${J}_$2.log 2>&1; grep -E "VAS_RECLAIM|VAS 순서" $P/logs/vas58_r_${J}_$2.log | head -4 | cut -c1-300
  local WP="" k; for k in $(seq 1 $NW); do
    python $G/vas58_run.py --server http://127.0.0.1:$PORT/v1 --model $M --deadline $DL --cap $CAP --smoke $1 --worker v58_${J}_$2$k $MOCK > $P/logs/vas58_w_${J}_$2$k.log 2>&1 & WP="$WP $!"; sleep 2
  done
  wait $WP; echo "VAS58_W_END $2 $(date) $(cat $P/logs/vas58_w_${J}_$2*.log | grep -c '^VAS v58') 항목"; grep -hE "Traceback|Error" $P/logs/vas58_w_${J}_$2*.log | grep -v "^VAS " | tail -4 | cut -c1-300; }
if [ "$SM" -gt 0 ]; then
  python - $PORT $M <<'PY'
import json, sys, urllib.request
def ask():
    r = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", data=json.dumps(dict(model=sys.argv[2], messages=[dict(role="user", content="Name three kitchen tools, comma separated.")], max_tokens=40)).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r))["choices"][0]["message"]["content"]
a, b = ask(), ask(); print("VAS58_GREEDY_CHECK", "같음" if a == b else "다름", repr((a or "")[:80]), flush=True)
PY
  run $SM s; python $G/vas58_run.py --cap $CAP --smoke $SM --count --go_file $P/tmp/vas58_go | cut -c1-1500
  [ -s $P/tmp/vas58_go ] && [ "$CONT" -eq 1 ] && run 0 m
else
  run 0 m
fi
kill $SP 2>/dev/null; sleep 5
CNT=$(python $G/vas58_run.py --cap $CAP --count); echo "$CNT"; NC=$(echo "$CNT" | awk '$1=="VAS_COUNT" && $3 < $4' | grep -c .); echo "VAS58_NOT_DONE_BENCH $NC"
[ "$NC" -eq 0 ] && [ "$(echo "$CNT" | grep -c '^VAS_COUNT')" -eq 3 ] && { date > $P/tmp/vas58_done_$CAP; echo "VAS58_ALL_DONE cap=$CAP"; }
if [ "$SM" -eq 0 ] || [ "$CONT" -eq 1 ]; then
  act ipeval; cd ${AFF_CODE:?AFF_CODE}; T46_SCORE_OK=1 python grpo_pipeline/vas58_score.py 2>&1 | cut -c1-3000; echo "VAS58_SCORE rc=${PIPESTATUS[0]} $(date)"
fi
echo "VAS58_END $(date)"
