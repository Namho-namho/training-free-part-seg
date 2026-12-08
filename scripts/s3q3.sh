#!/bin/bash
#SBATCH --job-name=s3q3
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:30:00
#SBATCH --output=logs/%x_%j.out
# §55-3 (2026-12-01 05:3x, 내 실수 고침): s3q2 (A5000 ×2) 가 vLLM 시작에서 멈춤 — GPU 0 한 장 비율 0.90 이면 27B NF4 무게 (18.05 GiB) 뒤 KV 0.75 GiB < 문맥 40,960 에 필요한 2.68 GiB (§41.7 에서 이미 안 맞는다고 적었는데 계획 때 다시 셈 안 함).
#   → A6000 한 장 (s3a_a6.sh 와 같은 서버 설정: 비율 0.6, SAM3 + 에이전트 같은 GPU). 그 밖 (표본 · 문 · 본 실행 순서 · 마감 09:20 · 채점) 은 s3q2.sh 그대로.
# (원래 머리글) design_tfgrpo.md §49 (사용자 2026-11-30 밤 "SAM3 Agent — 내일 Results 표" A-2): SAM3 Agent (공식 sam3/agent, s3q_run.py 그대로) + Qwen3.5-27B NF4 스모크 — 3DOI 개발용 앞 20 장 (s3q.sh 와 같은 20 장).
# A5000 한 장에는 안 들어감 (§41.7 s3q_a5: 27B NF4 무게 18.05 GiB 뒤 KV · SAM3 자리 모자람) → A5000 두 장: vLLM = GPU 0 (비율 0.90), SAM3 + 에이전트 = GPU 1. 실행 자리만 바뀜, 모델 · 프롬프트 · 도구는 그대로.
# A4-Agent 와 같은 조건 (사용자 A-4): 같은 Qwen3.5-27B 무게 · vLLM bitsandbytes NF4 · 생각 끔 틀 (qwen35_nothink.jinja, A4 와 같음) · 탐욕 = 서버 기본 뽑기 설정을 temperature 0 으로 (--override-generation-config; 에이전트는 온도를 안 보냄 → 서버 기본이 쓰임).
#   출력 한도는 공식 send_generate_request 기본 4,096 그대로 (A4 는 공식 OpenAI 길 8,192 — 둘 다 각자 공식 값). 바꾼 곳 = baseline_changes.md §9.
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; D=$P/a4; O=$P/out/s3q_a6; J=$SLURM_JOB_ID; M=gpt-qwen3.5-27b; PORT=$((19000 + J % 1000)); mkdir -p $O; echo "host=$(hostname) job=$J start=$(date) port=$PORT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
NG=$(nvidia-smi -L | grep -c GPU); [ "$NG" -ge 1 ] || { echo "S3Q3_STOP GPU 없음"; exit 1; }
source ${CONDA_SH:?CONDA_SH}; export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1
timeout -s KILL 15 stat $DATA_ROOT/ragnet/bundle/images >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
conda activate ipeval; python -c "
import json; V = json.load(open('$P/out/tfx/bundles/ragnet2_val.json'))[:20]
json.dump([dict(id=s['id'], image=s['image'], trps=s['trps'], mask=s['gt']) for s in V], open('$O/samples20.json', 'w'), indent=0); print('S3Q3 표본 (개발용)', len(V))"
conda activate $P/miniconda3/envs/vllmq35; T0=$(date +%s); vllm --version 2>/dev/null | head -1
PYTHONPATH=$D/tf518 vllm serve $P/models/Qwen3.5-27B --served-model-name $M --quantization bitsandbytes --chat-template $D/qwen35_nothink.jinja --max-model-len 40960 --max-num-seqs 4 \
  --gpu-memory-utilization 0.6 --limit-mm-per-prompt '{"image": 8, "video": 0}' --allowed-local-media-path / --override-generation-config '{"temperature": 0.0}' --host 127.0.0.1 --port $PORT > $O/vllm_$J.log 2>&1 & SP=$!
UP=0; for i in $(seq 1 160); do curl -s -o /dev/null 127.0.0.1:$PORT/v1/models && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 15; done
[ $UP -eq 1 ] || { echo "VLLM_FAIL"; grep -iE "error|exception" $O/vllm_$J.log | tail -8 | cut -c1-300; kill $SP 2>/dev/null; exit 1; }
echo "VLLM ready after $(( $(date +%s) - T0 )) s"; grep -iE "generation config|override|sampling" $O/vllm_$J.log | head -4 | cut -c1-300; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
# 탐욕 확인: 같은 글 요청 두 번 (온도 안 보냄) → 같은 답이어야 함
python - <<EOF
import json, urllib.request
def ask():
    r = urllib.request.Request("http://127.0.0.1:$PORT/v1/chat/completions", data=json.dumps(dict(model="$M", messages=[dict(role="user", content="Name three kitchen tools, comma separated.")], max_completion_tokens=40)).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r))["choices"][0]["message"]["content"]
a, b = ask(), ask(); print("S3Q3_GREEDY_CHECK", "같음" if a == b else "다름", repr(a[:80]), flush=True)
EOF
conda activate sam3; cd $P/sam3_repo; T1=$(date +%s)
python $AFF_CODE/grpo_pipeline/s3q_run.py --samples $O/samples20.json --n 20 --out $O --model $M --server http://127.0.0.1:$PORT/v1 > $O/agent_$J.log 2>&1; echo "AGENT rc=$? $(( $(date +%s) - T1 )) s"
grep -E "Traceback|Error" $O/agent_$J.log | tail -5 | cut -c1-300; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
conda activate ipeval; python -c "
import json, collections, numpy as np; S = json.load(open('$O/summary.json')); xs = list(S.values()); L = json.load(open('$O/load_sec.json')) if __import__('os').path.exists('$O/load_sec.json') else {}
print('S3Q3 결과', len(xs), '/ 20', dict(collections.Counter(r['status'] for r in xs)), '사진당 초 평균', round(float(np.mean([r['sec'] for r in xs])), 1) if xs else None,
      '중앙', round(float(np.median([r['sec'] for r in xs])), 1) if xs else None, '최대', round(float(max(r['sec'] for r in xs)), 1) if xs else None,
      'LLM 호출 평균', round(float(np.mean([r.get('llm_calls') or 0 for r in xs])), 1) if xs else None, 'LLM 초 평균', round(float(np.mean([r.get('llm_sec', 0) for r in xs])), 1) if xs else None,
      'SAM3 초 평균', round(float(np.mean([r.get('sam_sec', 0) for r in xs])), 1) if xs else None, '개발용 gIoU', round(float(np.mean([r['iou'] for r in xs])), 3) if xs else None, '적재', L)"
cd ${AFF_CODE:?AFF_CODE}; python grpo_pipeline/a4time.py --s3q $O $J 2>&1 | grep -E "S3QTIME|Traceback|Error" | cut -c1-1500
# --- §49-A 본 실행 문 (사용자 미리 승인 2026-11-30 밤: 스모크가 끝까지 · 실패 ≤ 10 % · 같은 입력 같은 답 → 바로 시작, 아니면 보고만) ---
conda activate sam3; cd $P/sam3_repo; T2=$(date +%s)  # 같은 입력 같은 답: 앞 2 장을 다시 → 마스크 (pred_masks) 가 같은지
python $AFF_CODE/grpo_pipeline/s3q_run.py --samples $O/samples20.json --n 2 --out $O/rep --model $M --server http://127.0.0.1:$PORT/v1 > $O/rep_$J.log 2>&1; echo "REP rc=$? $(( $(date +%s) - T2 )) s"
conda activate ipeval; GRD=$(grep -c "S3Q3_GREEDY_CHECK 같음" $P/logs/s3q3_$J.out 2>/dev/null); GRD=${GRD:-0}; python - <<EOF
import json, glob, os
S = json.load(open("$O/summary.json")); xs = list(S.values()); n = len(xs); fail = sum(r["status"] != "ok" for r in xs)
same = []
for f in sorted(glob.glob("$O/rep/agent_output/*_pred.json")):
    g = "$O/agent_output/" + os.path.basename(f); same.append(os.path.exists(g) and json.load(open(f)).get("pred_masks") == json.load(open(g)).get("pred_masks"))
G = dict(n=n, fail=fail, fail_rate=round(fail / max(1, n), 3), rep_files=len(same), rep_same=sum(same), greedy_text=int("$GRD".split()[0]) > 0,
         sec_mean=round(sum(r["sec"] for r in xs) / max(1, n), 1))
G["go"] = n == 20 and G["fail_rate"] <= .10 and len(same) == 2 and all(same) and G["greedy_text"]
json.dump(G, open("$O/gate.json", "w")); print("S3Q3_" + ("GO" if G["go"] else "NOGO"), json.dumps(G, ensure_ascii=False), flush=True)
if G["go"]: open("$P/tmp/s3a_go", "w").write(json.dumps(G))
EOF
if [ -s $P/tmp/s3a_go ]; then
  DL=$(date -d '2026-12-01 09:20' +%s); echo "S3A_START $(date) 마감 $(date -d @$DL)"
  conda activate sam3; cd $P/sam3_repo; python $AFF_CODE/grpo_pipeline/s3a_run.py --server http://127.0.0.1:$PORT/v1 --model $M --deadline $DL --worker a6s_$J > $P/logs/s3a_a6s_$J.log 2>&1
  echo "S3A_A6S_END rc=$? $(date) $(grep -c '^S3A a6s' $P/logs/s3a_a6s_$J.log) 항목"; kill $SP
  while [ $(date +%s) -lt $(( DL + 300 )) ] && ls $P/tmp/s3a_a6_running >/dev/null 2>&1; do sleep 30; done  # A6000 쪽이 맡은 항목을 끝낼 때까지 (최대 마감 + 5 분)
  conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; T46_SCORE_OK=1 python grpo_pipeline/tfz49_s3a_score.py 2>&1 | cut -c1-3000; echo "S3A_SCORE rc=${PIPESTATUS[0]} $(date)"
else kill $SP; fi
echo "S3Q3_END $(date)"
