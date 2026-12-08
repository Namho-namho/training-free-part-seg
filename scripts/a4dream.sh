#!/bin/bash
#SBATCH --job-name=a4dream
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=88G
#SBATCH --time=01:45:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §40.1-d (사용자 2026-11-27 "Rex · 충실도 점검 후속" 1d): A4 공식 Dreamer 스모크 — 3DOI 개발용 (ragnet2_val) 10 장, A6000 한 장.
# 모델 = 공식 코드 그대로 (Qwen/Qwen-Image-Edit-2509, bf16, 30 걸음 · true_cfg 4 · seed 0). 내려받기는 $NAS_ROOT/hf_dream 에만 → $P/hf_cache/hub 에 링크 (공식 코드가 저장소 이름으로 부름).
# Thinker = a4q.sh 와 같은 vLLM (Qwen3.5-27B NF4 · 생각 끔 · 0.55). 그림 저장 한 문장만 막은 사본 (a4t.sh 와 같음) + --use-dreamer.
# 10 장 = np.random.default_rng(40).choice(200, 10) (묶음 순서, 점수 안 봄).
# 순서: (1) 공식 그대로 (device_map="balanced") 한 번, 12 분 상한 → (2) 안 되면 올리는 자리만 바꾼 사본 (from_pretrained 뒤 enable_sequential_cpu_offload, 모델 · dtype · 걸음 · seed 같음).
# 상한: 내려받기 포함 잡 시작부터 90 분 → 넘기면 멈추고 그때까지 결과로 보고 (DREAM_TIMEOUT).
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; R=$P/ext/A4-Agent; D=$P/a4; G=$AFF_CODE/grpo_pipeline; J=$SLURM_JOB_ID; M=gpt-qwen3.5-27b-dream; PORT=$((18000 + J % 1000))
T00=$(date +%s); DLN=$((T00 + 5400)); left() { echo $(( DLN - $(date +%s) )); }
NH=$NAS_ROOT/hf_dream; REPO=models--Qwen--Qwen-Image-Edit-2509; OUTD=$R/output/3DOI/$M
echo "host=$(hostname) job=$J start=$(date) port=$PORT"
source ${CONDA_SH:?CONDA_SH}
export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1 TRITON_CACHE_DIR=$P/tmp/triton_cache
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
timeout -s KILL 15 stat $DATA_ROOT/ragnet/bundle/images >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
# 메모리 기록 (10 s): 시각, GPU MiB, GPU %, 내 프로세스 RSS 합 MiB
( while true; do echo "$(date +%s),$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' '),$(ps -u $(id -un) -o rss= | awk '{s+=$1} END {print int(s/1024)}')"; sleep 10; done ) > $P/logs/a4dream_mem_$J.csv 2>/dev/null & MP=$!
ph() { echo "$1 $(date +%s)" >> $P/logs/a4dream_phase_$J.txt; }; ph start
fin() { ph end; kill $MP 2>/dev/null; [ -n "${SP:-}" ] && kill $SP 2>/dev/null; conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; python $G/a4dream_sum.py $J $M "$1" "$T00" || true; echo "A4DREAM_END $1 $(date) 총 $(( $(date +%s) - T00 )) s"; exit 0; }
# ---------- 1. 내려받기 ($DATA_ROOT 만) ----------
mkdir -p $NH/hub || { echo "NAS2_MKDIR_FAIL"; fin mkdir_fail; }
df -h $NH | tail -1
conda activate a4agent; T1=$(date +%s); ph download
timeout -s TERM 2700 python -c "
from huggingface_hub import snapshot_download as s
p = s('Qwen/Qwen-Image-Edit-2509', cache_dir='$NH/hub', max_workers=8); print('DL_PATH', p)" > $P/logs/a4dream_dl_$J.log 2>&1; rc=$?
echo "DL rc=$rc $(( $(date +%s) - T1 )) s 크기 $(du -sh $NH/hub/$REPO 2>/dev/null | cut -f1) $(grep DL_PATH $P/logs/a4dream_dl_$J.log)"
[ $rc -eq 0 ] || { tail -5 $P/logs/a4dream_dl_$J.log | cut -c1-300; fin dl_fail; }
if [ -e $P/hf_cache/hub/$REPO ] && [ ! -L $P/hf_cache/hub/$REPO ]; then echo "LINK_FAIL /data 쪽에 진짜 폴더가 있음"; fin link_fail; fi
ln -sfn $NH/hub/$REPO $P/hf_cache/hub/$REPO; echo "LINK $(readlink $P/hf_cache/hub/$REPO)"
# ---------- 2. 입력 10 장 ----------
conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}
python - <<'EOF' || fin prep_fail
import json, os, pickle, numpy as np
P = os.environ["AFF_ROOT"]; VAL = json.load(open(f"{P}/out/tfx/bundles/ragnet2_val.json")); assert len(VAL) == 200
idx = sorted(np.random.default_rng(40).choice(len(VAL), 10, replace=False).tolist())
rows = [dict(frame_path=VAL[i]["image"], mask_path=VAL[i]["gt"], task_object_class=VAL[i]["object"], question=VAL[i]["trps"], answer=VAL[i].get("answer", "")) for i in idx]
os.makedirs(f"{P}/a4/dream10", exist_ok=True); pickle.dump(rows, open(f"{P}/a4/dream10/3doi_easy_reasoning_val.pkl", "wb")); print("DREAM10", [VAL[i]["id"] for i in idx], flush=True)
EOF
# ---------- 3. Thinker 서버 (a4q.sh 와 같음) ----------
conda activate $P/miniconda3/envs/vllmq35; T2=$(date +%s); ph vllm
PYTHONPATH=$D/tf518 vllm serve $P/models/Qwen3.5-27B --served-model-name $M --quantization bitsandbytes --chat-template $D/qwen35_nothink.jinja --max-model-len 16384 --max-num-seqs 4 \
  --gpu-memory-utilization 0.55 --limit-mm-per-prompt '{"image": 2, "video": 0}' --host 127.0.0.1 --port $PORT > $P/logs/a4dream_vllm_$J.log 2>&1 & SP=$!
UP=0; for i in $(seq 1 160); do curl -s -o /dev/null 127.0.0.1:$PORT/v1/models && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 15; done
[ $UP -eq 1 ] || { echo "VLLM_FAIL after ~$((i * 15)) s"; grep -iE "error|exception" $P/logs/a4dream_vllm_$J.log | tail -10; fin vllm_fail; }
echo "VLLM ready after $(( $(date +%s) - T2 )) s · GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
curl -s 127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\": \"$M\", \"messages\": [{\"role\": \"user\", \"content\": \"Reply with one word: hello\"}], \"max_tokens\": 64, \"temperature\": 0}" > $P/logs/a4dream_hello_$J.json
grep -q "think>" $P/logs/a4dream_hello_$J.json && { echo "THINK_NOT_OFF"; fin think_on; }
# ---------- 4. 사본 두 개 ----------
conda activate a4agent; cd $R; echo "REPO $(git rev-parse --short HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) agent.py sha256 $(sha256sum inference/agent.py | cut -c1-16)"
AG=inference/agent_nofig_dream.py; AO=inference/agent_nofig_dream_seqoff.py; sed '132,134s/^/#/' inference/agent.py > $AG
ND=$(diff inference/agent.py $AG | grep -c "^>"); [ "$ND" = 3 ] || { echo "NOFIG_FAIL $ND"; fin nofig_fail; }
python - "$AG" "$AO" <<'EOF' || fin copy_fail
import sys
a, o = sys.argv[1:3]; s = open(a).read()
old = 'QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2509", torch_dtype=torch.bfloat16, device_map="balanced")'
new = 'QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2509", torch_dtype=torch.bfloat16); edit_pipeline.enable_sequential_cpu_offload()'
assert s.count(old) == 1, s.count(old); open(o, "w").write(s.replace(old, new)); print("SEQOFF 사본: 바꾼 곳 1 (올리는 자리만)")
EOF
diff $AG $AO | head -4 | cut -c1-220
mkdir -p $OUTD  # HF_HUB_OFFLINE 안 씀 (baseline_changes: 잡 500404 에서 transformers 4.57.3 토크나이저 적재를 깨뜨림)
cnt() { echo "edited $(ls $OUTD/*/edited_image.png 2>/dev/null | wc -l) masks $(ls $OUTD/*/mask.png 2>/dev/null | wc -l) failed $(ls $OUTD/*/FAILED.txt 2>/dev/null | wc -l)"; }
# ---------- 5. 공식 그대로 (12 분 상한) ----------
T3=$(date +%s); L=$P/logs/a4dream_agent_${J}_official.log; CAP=$(( 720 < $(left) ? 720 : $(left) ))
echo "OFFICIAL_START $(date +%T) 상한 $CAP s"; ph official
timeout -s TERM $CAP python $AG --dataset-type 3DOI --dataset-path $D/dream10 --model-name $M --api-url http://127.0.0.1:$PORT/v1 --api-key EMPTY --resume --use-dreamer > $L 2>&1; rc=$?
echo "OFFICIAL rc=$rc $(( $(date +%s) - T3 )) s · $(cnt)"; grep -E "Error|error:|Traceback|out of memory|CUDA|device" $L | grep -v Warning | tail -6 | cut -c1-300
MODE=official
if [ $rc -ne 0 ] && [ "$(ls $OUTD/*/edited_image.png 2>/dev/null | wc -l)" = 0 ]; then
  MODE=seqoff; echo "OFFICIAL_NOT_RUNNING → 올리는 자리만 바꾼 사본 (enable_sequential_cpu_offload)"
  # 공식 시도에서 마스크 없이 남은 폴더는 --resume 이 (mask.png 없음) 처음부터 다시 함
  AGX=$AO; ph seqoff
else AGX=$AG; fi
# ---------- 6. 나머지 (마감까지) ----------
for t in 1 2 3 4 5 6; do
  [ $(left) -gt 300 ] || break; [ "$(ls $OUTD/*/mask.png 2>/dev/null | wc -l)" -ge 10 ] && break
  T4=$(date +%s); L=$P/logs/a4dream_agent_${J}_${MODE}_$t.log
  timeout -s TERM $(( $(left) - 240 )) python $AGX --dataset-type 3DOI --dataset-path $D/dream10 --model-name $M --api-url http://127.0.0.1:$PORT/v1 --api-key EMPTY --resume --use-dreamer > $L 2>&1; rc=$?
  echo "RUN $MODE try $t rc=$rc $(( $(date +%s) - T4 )) s · $(cnt)"; [ $rc -eq 0 ] && break
  [ $rc -eq 124 ] && { echo "DREAM_TIMEOUT 90 분 마감"; break; }
  grep -E "Error|Traceback|out of memory" $L | tail -3 | cut -c1-300
  curl -s -o /dev/null 127.0.0.1:$PORT/v1/models || { echo "SERVER_DOWN"; break; }
  conda activate ipeval; python $G/a4_mark_fail.py $OUTD $L | tail -1; conda activate a4agent
done
grep -c "POST /v1/chat/completions" $P/logs/a4dream_vllm_$J.log
fin $MODE
