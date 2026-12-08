#!/bin/bash
#SBATCH --job-name=s3q
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §33: SAM3 Agent (공식 sam3/agent, $AFF_CODE/grpo_pipeline/sam3_agent_run.py 그대로) + Qwen3.5-27B 스모크 — 3DOI 새 확인용 앞 20 장 (A4 스모크와 같은 20 장). 돌아가는지 · 사진당 초만 봄.
# 서버 = a4q.sh 와 같은 vLLM 설정 (bitsandbytes NF4, 생각 끔 틀) + SAM3 Agent 가 쓰는 것: 로컬 사진 경로 허용, 긴 문맥 (예전 Qwen3-VL 실행과 같은 40,960), 한 요청 사진 8 장까지. SAM3 모델이 같은 GPU 를 쓰므로 0.6.
# 시간 나누기 (사용자 2026-11-26, §36.9): 실행기 = s3q_run.py (sam3_agent_run.py 와 같고 LLM · SAM3 호출 시간 재기만 더함) → a4time.py --s3q 가 사진당 LLM · SAM3 · 그 밖 초 + 서버 토큰 · 동시 요청 수.
# 제출: 디스패처 (sw_run.sh 감싸개, <노드>)
set -uo pipefail
# §41-4 (사용자 2026-11-28): A5000 에서도 돌아가는지 확인 — GPU 메모리 < 30 GB 이면 출력 폴더 out/s3q_a5 · vLLM 메모리 비율 0.80 (27B NF4 무게가 0.6 × 24 GB 에 안 들어감) · 문맥 40,960 이 안 되면 16,384 로 한 번 더 (내 선택, A6000 설정은 그대로).
GM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); if [ "$GM" -lt 30000 ]; then GT=a5; UT=0.80; MLS="40960 16384"; else GT=; UT=0.6; MLS=40960; fi
P=${AFF_ROOT:?AFF_ROOT}; D=$P/a4; O=$P/out/s3q${GT:+_$GT}; J=$SLURM_JOB_ID; M=gpt-qwen3.5-27b; PORT=$((19000 + J % 1000)); mkdir -p $O; echo "host=$(hostname) job=$J start=$(date) port=$PORT"
source ${CONDA_SH:?CONDA_SH}; export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1
timeout -s KILL 15 stat $DATA_ROOT/ragnet/bundle/images >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
conda activate ipeval; python -c "
import json; V = json.load(open('$P/out/tfx/bundles/ragnet2_val.json'))[:20]
json.dump([dict(id=s['id'], image=s['image'], trps=s['trps'], mask=s['gt']) for s in V], open('$O/samples20.json', 'w'), indent=0); print('S3Q 표본', len(V))"
conda activate $P/miniconda3/envs/vllmq35; T0=$(date +%s)
echo "GPU $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) · vLLM 비율 $UT · 문맥 후보 $MLS · 출력 $O"
for ML in $MLS; do
PYTHONPATH=$D/tf518 vllm serve $P/models/Qwen3.5-27B --served-model-name $M --quantization bitsandbytes --chat-template $D/qwen35_nothink.jinja --max-model-len $ML --max-num-seqs 4 \
  --gpu-memory-utilization $UT --limit-mm-per-prompt '{"image": 8, "video": 0}' --allowed-local-media-path / --host 127.0.0.1 --port $PORT > $O/vllm_${J}_$ML.log 2>&1 & SP=$!
UP=0; for i in $(seq 1 160); do curl -s -o /dev/null 127.0.0.1:$PORT/v1/models && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 15; done
[ $UP -eq 1 ] && break; echo "VLLM_FAIL 문맥 $ML"; grep -iE "error|exception" $O/vllm_${J}_$ML.log | tail -6 | cut -c1-300; kill $SP 2>/dev/null; sleep 20
done
[ $UP -eq 1 ] || { echo "VLLM_FAIL_ALL"; exit 1; }; echo "VLLM 문맥 $ML"; ln -sf vllm_${J}_$ML.log $O/vllm_$J.log
echo "VLLM ready after $(( $(date +%s) - T0 )) s"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
conda activate sam3; cd $P/sam3_repo; T1=$(date +%s)
python $AFF_CODE/grpo_pipeline/s3q_run.py --samples $O/samples20.json --n 20 --out $O --model $M --server http://127.0.0.1:$PORT/v1 > $O/agent_$J.log 2>&1; echo "AGENT rc=$? $(( $(date +%s) - T1 )) s"
grep -E "Traceback|Error" $O/agent_$J.log | tail -5 | cut -c1-300
conda activate ipeval; python -c "
import json, collections, numpy as np; S = json.load(open('$O/summary.json')); xs = list(S.values())
print('S3Q 결과 (상태 · 초만)', len(xs), '/ 20', dict(collections.Counter(r['status'] for r in xs)), '사진당 초 평균', round(float(np.mean([r['sec'] for r in xs])), 1) if xs else None,
      '중앙', round(float(np.median([r['sec'] for r in xs])), 1) if xs else None, 'LLM 호출 평균', round(float(np.mean([r.get('llm_calls', 0) for r in xs])), 1) if xs else None)"
cd ${AFF_CODE:?AFF_CODE}; python grpo_pipeline/a4time.py --s3q $O $J 2>&1 | grep -E "S3QTIME|Traceback|Error" | cut -c1-1500
kill $SP; echo "S3Q_END $(date)"
