#!/bin/bash
#SBATCH --job-name=a4_repro
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §30.4-1: A4-Agent 원문 설정 재현 (Qwen2.5-VL-7B Thinker, 장면 생성 없음, 3DOI test 1,012). 공식 코드 cb83d39 그대로 (바꾼 곳 = baseline_changes.md). 사용자 허락: 베이스라인 재현이라 3DOI test 사용.
# 제출: sbatch <노드> a4_repro.sh  (A6000 k1 · k2 만)
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; R=$P/ext/A4-Agent; D=$P/a4; G=$AFF_CODE/grpo_pipeline; J=$SLURM_JOB_ID; echo "host=$(hostname) job=$J start=$(date)"; source ${CONDA_SH:?CONDA_SH}; conda activate a4agent
export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1  # HF_HUB_OFFLINE 은 쓰지 않음: transformers 4.57.3 토크나이저가 model_info 를 불러 오프라인이면 서버가 죽음 (잡 500404)
pip install -q --no-deps diffusers==0.36.0 && pip install -q httpx; python -c "from diffusers import QwenImageEditPlusPipeline; import diffusers, rex_omni, sam2; print('IMPORT ok diffusers', diffusers.__version__)" || { echo IMPORT_FAIL; exit 1; }
cd $R; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "REPO $(git rev-parse --short HEAD) dirty=$(git status --porcelain | grep -v '^?? data$' | wc -l)"
python inference/qwen_2_5vl_server.py > $P/logs/a4_server_$J.log 2>&1 & SP=$!
UP=0; for i in $(seq 1 90); do curl -s -o /dev/null localhost:8004/docs && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 10; done
[ $UP -eq 1 ] || { echo "SERVER_FAIL after ~$((i * 10)) s"; tail -5 $P/logs/a4_server_$J.log; exit 1; }; echo "SERVER ready after ~$((i * 10)) s"
run() {  # 공식 agent.py 그대로. 예외로 멈추면 그 표본을 실패 (빈 마스크) 로 적고 --resume 으로 이어감.
  for t in $(seq 1 250); do
    L=$P/logs/a4_agent_${J}_$2_$t.log; python inference/agent.py --dataset-type 3DOI --dataset-path $1 --model-name qwen2.5-vl-7b --resume > $L 2>&1; rc=$?
    echo "RUN $2 try $t rc=$rc $(date +%T) masks=$(ls output/3DOI/qwen2.5-vl-7b/*/mask.png 2>/dev/null | wc -l)"
    [ $rc -eq 0 ] && break; grep -E "Error|Traceback" $L | tail -3
    curl -s -o /dev/null localhost:8004/docs || { echo "SERVER_DOWN (실패 표시 안 함)"; exit 1; }; grep -q "ConnectionError" $L && { echo "CONN_ERR (실패 표시 안 함)"; exit 1; }
    python $G/a4_mark_fail.py output/3DOI/qwen2.5-vl-7b $L | tail -2
  done; }
T0=$(date +%s); run $D/3doi_smoke smoke; T1=$(date +%s); echo "SMOKE_SEC $((T1 - T0))"
python $G/a4_eval.py $R qwen2.5-vl-7b smoke --only-present
run $D/3doi full; T2=$(date +%s); echo "FULL_SEC $((T2 - T1))"
python $G/a4_eval.py $R qwen2.5-vl-7b full
grep -c "Request processed" $P/logs/a4_server_$J.log; grep "Request processed" $P/logs/a4_server_$J.log | awk '{s+=$4; n++} END {if (n) print "THINKER_MEAN_SEC", s/n, n}'
kill $SP; echo "A4_REPRO_END $(date)"
