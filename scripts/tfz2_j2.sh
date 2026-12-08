#!/bin/bash
#SBATCH --job-name=tfz2_j2
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=09:00:00
#SBATCH --output=logs/%x_%j.out
# §30.9 v1 · J2 본 실행 (새 묶음): §28.B J2 설정 그대로 + A1′ (J2 표 = 이름 묶음 안 다른 자리 따로, 보기 수 = k_choice.json). 확인용 0 → 회차 1 → 확인용 1 → … → 확인용 3.
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"; source ${CONDA_SH:?CONDA_SH}
export TFZ_TAG=tfz2 TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch OMP_NUM_THREADS=8; cd ${AFF_CODE:?AFF_CODE}; nvidia-smi --query-gpu=name --format=csv,noheader
K=$($P/miniconda3/envs/ipeval/bin/python -c "import json; print(json.load(open('$P/out/tfz2/k_choice.json'))['choice'])"); echo "TBV $K"; conda activate qwen35
G="TFZ_|Traceback|Error"; A="--cond J2 --tag tfz2 --tbv $K"
python grpo_pipeline/tfz_gpu.py val --it 0 $A 2>&1 | grep --line-buffered -E "$G"
for it in 1 2 3; do python grpo_pipeline/tfz_gpu.py round --it $it $A 2>&1 | grep --line-buffered -E "$G"; python grpo_pipeline/tfz_gpu.py val --it $it $A 2>&1 | grep --line-buffered -E "$G"; done
echo "TFZ2_J2_END $(date)"
