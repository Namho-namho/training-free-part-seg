#!/bin/bash
#SBATCH --job-name=vllmq35_setup
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §30.3 · §30.18-5: Qwen3.5-27B 를 OpenAI 호환으로 띄울 새 env vllmq35 (vLLM ≥ 0.17 — Qwen3.5 지원, 0.17–0.19 는 CUDA 12.x 바퀴). 기존 env (vllm 0.11.2 등) 는 건드리지 않음.
# 이어서 A4 입력 준비 (a4q_prep.py, env ipeval). GPU 없음 (CPU 1).
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; E=$P/miniconda3/envs/vllmq35; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"; source ${CONDA_SH:?CONDA_SH}
export TMPDIR=$P/tmp PIP_CACHE_DIR=$P/pip_cache HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache PYTHONNOUSERSITE=1
if [ -d $E ]; then echo "ENV_EXISTS (다시 만들지 않음)"; else conda create -y -p $E python=3.12 >/dev/null && echo "env created"; fi
conda activate $E
pip install -q "vllm>=0.17,<0.20" "bitsandbytes==0.50.2" 2>&1 | grep -vE "^\s*$" | tail -8
python -c "import vllm, torch, bitsandbytes, transformers; print('VLLM_OK vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'bnb', bitsandbytes.__version__, 'transformers', transformers.__version__)" || echo VLLM_IMPORT_FAIL
pip freeze > $P/logs/vllmq35_freeze_$SLURM_JOB_ID.txt
conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; python grpo_pipeline/a4q_prep.py
echo "SETUP_END $(date)"
