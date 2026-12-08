#!/bin/bash
#SBATCH --job-name=tfz_p1
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo §28.A P1b (P1a = qwen35 v1 이름 · 점 · 이름 5 번 뽑기 · 부위 나열 뒤): SAM3 덤프 · 뽑기 이름 SAM3 → 부위 SAM3 → axes 4 단계 (XE) → 조각 (SAM 자동 분할 · Semantic-SAM). 정답 미사용. 3DOI 미사용.
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; E=${AFF_CODE:?AFF_CODE}; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"; source ${CONDA_SH:?CONDA_SH}
export TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch OMP_NUM_THREADS=8 SAM_CKPT=$P/models/sam/sam_vit_h_4b8939.pth SEMSAM_REPO=$P/ext/Semantic-SAM SEMSAM_CKPT=$P/ext/ckpt/swinl_only_sam_many2many.pth
export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache
F="Traceback|Error|error|DONE|s/장|dump [0-9]|TFZ_"
cd $E; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
TAG=${TFZ_TAG:-tfz}; export TFZ_TAG=$TAG; S=$P/out/$TAG/${TAG}ragnet_samples.json  # §30.9 TFZ_TAG
conda activate sam3; python grpo_pipeline/bench_gpu.py --stage dump --samples $S 2>&1 | grep -E "$F" | tail -5
python grpo_pipeline/tfz_parts.py sam3 2>&1 | grep -E "$F" | tail -5
conda activate ipeval; python grpo_pipeline/tfz_pool.py items 2>&1 | grep -E "$F" | tail -5
export AXES_XE=1 AXES_ITEMS=$P/out/$TAG/items.json AXES_KEYS=$P/out/$TAG/keys.json AXES_OUT=$P/out/$TAG/axes
conda activate sam3; python grpo_pipeline/axes_ex.py 2>&1 | grep -E "$F" | tail -4; python grpo_pipeline/axes_zoom.py --model sam3 2>&1 | grep -E "$F" | tail -4
conda activate semsam; python grpo_pipeline/axes_ss.py 2>&1 | grep -E "$F" | tail -4; python grpo_pipeline/tfz_ss.py 2>&1 | grep -E "$F" | tail -4
conda activate ipeval; python grpo_pipeline/axes_gran.py 2>&1 | grep -E "$F" | tail -4; python grpo_pipeline/tfz_parts.py pieces 2>&1 | grep -E "$F" | tail -4
echo "dump $(ls $P/out/bench/${TAG}ragnet/dump | wc -l) samp $(ls $P/out/$TAG/samp | wc -l) parts $(ls $P/out/$TAG/parts | wc -l) pieces $(ls $P/out/$TAG/pieces | wc -l) ss_obj $(ls $P/out/$TAG/pieces_ss | wc -l)"; for d in ex zoom/sam3 ss gran; do echo "$d $(ls $P/out/$TAG/axes/$d | wc -l)"; done
echo "TFZ_P1B_END $(date)"
