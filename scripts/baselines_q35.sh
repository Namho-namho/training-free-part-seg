#!/bin/bash
#SBATCH --job-name=bl_q35
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# 기준선 MLLM 통일: Qwen3.5 명사구(sam3_cascade rewrite p3[0]) 로 C1 SAM3 단독, C2 GDINO→SAM, C5 VLPart — c232 + t600
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; O=$P/out/baselines232; R=$P/out/sam3_cascade; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"; source ${CONDA_SH:?CONDA_SH}; export OMP_NUM_THREADS=8 HF_HOME=$P/hf_cache; cd $P/local_pipeline
conda activate sam3; for S in c232 t600; do python $AFF_CODE/grpo_pipeline/sam3_alone.py --set $S --phrases $R/rewrite_$S.json --out $O/sam3_alone_q35_$S.json || echo "C1_FAIL $S"; done
conda activate qwen35; for S in c232 t600; do python $AFF_CODE/grpo_pipeline/gdino_sam.py --set $S --phrases $R/rewrite_$S.json --out $O/gdino_sam_q35_$S.json || echo "C2_FAIL $S"; done
conda activate vlpart; export CUDA_HOME=/usr/local/cuda-12.3; cd $P/VLPart; for S in c232 t600; do python $AFF_CODE/grpo_pipeline/vlpart_infer.py --set $S --phrases $R/rewrite_$S.json --out $O/vlpart_q35_$S.json || echo "C5_FAIL $S"; done
echo "BLQ35_DONE end=$(date)"
