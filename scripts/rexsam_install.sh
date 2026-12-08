#!/bin/bash
#SBATCH --job-name=rexsam_inst
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §22 환경: 새 conda env rexsam. A4-Agent README (@cb83d39) 설치 순서 그대로 + 모델 받기. GPU 시험은 tfs_gpu 첫 잡에서.
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"; source ${CONDA_SH:?CONDA_SH}
df -h /home /tmp $P 2>/dev/null | cat  # 495954: 계산 노드 홈이 가득 차 conda 실패 → HOME · 캐시를 $P 아래로
mkdir -p $P/tmp_build $P/pip_cache $P/job_home $P/xdg_cache; export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp_build PIP_CACHE_DIR=$P/pip_cache HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1
conda env list | grep -q "^rexsam " || conda create -y -n rexsam python=3.11 >/dev/null; conda activate rexsam || { echo "ENV_FAIL"; exit 1; }; which python; python -V
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 && echo "STEP torch ok"
pip install -q https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl && echo "STEP flash-attn ok"
pip install -q transformers==4.57.3 accelerate==1.10.1 qwen_vl_utils==0.0.14 numpy==1.26.4 Pillow==10.4.0 huggingface_hub && echo "STEP libs ok"
pip install -q --no-deps "https://github.com/IDEA-Research/Rex-Omni/archive/6508981.zip" && echo "STEP rex_omni ok"
SAM2_BUILD_CUDA=0 pip install -q --no-build-isolation "https://github.com/facebookresearch/sam2/archive/2b90b9f.zip" && echo "STEP sam2 ok"
pip list 2>/dev/null | grep -iE "^(torch|torchvision|transformers|accelerate|flash.attn|qwen.vl.utils|numpy|pillow|rex.omni|sam.?2|huggingface.hub|hydra.core) "
python - <<'PY'
import os
from huggingface_hub import snapshot_download
for rid in ("IDEA-Research/Rex-Omni", "facebook/sam2.1-hiera-large"):
    d = snapshot_download(rid, max_workers=1); print("MODEL", rid, "snapshot", os.path.basename(d), sorted(os.listdir(d))[:12], flush=True)
PY
python -c "import rex_omni, sam2; from sam2.sam2_image_predictor import SAM2ImagePredictor; from rex_omni import RexOmniWrapper; print('IMPORT ok')" 2>&1 | tail -2
python -c "import flash_attn; print('flash_attn', flash_attn.__version__)" 2>&1 | tail -1
echo "REXSAM_INSTALL_DONE end=$(date)"
