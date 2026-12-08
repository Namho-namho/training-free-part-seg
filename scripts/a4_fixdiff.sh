#!/bin/bash
#SBATCH --job-name=a4_fixdiff
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
# §30.4-1: a4agent env 에서 torch 2.5.1 · huggingface_hub 0.36.2 와 맞고 QwenImageEditPlusPipeline 이 있는 diffusers 릴리스 찾기 (--no-deps). 장면 생성은 쓰지 않음 (agent.py:9 import 만).
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; R=$P/ext/A4-Agent; source ${CONDA_SH:?CONDA_SH}; conda activate a4agent
export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp_build PIP_CACHE_DIR=$P/pip_cache PYTHONNOUSERSITE=1
pip index versions diffusers 2>/dev/null | head -3 | cut -c1-400
for v in 0.36.0 0.35.2 0.35.1 0.37.0 0.37.1; do
  pip install -q --no-deps diffusers==$v 2>&1 | tail -1; echo "TRY $v: $(python -c 'import diffusers; from diffusers import QwenImageEditPlusPipeline; print("OK", diffusers.__version__)' 2>&1 | tail -1)"
  python -c 'from diffusers import QwenImageEditPlusPipeline' 2>/dev/null && { echo "PICK $v"; break; }
done
cd $R && python -c "
import sys; sys.path.insert(0, '.')
import diffusers, rex_omni, sam2, fastapi, dotenv
from diffusers import QwenImageEditPlusPipeline
from sam2.sam2_image_predictor import SAM2ImagePredictor; from rex_omni import RexOmniWrapper
from dataset.threedoi_reader import ThreeDOIReasoningDataset
d = ThreeDOIReasoningDataset(base_dir='$P/a4/3doi_smoke', split='val'); s = d[0]; print('READER ok', len(d), s['image'].size, s['mask'].shape, s['question'][:60])
d2 = ThreeDOIReasoningDataset(base_dir='$P/a4/3doi', split='val'); print('READER full', len(d2), 'diffusers', diffusers.__version__)
" 2>&1 | grep -E "READER|Error|error" | head
pip list 2>/dev/null | grep -iE "^(torch|transformers|diffusers|huggingface.hub) "
echo "A4_FIXDIFF_DONE"
