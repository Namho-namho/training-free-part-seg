#!/bin/bash
#SBATCH --job-name=a4_setup
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §30.4-1 A4-Agent 원문 재현 준비 (CPU 1): 저장소 cb83d39, 새 env a4agent (= rexsam 복제 + A4 requirements 중 빠진 것), Qwen2.5-VL-7B-Instruct 받기, 3DOI pkl 풀기.
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; R=$P/ext/A4-Agent; D=$P/a4; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"; source ${CONDA_SH:?CONDA_SH}
mkdir -p $P/tmp_build $P/pip_cache $P/job_home $P/xdg_cache $D/3doi $D/3doi_smoke; export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp_build PIP_CACHE_DIR=$P/pip_cache HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1
if [ ! -d $R/.git ]; then git clone -q https://github.com/EnVision-Research/A4-Agent.git $R && (cd $R && git checkout -q cb83d39); fi; (cd $R && echo "REPO $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)")
conda env list | grep -q "^a4agent " || conda create -y -q -n a4agent --clone rexsam >/dev/null; conda activate a4agent || { echo ENV_FAIL; exit 1; }; which python
pip install -q fastapi uvicorn python-multipart python-dotenv "openai>=1.0.0" requests scipy tqdm matplotlib==3.10.6 && echo "STEP libs ok"
for v in 0.36.0 0.37.0 0.37.1 0.38.0; do pip install -q --no-deps diffusers==$v 2>/dev/null && python -c "from diffusers import QwenImageEditPlusPipeline" 2>/dev/null && { echo "STEP diffusers $v ok"; break; }; done
python -c "from diffusers import QwenImageEditPlusPipeline" 2>/dev/null || { pip install -q --no-deps "git+https://github.com/huggingface/diffusers" && python -c "from diffusers import QwenImageEditPlusPipeline" && echo "STEP diffusers git ok"; }
pip list 2>/dev/null | grep -iE "^(torch|torchvision|transformers|accelerate|flash.attn|qwen.vl.utils|numpy|pillow|rex.omni|sam.?2|huggingface.hub|diffusers|fastapi|openai|python-dotenv|matplotlib) "
python - <<'PY'
import os, pickle, zipfile, collections
from huggingface_hub import snapshot_download
d = snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct", max_workers=1); print("MODEL Qwen2.5-VL-7B-Instruct snapshot", os.path.basename(d), flush=True)
Z = zipfile.ZipFile(os.environ["DATA_ROOT"] + f"/ragnet/data.zip"); raw = Z.read("data/3doi_easy_reasoning_val.pkl"); open(os.environ["AFF_ROOT"] + f"/a4/3doi/3doi_easy_reasoning_val.pkl", "wb").write(raw)
L = pickle.loads(raw); ok = [x for x in L if "EK_frame_0000040462.jpg" not in x["frame_path"]]
pickle.dump(ok[:20], open(os.environ["AFF_ROOT"] + f"/a4/3doi_smoke/3doi_easy_reasoning_val.pkl", "wb"))
bn = collections.Counter(os.path.basename(x["frame_path"]).split(".")[0] for x in ok)
print("PKL n", len(L), "after_broken", len(ok), "unique_basenames", len(bn), "dup_basenames", sum(1 for c in bn.values() if c > 1), "dup_rows", sum(c for c in bn.values() if c > 1), flush=True)
print("PKL example", {k: L[0][k] for k in ("frame_path", "mask_path", "task_object_class")}, flush=True)
PY
[ -e $R/data ] || ln -s $DATA_ROOT/ragnet/3doi_val/data $R/data; ls -la $R/data; ls $R/data/3doi | head
cd $R && python -c "
import sys; sys.path.insert(0, '.')
import diffusers, rex_omni, sam2, fastapi, dotenv
from sam2.sam2_image_predictor import SAM2ImagePredictor; from rex_omni import RexOmniWrapper
from dataset.threedoi_reader import ThreeDOIReasoningDataset
d = ThreeDOIReasoningDataset(base_dir='$D/3doi_smoke', split='val'); s = d[0]; print('READER ok', len(d), s['image'].size, s['mask'].shape, s['question'][:60])
d2 = ThreeDOIReasoningDataset(base_dir='$D/3doi', split='val'); print('READER full', len(d2))
" 2>&1 | grep -E "READER|Error|error" | head
echo "A4_SETUP_DONE end=$(date)"
