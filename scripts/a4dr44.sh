#!/bin/bash
#SBATCH --job-name=a4dr44
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=88G
#SBATCH --time=01:40:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §44.1 (사용자 2026-11-30 "최종 보고서용 보강" 1): A4 Dreamer 편집 단계만 따로 잼 — 편집 모델만 GPU 에 (컴포넌트 단위 오프로드), 상한 90 분.
# 입력 = 지난 스모크 (505165) 의 dream10 가운데 dreamer.txt 가 있는 3 장 (편집 그림이 있는 2 장은 같은 글 · 같은 시드로 다시 만들어 화소 차).
#   사진 = dream10 pkl 의 frame_path (원본; 지난 출력의 original_image.png 는 그 사본). 글 = 지난 출력 dreamer.txt 그대로.
# 출력 = $NAS_ROOT/a4dream44/<잡>/<장>/edited_image.png · $P/out/a4/dream44_<잡>.json. Thinker · vLLM 은 이 잡에 없음 (A5000 에서 맞는지 · 장당 시간만).
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; R=$P/ext/A4-Agent; G=$AFF_CODE/grpo_pipeline; J=$SLURM_JOB_ID; T00=$(date +%s); DLN=$((T00 + 5400 - 300))
OLD=$R/output/3DOI/gpt-qwen3.5-27b-dream; NO=$NAS_ROOT/a4dream44/$J
echo "host=$(hostname) job=$J start=$(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
source ${CONDA_SH:?CONDA_SH}
export HOME=$P/job_home XDG_CACHE_HOME=$P/xdg_cache TMPDIR=$P/tmp HF_HOME=$P/hf_cache PYTHONNOUSERSITE=1 TRITON_CACHE_DIR=$P/tmp/triton_cache OMP_NUM_THREADS=8
timeout -s KILL 15 stat $NAS_ROOT/hf_dream/hub >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
echo "LINK $(readlink $P/hf_cache/hub/models--Qwen--Qwen-Image-Edit-2509)"
mkdir -p $NO || { echo "NAS2_MKDIR_FAIL"; exit 1; }
( while true; do echo "$(date +%s),$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' '),$(ps -u $(id -un) -o rss= | awk '{s+=$1} END {print int(s/1024)}')"; sleep 10; done ) > $P/logs/a4dr44_mem_$J.csv 2>/dev/null & MP=$!
conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}
python - "$OLD" "$NO/items.json" <<'EOF' || { kill $MP; exit 1; }
import json, os, pickle, sys
old, out = sys.argv[1:3]; P = os.environ["AFF_ROOT"]
rows = pickle.load(open(f"{P}/a4/dream10/3doi_easy_reasoning_val.pkl", "rb")); it = []
for r in rows:
    nm = os.path.basename(r["frame_path"]).split(".")[0]; t = os.path.join(old, nm, "dreamer.txt")
    if os.path.exists(t): it.append(dict(name=nm, image=r["frame_path"], text=open(t).read(), ref_edit=os.path.exists(os.path.join(old, nm, "edited_image.png"))))
it.sort(key=lambda x: not x["ref_edit"])  # 지난 편집 그림이 있는 장 먼저
json.dump(it, open(out, "w"), ensure_ascii=False, indent=1); print("DREAM44_ITEMS", [(x["name"], x["ref_edit"], len(x["text"])) for x in it], flush=True)
EOF
conda activate a4agent; echo "ENV torch $(python -c 'import torch, diffusers; print(torch.__version__, diffusers.__version__)')"
python $G/a4dr44_edit.py --items $NO/items.json --out $NO --json $P/out/a4/dream44_$J.json --ref $OLD --deadline $DLN; rc=$?
kill $MP 2>/dev/null
echo "DREAM44_GPU_MIB_MAX $(cut -d, -f2 $P/logs/a4dr44_mem_$J.csv | sort -n | tail -1) · RSS_MIB_MAX $(cut -d, -f4 $P/logs/a4dr44_mem_$J.csv | sort -n | tail -1)"
echo "A4DR44_END rc=$rc $(date) 총 $(( $(date +%s) - T00 )) s"
