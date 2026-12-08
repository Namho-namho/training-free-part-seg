#!/bin/bash
#SBATCH --job-name=tp_pool
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §32: test 후보 풀 한 조각 (정답 안 봄). 단계 · 환경 = tfz3_pool.sh + tfz_p1.sh 그대로, 끝에 tfz_testprep.py (정답 없는 합치기 · 판단 표).
# 0) 첫 잡: 코드 sha256 을 test_pools/code_sha256.txt 에 적고 test 묶음 (tp_bundle.py) · 대조 확인 (tfz_testprep.py --check tfz2) 을 만듦. 모든 잡: sha256sum -c (다르면 멈춤).
# 출력: $P/test_pools/<TAG>/{out,bench} ($P/out/<TAG> · $P/out/bench/<TAG>ragnet 은 링크). 단계 출력 전체는 test_pools/<TAG>/logs/ 에만, 이 로그에는 오류 · 끝 표시 · 출력 파일 개수만.
# 제출: TFZ_TAG=test3doi_1 sbatch -J tp_3doi_1 <노드> --export=ALL tp_pool.sh   (있는 출력은 건너뜀 → 끊기면 같은 줄로 다시 냄)
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; T=$P/test_pools; echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) tag=${TFZ_TAG:-없음}"; source ${CONDA_SH:?CONDA_SH}
case "${TFZ_TAG:-}" in test3doi_*|testumd_*|testra_*) ;; *) echo "TFZ_TAG 는 test3doi_k · testumd_k · testra_k"; exit 1;; esac
TAG=$TFZ_TAG; mkdir -p $T/$TAG/out $T/$TAG/bench $T/$TAG/logs $P/tmp/triton_cache $P/tmp/xdg_cache; LG=$T/$TAG/logs
for L_ in "$P/out/$TAG:$T/$TAG/out" "$P/out/bench/${TAG}ragnet:$T/$TAG/bench"; do l=${L_%%:*}; d=${L_#*:}; [ -e "$l" ] && [ ! -L "$l" ] && { echo "TP_LINK_FAIL $l 이 진짜 폴더"; exit 1; }; ln -sfn "$d" "$l"; done
export TFZ_TAG TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8 VIZ_FONT=$P/fonts/NotoSansCJK-Regular.ttc
cd ${AFF_CODE:?AFF_CODE}; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
G=grpo_pipeline; FILES="$G/tp_bundle.py $G/tfz_testprep.py $G/tfz_pool.py $G/bench_gpu.py $G/tfz_parts.py $G/tfz_ss.py $G/axes_ex.py $G/axes_zoom.py $G/axes_ss.py $G/axes_gran.py $G/axes_xe.py $G/comb_lib.py $G/viz.py $G/tfy_fmt.py $AFF_CODE/scripts/tp_pool.sh $AFF_CODE/scripts/tfz_p1.sh"
H=$T/code_sha256.txt
(
  flock 9
  if [ ! -s $H ]; then sha256sum $FILES > $H; echo "TP_HASH 적음 $(wc -l < $H) 파일"; fi
  if [ ! -s $T/bundles/testumd_8.json ]; then conda activate ipeval; python $G/tp_bundle.py 2>&1 | tee $T/bundle.log | grep -E "TP_BUNDLE|Traceback|Error"; fi
  if [ ! -s $T/check_tfz2.log ]; then conda activate ipeval; python $G/tfz_testprep.py --check tfz2 --n 10 > $T/check_tfz2.log 2>&1; grep -E "TP_CHECK|Traceback|Error" $T/check_tfz2.log | cut -c1-600; fi
) 9>$T/.lock
sha256sum -c --quiet $H || { echo "TP_HASH_MISMATCH — 코드가 바뀜, 멈춤"; exit 2; }; echo "TP_HASH_OK"
[ -s $T/bundles/$TAG.json ] || { echo "TP_NO_BUNDLE $TAG"; exit 1; }
IMG=$(grep -o '"image": "[^"]*"' $T/bundles/$TAG.json | head -1 | cut -d'"' -f4); timeout -s KILL 15 stat "$IMG" >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함 ($IMG)"; exit 1; }
E="Traceback|Error|error"; S=$P/out/$TAG/${TAG}ragnet_samples.json
conda activate ipeval; python $G/tfz_pool.py samples > $LG/samples.log 2>&1; grep -E "$E" $LG/samples.log | tail -3
conda activate qwen35; python $G/bench_gpu.py --stage gen --samples $S > $LG/gen.log 2>&1; grep -E "$E" $LG/gen.log | tail -3
python $G/tfz_parts.py list > $LG/parts_list.log 2>&1; grep -E "$E" $LG/parts_list.log | tail -3; echo "P1A_END $(date)"
bash $AFF_CODE/scripts/tfz_p1.sh > $LG/p1b.log 2>&1; grep -E "$E" $LG/p1b.log | grep -vE "Warn|warn" | tail -5; echo "P1B_END $(date)"
conda activate rexsam; python $G/tfz_pool.py rex > $LG/rex.log 2>&1; grep -E "$E" $LG/rex.log | tail -3; echo "P2_END $(date)"
O=$P/out/$TAG; BO=$P/out/bench/${TAG}ragnet; N=$(grep -o '"id":' $T/bundles/$TAG.json | wc -l)
echo "TP_FILES $TAG 묶음 $N | gen $(cat $BO/gen_*.json 2>/dev/null | grep -o '"point"' | wc -l) dump $(ls $BO/dump | wc -l) samp $(ls $O/samp 2>/dev/null | wc -l) parts $(ls $O/parts 2>/dev/null | wc -l) pieces $(ls $O/pieces 2>/dev/null | wc -l) pieces_ss $(ls $O/pieces_ss 2>/dev/null | wc -l) ex $(ls $O/axes/ex 2>/dev/null | wc -l) zoom $(ls $O/axes/zoom/sam3 2>/dev/null | wc -l) ss $(ls $O/axes/ss 2>/dev/null | wc -l) gran $(ls $O/axes/gran 2>/dev/null | wc -l) rex $(ls $O/rex 2>/dev/null | grep -c npz) rexp $(ls $O/rexp 2>/dev/null | wc -l)"
if grep -qE "TP_CHECK .* 마스크 같음 10 풀 기록 같음 10 표 같음 10 다름 \[\]" $T/check_tfz2.log; then
  conda activate ipeval; python $G/tfz_testprep.py > $LG/testprep.log 2>&1; grep -E "TP_PREP|Traceback|Error" $LG/testprep.log | cut -c1-300
else echo "TP_PREP_SKIP — 대조 확인이 같지 않음 ($T/check_tfz2.log)"; fi
echo "TP_POOL_END $TAG $(date)"
