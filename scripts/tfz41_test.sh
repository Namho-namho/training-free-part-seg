#!/bin/bash
#SBATCH --job-name=t41
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §41-2 (사용자 2026-11-28 "방식 확정 + 최종 판정"): 확정 방식 (J2 회차 3 → A + N2-4, 판단 모델 물음 A6000) 의 test 예측 — **정답 안 봄, 개수만 찍음**.
# 대기 조건: $P/tmp/h40_go (판정 뒤 문, tfz41_gate.py) + 그 벤치마크 test 풀 조각 전부 끝. T41_BENCH = tfz2 | tfz4umd | tfz3ra (풀이 끝난 벤치마크부터 하나씩 냄).
# 조각 (test3doi_1 … / testra_1 … / testumd_1 …) 마다 tfz40_hold.sh 의 hold 와 같은 길 (같은 코드 · 같은 경험 묶음 · 같은 L):
#   tfz40_hprep --src test --pool <조각> → tfz_gpu val --it 3 (J2) → tfz36_prep → tfz36_gpu --need (L) → tfz40_hpick --mode test → $P/test_pools/<조각>/final41.json
# 이어 하기: final41.json 이 있는 조각은 건너뜀, 단계마다 있는 기록을 이어받음. test 채점은 사용자가 말할 때 한 번만 (이 잡에 없음).
# §42-2 (사용자 2026-11-28 "최종 판정 후속"): T41_ONLY=<조각 번호> 면 그 조각만 (풀 조각이 끝나는 대로 하나씩, 두 GPU 중 비는 쪽). 방법 단계 다섯 줄은 그대로.
#   그림 준비 (tfz36_prep, CPU) 동안 2 분마다 처리한 사진 수 · 그림 수가 바뀌면 PREP_PROGRESS 줄 (멈춤 감시가 보는 로그). 조각마다 GPU 기록 test_pools/<조각>/t41/gpu41.txt (시작 · 끝 줄).
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; J=$SLURM_JOB_ID; B=${T41_BENCH:?T41_BENCH}; echo "host=$(hostname) job=$J start=$(date) bench=$B"; source ${CONDA_SH:?CONDA_SH}
[ -s $P/tmp/h40_go ] || { echo "NO_GO — 판정 뒤 문 없음, 시작 안 함"; exit 1; }
mkdir -p $P/tmp/triton_cache $P/tmp/xdg_cache
export TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8
cd ${AFF_CODE:?AFF_CODE}; nvidia-smi --query-gpu=name --format=csv,noheader
case $B in tfz2) PRE=test3doi; N=4; L=$P/out/tfz2/vcheck31/L.json;; tfz4umd) PRE=testumd; N=8; L=$P/out/tfz4umd/vcheck36/aprime/L.json;; tfz3ra) PRE=testra; N=3; L=$P/out/tfz3ra/vcheck36/aprime/L.json;; *) echo "BENCH?"; exit 1;; esac
echo "L $(sha256sum $L | cut -c1-16) · lessons_3 $(sha256sum $P/out/$B/run_J2k5/lessons_3.json | cut -c1-16) · 코드 tfz_gpu $(sha256sum grpo_pipeline/tfz_gpu.py | cut -c1-16) tfz36_gpu $(sha256sum grpo_pipeline/tfz36_gpu.py | cut -c1-16) (hash41.txt 와 대조)"
G="H40|Traceback|Error"  # 고름 통계 줄은 안 찍음 (개수 · 오류만)
st() { local e=$1; shift; local T0=$(date +%s); conda activate $e; python "$@" 2>&1 | grep --line-buffered -E "$G" | grep -v "TFZ_SUMMARY" | cut -c1-600; local rc=${PIPESTATUS[0]}; echo "SEC $(basename $1) $(( $(date +%s) - T0 )) rc=$rc"; return $rc; }
KS=${T41_ONLY:-$(seq 1 $N)}; for k in $KS; do [ "$k" -ge 1 ] 2>/dev/null && [ "$k" -le $N ] || { echo "T41_ONLY? $k"; exit 1; }; done
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
prog() { local d=$1 last= n; while sleep ${T41_PROG_SEC:-120}; do n="사진 $(ls $d 2>/dev/null | grep '\.png$' | sed 's/_c[0-9]*\.png$//' | sort -u | wc -l) · 그림 $(ls $d 2>/dev/null | grep -c '\.png$')"; [ "$n" != "$last" ] && { echo "PREP_PROGRESS $(date +%T) $n"; last=$n; }; done; }
for k in $KS; do
  PL=${PRE}_$k; echo "=== $PL $(date +%T)"
  [ -s $P/out/$PL/groups_test_J2k5.json ] || { echo "NO_POOL $PL"; exit 1; }
  [ -s $P/test_pools/$PL/final41.json ] && { echo "$PL 끝 — 건너뜀"; continue; }
  IMG=$(grep -o '"image": "[^"]*"' $P/out/$PL/groups_test_J2k5.json | head -1 | cut -d'"' -f4); timeout -s KILL 15 stat "$IMG" >/dev/null 2>&1 || { echo "NAS2_DOWN"; exit 1; }
  T=t41_$PL
  st ipeval grpo_pipeline/tfz40_hprep.py --bench $B --src test --pool $PL || exit 1
  T0C=$(date +%s); echo "$(date '+%F %T') start job=$J host=$(hostname) gpu=$GPU" >> $P/test_pools/$PL/t41/gpu41.txt
  st qwen35 grpo_pipeline/tfz_gpu.py val --it 3 --cond J2 --tag $T --tbv k5 || exit 1
  prog $P/out/$T/vcheck36/dev & PGP=$!
  st ipeval grpo_pipeline/tfz36_prep.py --tag $T --set dev; rc=$?; kill $PGP 2>/dev/null; wait $PGP 2>/dev/null; [ $rc -eq 0 ] || exit 1
  st qwen35 grpo_pipeline/tfz36_gpu.py --tag $T --set dev --L $L --need || exit 1
  st ipeval grpo_pipeline/tfz40_hpick.py --bench $B --mode test --pool $PL || { echo "TEST_PICK_STOP $PL"; exit 3; }
  echo "$(date '+%F %T') end job=$J host=$(hostname) gpu=$GPU sec=$(( $(date +%s) - T0C ))" >> $P/test_pools/$PL/t41/gpu41.txt; echo "T41_CHUNK_DONE $PL $GPU $(( $(date +%s) - T0C )) s"
done
echo "T41_END $B 조각 $KS $(date) GPU $GPU"
