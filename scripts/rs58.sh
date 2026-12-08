#!/bin/bash
#SBATCH --job-name=rs58
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §58-RS (사용자 2026-12-04 저녁 "2 단계 경험을 다시 쌓아도 같은 효과가 나오는가", 진단용 · 확정 안 바꿈, A5000 만): 개발용 단계.
# 벤치마크 순서 RS58_BENCHES (기본 tfz2 tfz4umd tfz3ra), 벤치마크마다: n (빈 L, 개발용 2 단계) → seed 1 쌓기 (tfz58_rs.py) → r1 개발용 → seed 2 쌓기 → r2 개발용.
# 개발용 2 단계 = a58.sh 의 m 과 같은 길: tfz58_a2 prep2 (a 의 part_dev 사본) → tfz36_gpu --tag a58<x>_<B> --set dev --L <파일> --need → A58DONE → tfz58_a2 score → tfz58_rsdev.
# 이어 하기: 쌓기는 L.json / STOP58.json 있으면 건너뜀 (물음 기록은 10 쌍마다 저장), 개발용은 A58DONE 있으면 건너뜀. 시작 + RS58_MIN (기본 360 분) 뒤에는 새 단위를 안 맡음.
# 다 끝나면 tmp/rs58_dev_done (test 단계 대기열 줄의 조건). 쌓기 rc 4 (STOP) = 그 seed 경험 없음 → 개발용 평가 건너뜀. rc 5 (seed 0 반쪽 대조 실패) = 멈춤.
set -uo pipefail
P=${T36_P:-${AFF_ROOT:?AFF_ROOT}}; J=${SLURM_JOB_ID:-mock}; BENCHES=${RS58_BENCHES:-"tfz2 tfz4umd tfz3ra"}
STOP=$(( $(date +%s) + ${RS58_MIN:-360} * 60 )); echo "host=$(hostname) job=$J start=$(date) 벤치마크 [$BENCHES] 새 단위 안 맡는 시각 $(date -d @$STOP '+%T')"
[ -z "${RS58_DRY:-}" ] && source ${CONDA_SH:?CONDA_SH}; mkdir -p $P/tmp/triton_cache $P/tmp/xdg_cache
export TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8 PYTHONUTF8=1
cd ${AFF_CODE:?AFF_CODE}; GPU=${RS58_FAKE_GPU:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)}; echo "GPU $GPU"
case "$GPU" in *A5000*) ;; *) echo "NOT_A5000 — §58-RS 는 A5000 에서만 (A6000 일정 안 건드림)"; exit 1;; esac
G="Traceback|Error|RS58|RSD|A58|TFZ31|TFZ36PREP|TFZ36_DONE|TFZ36 dev|TFZ36 적재"
st() { local e=$1; shift; local T0=$(date +%s); [ -n "${RS58_DRY:-}" ] && { echo "DRY $e $*"; ${RS58_DRY} "$@"; return $?; }; conda activate $e; python "$@" 2>&1 | grep --line-buffered -E "$G" | cut -c1-900; local rc=${PIPESTATUS[0]}; echo "SEC $(basename $1) ${2:-} ${3:-} ${4:-} ${5:-} $(( $(date +%s) - T0 )) rc=$rc"; return $rc; }
late() { [ $(date +%s) -ge $STOP ] && { echo "RS58_YIELD 새 단위 안 맡음 ($1 부터 다음 잡) $(date +%T)"; END=yield; return 0; }; return 1; }
dev() {  # $1 조건 (n · r1 · r2), $2 벤치마크
  local x=$1 B=$2 T2=a58$1_$2 LX; DN=$P/out/$T2/A58DONE; [ -e $DN ] && return 0
  late "dev $x $B" && return 9; echo "=== dev $x $B $(date +%T)"
  LX=$P/out/tfz58/L_empty58.json; [ $x != n ] && LX=$P/out/tfz58/rs/$B/s${x#r}/L.json
  st ipeval grpo_pipeline/tfz58_a2.py prep2 --cond $x --bench $B || exit 1
  st qwen35 grpo_pipeline/tfz36_gpu.py --tag $T2 --set dev --L $LX --need || exit 1
  mkdir -p $P/out/$T2; echo "$(date '+%F %T') job=$J host=$(hostname) gpu=$GPU" > $DN; echo "RS58_DEV_DONE $x $B $(date +%T)"
  st ipeval grpo_pipeline/tfz58_a2.py score --bench $B; st ipeval grpo_pipeline/tfz58_rsdev.py --bench $B; return 0; }
END=all
for B in $BENCHES; do
  dev n $B || break
  for k in 1 2; do
    D=$P/out/tfz58/rs/$B/s$k
    if [ ! -e $D/L.json ] && [ ! -e $D/STOP58.json ]; then
      late "seed $k $B" && break 2; echo "=== seed $k $B 쌓기 $(date +%T)"
      st qwen35 grpo_pipeline/tfz58_rs.py --bench $B --seed $k; rc=$?
      case $rc in 0) echo "RS58_SEED_DONE $B $k L";; 4) echo "RS58_SEED_STOP $B $k (경험 없음)";; 5) echo "RS58_HALT seed 0 반쪽 대조 실패"; exit 5;; *) echo "RS58_FAIL $B $k rc=$rc"; exit 1;; esac
    fi
    [ -e $D/L.json ] && { dev r$k $B || break 2; }
  done
done
n=0; for B in tfz2 tfz4umd tfz3ra; do [ -e $P/out/a58n_$B/A58DONE ] && n=$((n + 1)); for k in 1 2; do D=$P/out/tfz58/rs/$B/s$k; { [ -e $D/STOP58.json ] || [ -e $P/out/a58r${k}_$B/A58DONE ]; } && n=$((n + 1)); done; done
echo "RS58_DEV_UNITS $n / 9"; [ $n -eq 9 ] && date > $P/tmp/rs58_dev_done
echo "RS58_END $END $(date)"
