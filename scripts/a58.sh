#!/bin/bash
#SBATCH --job-name=a58
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §58-A2 (사용자 2026-12-02 "A-2", 12-02 저녁 "c → g → b → d 필수, e · f · h 는 A5000 이 빌 때만"): 표시 · 물음 바꾸기, 개발용, A5000 (a = j44c 와 같은 GPU 종류).
# 단위 = (조건, 벤치마크), 순서 = A58_CONDS (기본 "c g b d") × tfz2 → tfz4umd → tfz3ra. 끝난 단위 = out/a58<x>_<B>/A58DONE (건너뜀). 시작 + A58_MIN (기본 300 분) 뒤에는 새 단위를 안 맡음.
#   b–f: tfz58_a2 prep1 → tfz_gpu val --it 3 --cond J2 (1 단계, 실행 5 번) → prep2 (J2 고름을 진짜 기본으로 다시 셈) → tfz36_prep → seed (a 의 물음 기록) → tfz36_gpu --need (새 쌍만).
#   g: prep2 (a 의 part_dev 사본) → tfz58_patch g gpu --need (모든 필요한 쌍 새로). h: prep2 (a 의 val_3) → tfz58_patch h prep → tfz58_patch h gpu --need.
#   m (12-04 §58-A2m, 진단용): prep2 (a 의 part_dev 사본 + out/tfz58/L_merged58.json) → tfz36_gpu --L L_merged58 --need (코드 안 바꿈, 모든 필요한 쌍 새로). A58_CONDS=m 로.
# 코드 = 개발용과 같은 tfz_gpu.py · tfz36_prep.py · tfz36_gpu.py (파일 안 바꿈). 단위마다 끝나면 tfz58_a2 score (그 벤치마크). 필수 4 조건 × 3 벤치마크가 다 끝나면 tmp/a58_req_done.
set -uo pipefail
P=${T36_P:-${AFF_ROOT:?AFF_ROOT}}; J=${SLURM_JOB_ID:-mock}; CONDS=${A58_CONDS:-"c g b d"}; BENCHES=${A58_BENCHES:-"tfz2 tfz4umd tfz3ra"}
STOP=$(( $(date +%s) + ${A58_MIN:-300} * 60 )); echo "host=$(hostname) job=$J start=$(date) 조건 [$CONDS] 새 단위 안 맡는 시각 $(date -d @$STOP '+%T')"
[ -z "${A58_DRY:-}" ] && source ${CONDA_SH:?CONDA_SH}; mkdir -p $P/tmp/triton_cache $P/tmp/xdg_cache
export TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8 PYTHONUTF8=1
cd ${AFF_CODE:?AFF_CODE}; GPU=${A58_FAKE_GPU:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)}; echo "GPU $GPU"  # A58_DRY · A58_FAKE_GPU = 로컬 가짜 시험에서만
case "$GPU" in *A5000*) ;; *) echo "NOT_A5000 — §58-A2 는 A5000 에서만 (a = j44c 와 같은 종류)"; exit 1;; esac
G="Traceback|Error|A58|TFZ36PREP|TFZ36_DONE|TFZ36 dev|TFZ_VAL|TFZ_SUMMARY|^val3 |적재"  # val3 · TFZ36 dev = 10 장마다 진행 줄 (멈춤 감시가 이 로그 시각을 봄)
st() { local e=$1; shift; local T0=$(date +%s); [ -n "${A58_DRY:-}" ] && { echo "DRY $e $*"; ${A58_DRY} "$@"; return $?; }; conda activate $e; python "$@" 2>&1 | grep --line-buffered -E "$G" | cut -c1-700; local rc=${PIPESTATUS[0]}; echo "SEC $(basename $1) ${2:-} $(( $(date +%s) - T0 )) rc=$rc"; return $rc; }
Lof() { case $1 in tfz2) echo $P/out/tfz2/vcheck31/L.json;; tfz4umd) echo $P/out/tfz4umd/vcheck36/aprime/L.json;; tfz3ra) echo $P/out/tfz3ra/vcheck36/aprime/L.json;; esac; }  # tfz44_j2c.sh 와 같음
END=all
for x in $CONDS; do for B in $BENCHES; do
  T2=a58${x}_$B; DN=$P/out/$T2/A58DONE; [ -e $DN ] && continue
  [ $(date +%s) -gt $STOP ] && { echo "A58_YIELD 새 단위 안 맡음 ($x $B 부터 다음 잡) $(date +%T)"; END=yield; break 2; }
  L=$(Lof $B); echo "=== $x $B $(date +%T)"
  case $x in
    b|c|d|e|f)
      st ipeval grpo_pipeline/tfz58_a2.py prep1 --cond $x --bench $B || exit 1
      st qwen35 grpo_pipeline/tfz_gpu.py val --it 3 --cond J2 --tag a58${x}j_$B --tbv k5 || exit 1
      st ipeval grpo_pipeline/tfz58_a2.py prep2 --cond $x --bench $B || exit 1
      if [ ! -e $P/out/$T2/PREP58A ]; then st ipeval grpo_pipeline/tfz36_prep.py --tag $T2 --set dev || exit 1; touch $P/out/$T2/PREP58A; fi
      st ipeval grpo_pipeline/tfz58_a2.py seed --cond $x --bench $B || exit 1
      st qwen35 grpo_pipeline/tfz36_gpu.py --tag $T2 --set dev --L $L --need || exit 1;;
    g)
      st ipeval grpo_pipeline/tfz58_a2.py prep2 --cond g --bench $B || exit 1
      st qwen35 grpo_pipeline/tfz58_patch.py g gpu -- --tag $T2 --set dev --L $L --need || exit 1;;
    h)
      st ipeval grpo_pipeline/tfz58_a2.py prep2 --cond h --bench $B || exit 1
      if [ ! -e $P/out/$T2/PREP58A ]; then st ipeval grpo_pipeline/tfz58_patch.py h prep -- --tag $T2 --set dev || exit 1; touch $P/out/$T2/PREP58A; fi
      st qwen35 grpo_pipeline/tfz58_patch.py h gpu -- --tag $T2 --set dev --L $L --need || exit 1;;
    m)
      st ipeval grpo_pipeline/tfz58_a2.py prep2 --cond m --bench $B || exit 1
      st qwen35 grpo_pipeline/tfz36_gpu.py --tag $T2 --set dev --L $P/out/tfz58/L_merged58.json --need || exit 1;;
    *) echo "COND? $x"; exit 1;;
  esac
  echo "$(date '+%F %T') job=$J host=$(hostname) gpu=$GPU" > $DN; echo "A58_UNIT_DONE $x $B $(date +%T)"
  st ipeval grpo_pipeline/tfz58_a2.py score --bench $B
done; done
n=0; for x in c g b d; do for B in tfz2 tfz4umd tfz3ra; do [ -e $P/out/a58${x}_$B/A58DONE ] && n=$((n + 1)); done; done
echo "A58_REQ_DONE_UNITS $n / 12"; [ $n -eq 12 ] && date > $P/tmp/a58_req_done
echo "A58_END $END $(date)"
