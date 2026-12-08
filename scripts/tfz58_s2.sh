#!/bin/bash
#SBATCH --job-name=z58s2
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §58-C3S (사용자 2026-12-03 "경험의 몫을 단계별로, A5000 이 빌 때, VR · 학습 기반 재실행 다음, 마감 안에 안 되면 3DOI 만이라도"):
#   z1 = 1 단계 경험 · 유사 사례만 뺌 (1 단계 = C-3 z0 출력 그대로, 2 단계 = 확정 L), z2 = 2 단계 경험만 뺌 (1 단계 = 확정 t41 출력 그대로, 2 단계 = 빈 L).
#   1 단계는 L 을 안 쓰므로 다시 안 돌림 (tfz58_s2prep.py 가 출처 part_dev.json · 그림을 그대로 씀). 단위 = (조각, 조건), 순서 3DOI 4 조각 → ReasonAff 3 → UMD 8, 조각마다 z1 → z2.
# 단위마다: tfz58_s2prep → tfz36_gpu --need (2 단계, 확정과 같은 코드) → tfz58_pick (확정 규칙 A + N2-4) → 그 폴더 final58.json. 이어 하기 = final58.json 있으면 건너뜀. 시작 + Z58S2_START_MIN (기본 300 분) 뒤 새 단위 안 맡음.
# 30 단위가 다 끝나면 tmp/z58s2_done. 정답 안 봄 (채점은 tfz58_dec.py, 뒤편).
# (12-04 저녁 더함, §58-RS) Z58S2_CONDS="r1 r2" = 다시 쌓은 L (seed 1 · 2) 로 2 단계. 그 seed 가 STOP (out/tfz58/rs/<B>/s<k>/STOP58.json) 이면 그 단위는 건너뜀 (몫 = 0).
# (12-04 더함) Z58S2_CONDS=f5 Z58S2_POOLS="3DOI · RA 7 조각" = 확정 설정 2 단계를 A5000 에서 다시 (§58-사용자 결정 3) → tmp/z58s2_f5_done.
set -uo pipefail; export PYTHONUTF8=1
P=${T36_P:-${AFF_ROOT:?AFF_ROOT}}; J=${SLURM_JOB_ID:-mock}; T0J=$(date +%s); echo "host=$(hostname) job=$J start=$(date)"
[ -z "${Z58S2_DRY:-}" ] && source ${CONDA_SH:?CONDA_SH}; mkdir -p $P/tmp/triton_cache $P/tmp/xdg_cache
export TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8
cd ${AFF_CODE:?AFF_CODE}; GPU=${Z58S2_FAKE_GPU:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)}; echo "GPU $GPU · 코드 tfz36_gpu $(sha256sum grpo_pipeline/tfz36_gpu.py | cut -c1-16) (§41.1 해시와 대조)"
G="Z58|Traceback|Error|TFZ36 적재|TFZ36 dev"
st() { local e=$1; shift; local T0=$(date +%s); [ -n "${Z58S2_DRY:-}" ] && { ${Z58S2_DRY} "$@"; return $?; }; conda activate $e; python "$@" 2>&1 | grep --line-buffered -E "$G" | grep --line-buffered -v "TFZ_SUMMARY" | cut -c1-600; local rc=${PIPESTATUS[0]}; echo "SEC $(basename $1) $(( $(date +%s) - T0 )) rc=$rc"; return $rc; }
POOLS="test3doi_1 test3doi_2 test3doi_3 test3doi_4 testra_1 testra_2 testra_3 testumd_1 testumd_2 testumd_3 testumd_4 testumd_5 testumd_6 testumd_7 testumd_8"
CHK=0; END=all
for PL in ${Z58S2_POOLS:-$POOLS}; do for C in ${Z58S2_CONDS:-z1 z2}; do
  FD=$P/test_pools/$PL/z58$C; T=z58${C}_$PL
  [ -s $FD/final58.json ] && continue
  case $C in r1|r2) case $PL in test3doi_*) BB=tfz2;; testumd_*) BB=tfz4umd;; testra_*) BB=tfz3ra;; esac
    [ -e $P/out/tfz58/rs/$BB/s${C#r}/STOP58.json ] && { echo "Z58S2_SKIP $PL $C (seed STOP — 경험 없음)"; continue; }
    [ -e $P/out/tfz58/rs/$BB/s${C#r}/L.json ] || { echo "Z58S2_WAIT $PL $C (seed L 아직 없음)"; continue; };; esac
  [ $(( $(date +%s) - T0J )) -lt $(( ${Z58S2_START_MIN:-300} * 60 )) ] || { echo "Z58S2_YIELD 새 단위 안 맡음 ($PL $C 부터 다음 잡) $(date +%T)"; END=yield; break 2; }
  echo "=== $PL $C $(date +%T)"
  if [ $CHK -eq 0 ]; then st ipeval grpo_pipeline/tfz58_pick.py --check --pool $PL || { echo "Z58S2_STOP 옮긴 고름 함수가 확정과 다름"; exit 4; }; CHK=1; fi
  st ipeval grpo_pipeline/tfz58_s2prep.py --cond $C --pool $PL || exit 1
  T0C=$(date +%s); echo "$(date '+%F %T') start job=$J host=$(hostname) gpu=$GPU" >> $FD/gpu58.txt
  st qwen35 grpo_pipeline/tfz36_gpu.py --tag $T --set dev --L $FD/L.json --need || exit 1
  st ipeval grpo_pipeline/tfz58_pick.py --tag $T || { echo "Z58S2_PICK_STOP $PL $C"; exit 3; }
  echo "$(date '+%F %T') end job=$J host=$(hostname) gpu=$GPU sec=$(( $(date +%s) - T0C ))" >> $FD/gpu58.txt; echo "Z58S2_UNIT_DONE $C $PL $GPU $(( $(date +%s) - T0C )) s"
done; done
if [ "${Z58S2_CONDS:-z1 z2}" = "z1 z2" ]; then
N=0; N3=0; for PL in $POOLS; do for C in z1 z2; do [ -s $P/test_pools/$PL/z58$C/final58.json ] && { N=$((N + 1)); case $PL in test3doi_*) N3=$((N3 + 1));; esac; }; done; done
echo "Z58S2_DONE_UNITS $N / 30 (3DOI $N3 / 8)"; [ $N3 -eq 8 ] && date > $P/tmp/z58s2_3doi_done; [ $N -eq 30 ] && date > $P/tmp/z58s2_done
else  # §58-사용자 결정 3: f5 (확정 2 단계 A5000) 등 — 준 조각 × 조건이 다 끝나면 tmp/z58s2_<조건>_done
N=0; NP=0; for PL in ${Z58S2_POOLS:-$POOLS}; do for C in $Z58S2_CONDS; do NP=$((NP + 1)); [ -s $P/test_pools/$PL/z58$C/final58.json ] && N=$((N + 1)); done; done
CT=${Z58S2_CONDS// /_}; echo "Z58S2_DONE_UNITS $N / $NP (조건 $Z58S2_CONDS)"; [ $N -eq $NP ] && date > $P/tmp/z58s2_${CT}_done
fi
echo "Z58S2_END $END $(date)"
