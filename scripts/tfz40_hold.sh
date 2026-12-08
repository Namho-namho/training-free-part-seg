#!/bin/bash
#SBATCH --job-name=h40
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:high_perf:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §40.3 (사용자 2026-11-27 "Rex · 충실도 점검 후속" 3): 미사용 검증 판정 1 단계 — **정답 없이** 최종 고름까지. 준비만 (사용자가 말하기 전에는 안 냄).
# 판단 모델 물음 = A6000 (§39.5). 벤치마크마다 (H40_BENCH, 기본 셋 다):
#   0) 재현 점검 (개발용 앞 10 장, 같은 길): tfz40_hprep --src devchk → tfz_gpu val --it 3 (J2, 회차 3 경험 · 사례) → tfz36_prep → tfz36_gpu --need (L) → tfz40_hpick --mode devchk
#      (J2 고름 · 참가 · 최종 고름이 개발용 기록과 10 장 중 1 장 넘게 다르면 멈춤 — 다른 GPU 기록과는 몇 쌍 다를 수 있음 §39.5)
#   1) 미사용 검증: tfz40_hprep --src hold → 같은 세 단계 → tfz40_hpick --mode hold → $P/test_pools/<풀>/final40.json (정답 안 엶, 개수만 찍음)
# 2 단계 채점 (§41, 사용자 2026-11-28 "이 프롬프트가 2 단계 잠금 해제의 허가"): 세 벤치마크 1 단계가 모두 끝난 뒤 tfz40_score.py (문 두 개: H40_SCORE_OK=1 + $P/tmp/h40_score_ok) → tfz41_gate.py
#   (멈춤 규칙: 확정 방식 − 기본 유지 전체 구간 상한 < 0 인 벤치마크가 있으면 $P/tmp/h40_stop, 아니면 $P/tmp/h40_go = 우리 방법 test 예측 잡의 대기 조건).
# §41 해시: 시작 때 코드 · 경험 묶음 · L 의 sha256 → $P/out/tfz37/hash41.txt (방식 확정 기록).
# 코드: tfz_gpu.py · tfz36_prep.py · tfz36_gpu.py 는 개발용 때와 같은 파일 (tfz36_gpu 에 --need 만 더함, 없으면 예전 그대로). 이어 하기: 각 단계가 있는 기록을 이어받음.
# 예상 (추측): 벤치마크마다 J2 200 × 5 번 약 40 min + 물음 약 25 min + 적재 4 번 + 점검 약 10 min ≈ 1.3 h → 셋 약 4 h.
set -uo pipefail
P=${AFF_ROOT:?AFF_ROOT}; J=$SLURM_JOB_ID; echo "host=$(hostname) job=$J start=$(date)"; source ${CONDA_SH:?CONDA_SH}
mkdir -p $P/tmp/triton_cache $P/tmp/xdg_cache
export TMPDIR=$P/tmp HF_HOME=$P/hf_cache TORCH_HOME=$P/hf_cache/torch TRITON_CACHE_DIR=$P/tmp/triton_cache XDG_CACHE_HOME=$P/tmp/xdg_cache OMP_NUM_THREADS=8
cd ${AFF_CODE:?AFF_CODE}; nvidia-smi --query-gpu=name --format=csv,noheader
G="TFZ_VAL|TFZ36|H40|Traceback|Error"
HF=$P/out/tfz37/hash41.txt; mkdir -p $P/out/tfz37; { echo "# §41 방식 확정 해시 $(date '+%F %T') 잡 $J (코드 = $AFF_CODE/grpo_pipeline, 풀 코드 = test_pools/code_sha256.txt)"
  (cd ${AFF_CODE:?AFF_CODE} && sha256sum grpo_pipeline/tfz_gpu.py grpo_pipeline/tfz36_prep.py grpo_pipeline/tfz36_gpu.py grpo_pipeline/tfz40_hprep.py grpo_pipeline/tfz40_hpick.py grpo_pipeline/tfz40_score.py grpo_pipeline/tfz41_gate.py grpo_pipeline/tfz_ds.py grpo_pipeline/tfy_fmt.py $AFF_CODE/scripts/tfz40_hold.sh $AFF_CODE/scripts/tfz41_test.sh 2>&1)
  echo "# 풀 코드 (L0–L4, tp_pool)"; cat $P/test_pools/code_sha256.txt
  echo "# 경험 묶음 (J2 회차 3 · 사례 · 사례 임베딩 원본 · L)"
  sha256sum $P/out/{tfz2,tfz4umd,tfz3ra}/run_J2k5/lessons_3.json $P/out/{tfz2,tfz4umd,tfz3ra}/run_J2k5/cases_3.json $P/out/{tfz2,tfz4umd,tfz3ra}/groups_exp_J2k5.json $P/out/{tfz2,tfz4umd,tfz3ra}/diag_J2k5.json \
    $P/out/tfz2/vcheck31/L.json $P/out/tfz4umd/vcheck36/aprime/L.json $P/out/tfz3ra/vcheck36/aprime/L.json 2>&1; } > $HF; echo "H41HASH $(grep -c '^[0-9a-f]\{64\}' $HF) 파일 → $HF"
st() { local e=$1; shift; local T0=$(date +%s); conda activate $e; python "$@" 2>&1 | grep --line-buffered -E "$G" | grep -v "TFZ_SUMMARY" | cut -c1-600; local rc=${PIPESTATUS[0]}; echo "SEC $(basename $1) $(( $(date +%s) - T0 )) rc=$rc"; return $rc; }
for B in ${H40_BENCH:-tfz2 tfz4umd tfz3ra}; do
  case $B in tfz2) HOLD=test3doi_hold; L=$P/out/tfz2/vcheck31/L.json;; tfz4umd) HOLD=testumd_hold; L=$P/out/tfz4umd/vcheck36/aprime/L.json;; tfz3ra) HOLD=testra_hold; L=$P/out/tfz3ra/vcheck36/aprime/L.json;; *) echo "BENCH?"; exit 1;; esac
  echo "=== $B ($HOLD) $(date +%T) L $(sha256sum $L | cut -c1-16)"
  [ -s $P/out/$HOLD/groups_test_J2k5.json ] || { echo "NO_POOL $HOLD"; exit 1; }
  IMG=$(grep -o '"image": "[^"]*"' $P/out/$HOLD/groups_test_J2k5.json | head -1 | cut -d'"' -f4); timeout -s KILL 15 stat "$IMG" >/dev/null 2>&1 || { echo "NAS2_DOWN"; exit 1; }
  for S in devchk hold; do
    [ $S = devchk ] && { T=h40c$B; G="TFZ_VAL|TFZ36|H40|Traceback|Error"; } || { T=h40$B; G="H40|Traceback|Error"; }  # 미사용 검증: 개수 · 오류만 찍음 (고름 통계 줄은 안 찍음)
    if [ $S = hold ] && [ -s $P/test_pools/$HOLD/final40.json ]; then echo "$B hold 끝 — 건너뜀"; continue; fi
    st ipeval grpo_pipeline/tfz40_hprep.py --bench $B --src $S --n 10 || exit 1
    st qwen35 grpo_pipeline/tfz_gpu.py val --it 3 --cond J2 --tag $T --tbv k5 || exit 1
    st ipeval grpo_pipeline/tfz36_prep.py --tag $T --set dev || exit 1
    st qwen35 grpo_pipeline/tfz36_gpu.py --tag $T --set dev --L $L --need || exit 1
    if [ $S = devchk ]; then st ipeval grpo_pipeline/tfz40_hpick.py --bench $B --mode devchk || { echo "DEVCHK_STOP $B"; exit 4; }
    else st ipeval grpo_pipeline/tfz40_hpick.py --bench $B --mode hold || { echo "HOLD_PICK_STOP $B"; exit 3; }; fi
  done
done
# ---------- 2 단계 채점 + 문 (§41) ----------
if [ -e $P/tmp/h40_score_ok ]; then
  export H40_SCORE_OK=1; G="H40SCORE|H40SCORE_LOCKED|Traceback|Error"
  for B in ${H40_BENCH:-tfz2 tfz4umd tfz3ra}; do st ipeval grpo_pipeline/tfz40_score.py --bench $B || { echo "SCORE_FAIL $B"; exit 5; }; done
  G="H41GATE|Traceback|Error"; st ipeval grpo_pipeline/tfz41_gate.py
else echo "H40_SCORE_SKIP 표시 파일 없음"; fi
echo "H40_END $(date) GPU $(nvidia-smi --query-gpu=name --format=csv,noheader)"
