#!/bin/bash
#SBATCH --job-name=lmu58
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §58-C1 (사용자 2026-12-02 "C-1"): AffordanceVLM-7B · LISA-7B-v1 — (1) ReasonAff 600 을 저장소 검증 형식 (lmrun.py --fmt val) 으로 다시, (2) 3DOI test 1,012 를 지금까지와 같은 chat 형식으로.
# 모델 · 정밀도 · 순서 · 저장 = lmu.sh (§56) 그대로. 정답을 읽지 않음 (lmrun.py assert). 검증 형식은 첫 모델 ReasonAff 를 끝낸 뒤 상태를 봄: error 가 10 % 넘으면 멈추고 보고 (LMU58_VAL_FAIL).
# 12-02 17:3x 고침: 잡 안 기본 글자 인코딩이 ascii 라 3DOI 785 번째 지시문 ("°") 저장에서 멈춤 → PYTHONUTF8=1 (모델 · 입력 · 출력 내용은 그대로).
# 채점 = tfz55_lmscore.py (1 차 채점 코드, A4 · Ours · 기본 후보 같은 사진) → out/tfz55/lm_score_ra_val.json · lm_score_3doi.json.
set -uo pipefail; export PYTHONUTF8=1
P=${T36_P:-${AFF_ROOT:?AFF_ROOT}}; O=$P/out/lmu; J=${SLURM_JOB_ID:-mock}; FAKE=${LMU_FAKE:-}; mkdir -p $O
STOP=$(( $(date +%s) + ${LMU58_MIN:-270} * 60 )); echo "host=$(hostname) job=$J start=$(date) 새 사진 안 맡는 시각 $(date -d @$STOP '+%T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
if [ -z "$FAKE" ]; then source ${CONDA_SH:?CONDA_SH}; export OMP_NUM_THREADS=4; timeout -s KILL 15 stat $DATA_ROOT >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }; act() { conda activate $1; }; else act() { :; }; fi
G=${LMU58_G:-$AFF_CODE/grpo_pipeline}
cnt() { python - "$1" <<'PY'
import json, glob, sys, collections
c = collections.Counter(json.load(open(f))["status"] for f in glob.glob(sys.argv[1] + "/*.json")); print(sum(c.values()), dict(c))
PY
}
END=done
for step in "affvlm val tfz3ra" "affvlm chat tfz2" "lisa val tfz3ra" "lisa chat tfz2"; do
  set -- $step; M=$1; F=$2; B=$3; act affvlm; T0=$(date +%s)
  python $G/lmrun.py --model $M --fmt $F --bench $B --start 0 --end 100000 --out $O --stop_epoch $STOP $FAKE >> $O/${M}_${F}_${B}_$J.log 2>&1; rc=$?
  D=$O/$M$([ $F = val ] && echo _val)/$B; C=$(cnt $D); echo "LMU58 $M $F $B rc=$rc $(( $(date +%s) - T0 )) s · 상태 $C $(date +%T)"
  [ $rc -eq 3 ] && { END=time; break; }
  [ $rc -ne 0 ] && { echo "LMU58_FAIL $M $F $B"; grep -E "Traceback|Error" $O/${M}_${F}_${B}_$J.log | tail -4 | cut -c1-300; END=fail; break; }
  if [ $F = val ]; then E=$(python -c "import sys,ast; n,c=sys.argv[1].split(' ',1); c=ast.literal_eval(c); print(int(c.get('error',0)+c.get('oom',0) > 0.1*int(n)))" "$C"); [ "$E" = 1 ] && { echo "LMU58_VAL_FAIL $M (error > 10 %)"; grep -hE '"error"' $D/*.json | head -2 | cut -c1-300; END=valfail; break; }; fi
done
echo "LMU58_INFER_END $END $(date +%T)"
act ipeval; cd ${AFF_CODE:?AFF_CODE}
T46_SCORE_OK=1 python $G/tfz55_lmscore.py --tag ra --models affvlm_val,lisa_val --suffix val > $O/score58_ra_$J.log 2>&1; echo "LMU58_SCORE ra_val rc=$?"; grep -E "^T55" $O/score58_ra_$J.log | cut -c1-1200
T46_SCORE_OK=1 python $G/tfz55_lmscore.py --tag 3doi > $O/score58_3doi_$J.log 2>&1; echo "LMU58_SCORE 3doi rc=$?"; grep -E "^T55" $O/score58_3doi_$J.log | cut -c1-1200
echo "LMU58_END $(date)"
