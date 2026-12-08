#!/bin/bash
#SBATCH --job-name=lmr58
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §58-사용자 결정 3 재현 확인 (2026-12-04): AffordanceVLM-7B 3DOI 1,012 를 RAGNet 이 논문 숫자 (38.1 / 39.4) 를 낸 평가 경로 그대로 (lmrun.py --fmt ragval: ReasonAffValDataset, 답 = pkl answer + " [AFF].").
# lmv58.sh 와 같고 단계 · 채점 · 끝 표시만 다름. answer 는 벤치마크 주석 문장 (부위를 말로 알려 줌) — 표에는 각주로만.
# 모델 · 정밀도 · 순서 · 저장 = lmu.sh (§56) 그대로. 정답을 읽지 않음 (lmrun.py assert). 검증 형식은 첫 모델 ReasonAff 를 끝낸 뒤 상태를 봄: error 가 10 % 넘으면 멈추고 보고 (LMU58_VAL_FAIL).
# 12-02 17:3x 고침: 잡 안 기본 글자 인코딩이 ascii 라 3DOI 785 번째 지시문 ("°") 저장에서 멈춤 → PYTHONUTF8=1 (모델 · 입력 · 출력 내용은 그대로).
# 채점 = tfz55_lmscore.py (1 차 채점 코드, A4 · Ours · 기본 후보 같은 사진) → out/tfz55/lm_score_3doi_val.json · lm_score_umd_val.json.
set -uo pipefail; export PYTHONUTF8=1
P=${T36_P:-${AFF_ROOT:?AFF_ROOT}}; O=$P/out/lmu; J=${SLURM_JOB_ID:-mock}; FAKE=${LMV_FAKE:-}; mkdir -p $O
STOP=$(( $(date +%s) + ${LMV58_MIN:-60} * 60 )); echo "host=$(hostname) job=$J start=$(date) 새 사진 안 맡는 시각 $(date -d @$STOP '+%T')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
if [ -z "$FAKE" ]; then source ${CONDA_SH:?CONDA_SH}; export OMP_NUM_THREADS=4; timeout -s KILL 15 stat $DATA_ROOT >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }; act() { conda activate $1; }; else act() { :; }; fi
G=${LMV58_G:-$AFF_CODE/grpo_pipeline}
cnt() { python - "$1" <<'PY'
import json, glob, sys, collections
c = collections.Counter(json.load(open(f))["status"] for f in glob.glob(sys.argv[1] + "/*.json")); print(sum(c.values()), dict(c))
PY
}
END=done
for step in "affvlm ragval tfz2"; do
  set -- $step; M=$1; F=$2; B=$3; act affvlm; T0=$(date +%s)
  python $G/lmrun.py --model $M --fmt $F --bench $B --start 0 --end 100000 --out $O --stop_epoch $STOP $FAKE >> $O/${M}_${F}_${B}_$J.log 2>&1; rc=$?
  D=$O/$M$([ $F = val ] && echo _val)$([ $F = ragval ] && echo _ragval)/$B; C=$(cnt $D); echo "LMU58 $M $F $B rc=$rc $(( $(date +%s) - T0 )) s · 상태 $C $(date +%T)"
  [ $rc -eq 3 ] && { END=time; break; }
  [ $rc -ne 0 ] && { echo "LMU58_FAIL $M $F $B"; grep -E "Traceback|Error" $O/${M}_${F}_${B}_$J.log | tail -4 | cut -c1-300; END=fail; break; }
  if [ $F != chat ]; then E=$(python -c "import sys,ast; n,c=sys.argv[1].split(' ',1); c=ast.literal_eval(c); print(int(c.get('error',0)+c.get('oom',0) > 0.1*int(n)))" "$C"); [ "$E" = 1 ] && { echo "LMU58_VAL_FAIL $M (error > 10 %)"; grep -hE '"error"' $D/*.json | head -2 | cut -c1-300; END=valfail; break; }; fi
done
echo "LMU58_INFER_END $END $(date +%T)"
act ipeval; cd ${AFF_CODE:?AFF_CODE}
for T in 3doi; do T46_SCORE_OK=1 python $G/tfz55_lmscore.py --tag $T --models affvlm_ragval --suffix ragval > $O/score58r_${T}_$J.log 2>&1; echo "LMU58_SCORE ${T}_ragval rc=$?"; grep -E "^T55" $O/score58r_${T}_$J.log | cut -c1-1200; done
[ "$END" = done ] && date > $P/tmp/lmr58_done
echo "LMU58_END $(date)"
