#!/bin/bash
#SBATCH --job-name=lmu
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --output=logs/%x_%j.out
# design_tfgrpo.md §56 (사용자 2026-12-01 00:5x): 비어 있는 A5000 한 장에서 AffordanceVLM-7B · LISA-7B-v1 을 UMD test 2,004 쌍 → (남으면) ReasonAff 600 에, Random(0) 순서, 두 모델이 같은 사진을 같은 순서로.
# A4 3DOI · 2 차 채점 · SAM3 Agent 스모크/본 실행을 조금도 늦추지 않기: (1) --time 으로 05:40 전에 반드시 끝 (제출할 때 셈), (2) 추론은 05:05 에 새 사진을 안 맡음,
#   (3) 10 초마다: a4g_3doi_4 로그에 A4T_END/SW_END (= A4 3DOI 끝 → s3q2 가 곧 GPU 두 장을 씀) 또는 s3q2 가 squeue 에 보이면 → 돌던 python 을 바로 끊고 끝 (채점은 s3q2 뒤편 side46_2 끝에서).
# 두 모델 = 한 장에 같이 못 올림 (각 ~16 GB) → 200 장 구간마다 AffordanceVLM → LISA 번갈아 (모델을 다시 올림). 사진마다 저장 (lmrun.py) → 중간에 끊겨도 씀.
set -uo pipefail
P=${T36_P:-${AFF_ROOT:?AFF_ROOT}}; O=$P/out/lmu; J=${SLURM_JOB_ID:-mock}; mkdir -p $O; C=${LMU_CHUNK:-200}; FAKE=${LMU_FAKE:-}
STOP=$(date -d "${LMU_STOP:-2026-12-01 05:05}" +%s); HARD=$(date -d "${LMU_HARD:-2026-12-01 05:33}" +%s); A4LOG=${LMU_A4LOG:-$P/logs/a4g_3doi_4_*.out}
echo "host=$(hostname) job=$J start=$(date) 추론 멈춤 $(date -d @$STOP '+%T') · 끝 한도 $(date -d @$HARD '+%T') · 구간 $C"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
echo "LMU_SQUEUE_TEST rc=$(squeue -h -u USER -o '%j %T' >/dev/null 2>&1; echo $?) $(squeue -h -u USER -o '%j:%T' 2>/dev/null | tr '\n' ' ')"
yield_now() {  # 0 (참) = 비켜야 함, 까닭을 찍음
  for f in $A4LOG; do [ -f "$f" ] && grep -qE 'A4T_END|SW_END' "$f" && { echo "a4_3doi_done $(basename $f)"; return 0; }; done
  squeue -h -u USER -n s3q2 -o %i 2>/dev/null | grep -q . && { echo s3q2_in_queue; return 0; }
  [ $(date +%s) -ge $HARD ] && { echo hard_limit; return 0; }
  return 1; }
r=$(yield_now) && { echo "LMU_YIELD 시작 전 $r"; exit 0; }
: > $O/cur_$J.pid; rm -f $O/yield_$J
( while true; do r=$(yield_now) && { echo "LMU_YIELD $r $(date +%T)"; touch $O/yield_$J; p=$(cat $O/cur_$J.pid 2>/dev/null); [ -n "$p" ] && kill $p 2>/dev/null; break; }; sleep 10; done ) & WP=$!
trap "kill $WP 2>/dev/null" EXIT
source ${CONDA_SH:?CONDA_SH}; export OMP_NUM_THREADS=4
timeout -s KILL 15 stat ${LMU_NASCHK:-$DATA_ROOT} >/dev/null 2>&1 || { echo "NAS2_DOWN — 시작 안 함"; exit 1; }
run() {  # $1 = 이름, 나머지 = 명령 → 끊을 수 있게 pid 를 적고 기다림
  local nm=$1; shift; "$@" >> $O/${nm}_$J.log 2>&1 & local cp=$!; echo $cp > $O/cur_$J.pid; wait $cp; local rc=$?; : > $O/cur_$J.pid; return $rc; }
END=done
conda activate affvlm
for B in tfz4umd tfz3ra; do
  N=$(python -c "import json; print(len(json.load(open('$P/test_pools/bundles/$( [ $B = tfz4umd ] && echo testumd || echo testra ).json'))))")
  for ((s = 0; s < N; s += C)); do
    for M in affvlm lisa; do
      [ -e $O/yield_$J ] && { END=yield; break 3; }
      conda activate affvlm; T0=$(date +%s); run ${M}_$B python $AFF_CODE/grpo_pipeline/lmrun.py --model $M --bench $B --start $s --end $((s + C)) --out $O --stop_epoch $STOP $FAKE; rc=$?
      echo "LMU $B $M $s-$((s + C)) rc=$rc $(( $(date +%s) - T0 )) s · 끝낸 수 $(ls $O/$M/$B/ 2>/dev/null | grep -c '\.json$') $(date +%T)"
      [ -e $O/yield_$J ] && { END=yield; break 3; }
      [ $rc -eq 3 ] && { END=time; break 3; }
      [ $rc -ne 0 ] && { echo "LMU_FAIL $M $B rc=$rc"; grep -E "Traceback|Error" $O/${M}_${B}_$J.log | tail -4 | cut -c1-300; END=fail; break 3; }
    done
  done
  if [ $B = tfz4umd ] && [ $END = done ]; then  # UMD 가 다 끝남 → ReasonAff 를 돌리는 동안 UMD 채점을 뒤에서 (CPU)
    echo "LMU_UMD_DONE $(date +%T)"; ( conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; T46_SCORE_OK=1 exec nice -n 10 python grpo_pipeline/tfz55_lmscore.py --tag umd ) > $O/score_umd_$J.log 2>&1 &
  fi
done
echo "LMU_INFER_END $END $(date +%T) · 끝낸 수 $(for M in affvlm lisa; do for B in tfz4umd tfz3ra; do echo -n "$M/$B=$(ls $O/$M/$B/ 2>/dev/null | grep -c '\.json$') "; done; done)"
if [ $END != yield ] && [ $(( HARD - $(date +%s) )) -gt 300 ]; then
  conda activate ipeval; cd ${AFF_CODE:?AFF_CODE}; T46_SCORE_OK=1 run score python grpo_pipeline/tfz55_lmscore.py; echo "LMU_SCORE rc=$? $(date +%T)"; grep -E "^T55" $O/score_$J.log | cut -c1-1500
else echo "LMU_SCORE 건너뜀 ($END) — s3q2 뒤편 side46_2 끝에서 채점"; fi
kill $WP 2>/dev/null; echo "LMU_END $(date)"  # 뒤에서 돌던 UMD 채점이 남아 있으면 잡 끝과 함께 끊김 (끝 채점이 UMD 도 포함)
