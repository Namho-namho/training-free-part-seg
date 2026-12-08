#!/bin/bash
# design_tfgrpo.md §36.9 (사용자 2026-11-26 "멈춘 잡 자동 감지"): GPU 잡 감싸개 — 잡 스크립트는 그대로 둠 (test · 미사용 검증 풀의 tp_pool.sh 는 코드 해시에 들어 있어 못 고침).
# 제출 (디스패처가 만듦): sbatch $(grep -hoP '^#SBATCH\s+\K--(?!job-name|gres)\S+' X.sh) -J <이름> [그 밖 깃발] --gres=… sw_run.sh X.sh
#   X.sh 의 #SBATCH 줄 (이름 · gres 빼고) 을 명령줄로 옮김. 이름 · GPU 는 디스패처가 늘 줌.
# 하는 일
#   1) 잡이 시작되면 X.sh 를 $P/tmp/sw/<잡>_X.sh 로 복사해 그 복사본을 돌림 (sbatch 가 스크립트를 복사해 두던 것과 같게 — 도는 중 원본을 고쳐도 영향 없음). 원본 sha256 앞 16 자를 로그에 적음.
#   2) 뒤편 감시 (60 s 마다 GPU, 180 s 마다 파일):
#      활동 = GPU 사용률 > 5 % 인 표본 · GPU 메모리 사용량이 앞 표본보다 512 MiB 넘게 바뀜 (모델 올리기 · 내리기) · 감시 파일 중 하나라도 새로 바뀜.
#      감시 파일 = 잡 stdout · $P/logs 안 이 잡 번호가 붙은 파일 (이름에 _mem_ 이 든 메모리 기록은 뺌 — 20 s 마다 씀; vLLM 서버 기록은 쉴 때 안 씀 → 넣음)
#                  · $P/out/$TFZ_TAG · $P/test_pools/$TFZ_TAG (있으면) · SW_WATCH (공백으로 여럿). 파일 시각만 봄 (내용 · 이름은 안 읽고 안 찍음).
#                  (2026-11-28 고침: SW_WATCH 폴더는 파일 검사 때마다 있는지 다시 봄 — 잡 중에 생기는 폴더도 감시. h40 505453 · 505550 이 CPU 그림 준비 20 분+ 에서 멈춤으로 잘린 뒤)
#      잡 시작 뒤 SW_GRACE 분 (기본 30 — 지금까지 본 가장 긴 vLLM 올리기 1,222 s, 잡 502468) 은 판정 안 함. 그 뒤 활동 없이 SW_MIN 분 (기본 20) 이면 멈춤.
#   3) 멈춤: $P/logs/stall_alerts.txt 에 "<날짜> <시각> <잡 번호> <잡 이름> <TFZ_TAG|-> STALL <조용한 분>" 한 줄, stdout 에 SW_STALL 줄
#      → 자식 프로세스 묶음 전체에 TERM, 30 s 뒤 KILL (그래도 살아 있으면 scancel) → 종료 코드 86.
#      디스패처: 이어 하기 되는 줄이면 한 번만 다시 냄, 두 번째 멈춤은 다시 안 내고 알림.
#   4) (2026-11-27 추가, 사용자 "CPU 일은 GPU 잡 뒤편에서 돌려 실행 칸을 쓰지 않는다") SW_SIDE=<$P/sbatch 안 스크립트 이름> 이면 본 잡과 함께 뒤편에서 돌림
#      (기록 $P/logs/side_<잡 이름>_<잡 번호>.out — 멈춤 감시의 파일 활동에서 뺌). 본 잡이 먼저 끝나면 뒤편 일을 끊음 (GPU 를 붙잡지 않음; 뒤편 스크립트는 다음 잡에서 이어 하게 짬).
set -u
P=${SW_P:-${AFF_ROOT:?AFF_ROOT}}; X=${1:?"쓰는 법: sw_run.sh X.sh [인자]"}; shift
J=$SLURM_JOB_ID; NM=${SLURM_JOB_NAME:-?}; TG=${TFZ_TAG:--}; GRACE=${SW_GRACE:-30}; MIN=${SW_MIN:-20}; UNIT=${SW_UNIT:-60}; TICK=${SW_TICK:-60}; FT=${SW_FTICK:-180}; D=$P/tmp/sw; mkdir -p $D  # UNIT · TICK · FTICK 는 시험용 (기본 60 · 60 · 180 s)
SRC=$AFF_CODE/scripts/$(basename "$X"); [ -s "$SRC" ] || { echo "SW_NO_SCRIPT $SRC"; exit 1; }
C=$D/${J}_$(basename "$X"); cp "$SRC" "$C"
OUTF=$(scontrol show job $J 2>/dev/null | grep -oP 'StdOut=\K\S+')
DIRS=""; [ "$TG" != "-" ] && for d in "$P/out/$TG/" "$P/test_pools/$TG/"; do [ -d "$d" ] && DIRS="$DIRS $d"; done
for d in ${SW_WATCH:-}; do [ -d "$d" ] && DIRS="$DIRS $d"; done
echo "SW_START $(date '+%F %T') 잡 $J $NM 스크립트 $(basename "$X") sha256 $(sha256sum "$SRC" | cut -c1-16) · 기준 ${MIN} min (처음 ${GRACE} min 제외) · 감시 폴더 수 $(echo $DIRS | wc -w)"
setsid bash "$C" "$@" & CP=$!
SDP=""; if [ -n "${SW_SIDE:-}" ]; then SS=$AFF_CODE/scripts/$(basename "$SW_SIDE"); if [ -s "$SS" ]; then setsid bash "$SS" > $P/logs/side_${NM}_${J}.out 2>&1 & SDP=$!; echo "SW_SIDE 뒤편 CPU 일 $(basename "$SS") → logs/side_${NM}_${J}.out"; else echo "SW_SIDE_MISSING $SS"; fi; fi
sleep 2; PG=$(ps -o pgid= -p $CP 2>/dev/null | tr -d ' '); [ "$PG" = "$CP" ] || echo "SW_NOTE 프로세스 묶음 $PG ≠ $CP (멈춤 때 scancel 로 끝냄)"
watch() {
  local ST=$D/$J.stamp T0 LA now U M PM="" LF=0 ch; touch $ST; T0=$(date +%s); LA=$T0
  while kill -0 $CP 2>/dev/null; do
    sleep $TICK; now=$(date +%s); U=""; M=""
    read -r U M < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ',')
    [ -n "$U" ] && [ "$U" -gt 5 ] 2>/dev/null && LA=$now
    [ -n "$PM" ] && [ -n "$M" ] && [ $(( M > PM ? M - PM : PM - M )) -gt 512 ] 2>/dev/null && LA=$now; PM=$M
    if [ $(( now - LF )) -ge $FT ]; then
      touch $ST.new
      ch=$( { [ -n "$OUTF" ] && find "$OUTF" -newer $ST -print -quit
              find $P/logs -maxdepth 1 -type f -name "*$J*" ! -name "*_mem_*" ! -name "side_*" -newer $ST -print -quit
              for d in $DIRS ${SW_WATCH:-}; do [ -d "$d" ] && find "$d" -type f -newer $ST -print -quit; done; } 2>/dev/null | head -1 )  # SW_WATCH 는 볼 때마다 다시 찾음 (잡 중에 생기는 폴더, 2026-11-28)
      mv -f $ST.new $ST; LF=$now; [ -n "$ch" ] && LA=$now
    fi
    if [ $(( now - T0 )) -gt $(( GRACE * UNIT )) ] && [ $(( now - LA )) -gt $(( MIN * UNIT )) ]; then
      echo "$(date '+%F %T') $J $NM $TG STALL $(( (now - LA) / UNIT ))" >> $P/logs/stall_alerts.txt
      echo "SW_STALL $(date '+%F %T') GPU · 파일 활동 없음 $(( (now - LA) / UNIT )) min — 스스로 끝냄 (다음 잡이 올라가도록)"
      touch $D/$J.stalled; [ "$PG" = "$CP" ] && kill -TERM -- -$CP 2>/dev/null; sleep 30
      [ "$PG" = "$CP" ] && kill -KILL -- -$CP 2>/dev/null; sleep 10
      kill -0 $CP 2>/dev/null && scancel $J
      return
    fi
  done; }
watch & WP=$!
wait $CP; rc=$?
kill $WP 2>/dev/null; wait $WP 2>/dev/null
if [ -n "$SDP" ] && kill -0 $SDP 2>/dev/null; then echo "SW_SIDE_CUT 본 잡이 먼저 끝남 — 뒤편 일 끊음"; kill -TERM -- -$SDP 2>/dev/null; sleep 5; kill -KILL -- -$SDP 2>/dev/null; elif [ -n "$SDP" ]; then wait $SDP; echo "SW_SIDE_END rc=$?"; fi
[ -e $D/$J.stalled ] && { echo "SW_END 멈춤으로 끝 (rc 86)"; exit 86; }
echo "SW_END rc=$rc"; exit $rc
