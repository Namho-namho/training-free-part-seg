"""design_tfgrpo.md §41-2 판정 뒤 문 (CPU, env ipeval). 세 벤치마크 채점 (out/tfz37/score40_<B>.json) 을 모아:
멈춤 규칙 (사용자, 결과 보기 전 고정) = 어느 벤치마크든 확정 방식 − 기본 유지 전체 차의 구간 상한 < 0 → test 예측을 내지 않고 멈춤 ($P/tmp/h40_stop).
그 밖 (통과 · 실패와 상관없이) → $P/tmp/h40_go (우리 방법 test 예측 잡 tfz41_test.sh 의 대기 조건).
python grpo_pipeline/tfz41_gate.py → H41GATE 줄"""
import json, os
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); R = {}
for B in ("tfz2", "tfz4umd", "tfz3ra"):
    f = f"{P}/out/tfz37/score40_{B}.json"
    if not os.path.exists(f): R[B] = None; continue
    S = json.load(open(f)); R[B] = dict(stop=S["stop_rule_hit"], ci_all=S["table"]["all"]["final"]["ci"], pass_all=S["pass_all"])
missing = [b for b, v in R.items() if v is None]; stop = [b for b, v in R.items() if v and v["stop"]]
for x in ("h40_go", "h40_stop"):
    if os.path.exists(f"{P}/tmp/{x}"): os.remove(f"{P}/tmp/{x}")
if missing: print("H41GATE_INCOMPLETE", missing, flush=True)
elif stop: open(f"{P}/tmp/h40_stop", "w").write(json.dumps(R) + "\n"); print("H41GATE_STOP 확정 방식이 기본 유지보다 확실히 나쁨:", stop, json.dumps(R), flush=True)
else: open(f"{P}/tmp/h40_go", "w").write(json.dumps(R) + "\n"); print("H41GATE_GO", json.dumps(R), flush=True)
