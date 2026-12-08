"""design_tfgrpo.md §41-3a A4 온도 민감도 비교 (CPU, env ipeval, cwd $P/ipe). 개발용 (3DOI ragnet2val 200, 설계 묶음이라 정답을 봐도 됨).
지금 = out/a4/evalq_full.json (temperature 0.7 · max_tokens 8192) · 새 = out/a4/evalq_t0.json (temperature 1e-6 · repetition_penalty 1.05 · max_tokens 1280). 같은 채점 (a4q_eval.py).
칸: 전체 · 부위 · 물체 전체 평균 (gIoU), 새 − 지금 사진별 차 [영상 단위 95 %, 붓스트랩 2,000 seed 0, 영상 = tfz2 photo.json group], 좋아짐 / 나빠짐 (±0.05) · 되찾음 / 잃음 (0.5), 실패 수,
1280 에서 잘린 사진 수 (a4t0_patch 기록의 finish_reason == "length" 인 요청이 하나라도 있는 사진) · 출력 토큰 수 중앙값 · 최대.
미리 정한 규칙 (사용자): 새 − 지금 전체 ≥ +0.01 → 사용자가 정함 (A4 test 보류 유지, A4TEMP_DECIDE). 아니면 온도 0.7 유지 → $P/tmp/a4t_resume_ok 쓰고 $P/tmp/a4t_yield 지움 (A4TEMP_RESUME).
python grpo_pipeline/a4temp_cmp.py --log <finish jsonl> → out/a4/a4temp_cmp.json, A4TEMP 줄"""
import json, os, argparse, collections, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--log", required=True); ap.add_argument("--no-gate", action="store_true"); a = ap.parse_args()
P = os.environ.get("T36_P", os.environ["AFF_ROOT"])
A = {r["id"]: r for r in json.load(open(f"{P}/out/a4/evalq_full.json"))["rows"]}; Bn = {r["id"]: r for r in json.load(open(f"{P}/out/a4/evalq_t0.json"))["rows"]}
PH = json.load(open(f"{P}/out/tfz2/photo.json")); assert set(A) == set(Bn) and len(A) == 200, (len(A), len(Bn))
ids = sorted(A); GR = collections.defaultdict(list); [GR[PH[i]["group"]].append(i) for i in ids]
LG = [json.loads(l) for l in open(a.log)] if os.path.exists(a.log) else []
cut = sorted({x["dir"] for x in LG if x["finish"] == "length"}); ntok = [x["ntok"] for x in LG if x.get("ntok") is not None]
GK = sorted(GR); rng = np.random.default_rng(0); DR = [rng.choice(GK, len(GK)) for _ in range(2000)]
def tab(sub):
    S = [i for i in ids if sub == "all" or A[i]["st"] == sub]; d = [Bn[i]["iou"] - A[i]["iou"] for i in S]; inS = set(S); vs = []
    for dr in DR:
        xs = [Bn[i]["iou"] - A[i]["iou"] for g in dr for i in GR[g] if i in inS]
        if xs: vs.append(float(np.mean(xs)))
    return dict(n=len(S), now_t07=round(float(np.mean([A[i]["iou"] for i in S])), 4), new_t0=round(float(np.mean([Bn[i]["iou"] for i in S])), 4), d=round(float(np.mean(d)), 4),
                ci=[round(float(q), 4) for q in np.percentile(vs, [2.5, 97.5])], better=sum(x > .05 for x in d), worse=sum(x < -.05 for x in d),
                recovered=sum(A[i]["iou"] < .5 <= Bn[i]["iou"] for i in S), lost=sum(A[i]["iou"] >= .5 > Bn[i]["iou"] for i in S),
                failed_now=sum(A[i]["status"] in ("failed", "missing") for i in S), failed_new=sum(Bn[i]["status"] in ("failed", "missing") for i in S),
                truncated_1280=sum(i in cut for i in S))
OUT = dict(n_groups=len(GR), table={s: tab(s) for s in ("all", "part", "whole")}, truncated_1280_photos=len(cut), truncated_ids=cut, n_requests=len(LG),
           out_tokens=dict(median=float(np.median(ntok)) if ntok else None, max=max(ntok) if ntok else None, ge_1280=sum(t >= 1280 for t in ntok)))
D = OUT["table"]["all"]["d"]; OUT["rule"] = "새 − 지금 전체 ≥ +0.01 → 사용자가 정함, 아니면 0.7 유지 · 보류 조각 다시"; OUT["decision"] = "user_decides" if D >= 0.01 else "keep_t07_resume"
json.dump(OUT, open(f"{P}/out/a4/a4temp_cmp.json", "w"), ensure_ascii=False, indent=1)
print("A4TEMP", json.dumps({k: v for k, v in OUT.items() if k != "truncated_ids"}, ensure_ascii=False), flush=True)
if a.no_gate: pass
elif D >= 0.01: print("A4TEMP_DECIDE 새 설정이 +0.01 이상 — A4 test 보류 유지, 사용자 결정", flush=True)
else:
    open(f"{P}/tmp/a4t_resume_ok", "w").write(json.dumps(dict(d=D, rule=OUT["rule"])) + "\n")
    if os.path.exists(f"{P}/tmp/a4t_yield"): os.remove(f"{P}/tmp/a4t_yield")
    print("A4TEMP_RESUME 온도 0.7 유지 — a4t_resume_ok 씀 · a4t_yield 지움", flush=True)
