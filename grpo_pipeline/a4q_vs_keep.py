"""A4-Agent (Thinker = Qwen3.5-27B, 장면 생성 없음) vs 우리 기본 유지 · J2 — 새 RAGNet 확인용 200 (설계 묶음). CPU 1, env ipeval, cwd $P/ipe.
A4 = out/a4/evalq_full.json rows (a4q_eval.py: 정답 > 0, I / (U + 1e-5)). 기본 유지 · J2 = tfz_vc2_eval.py (iii) 와 같은 정의 (tfz2 groups_val_J2k5 · run_J2k5/val_3).
차이 = 사진별 A4 − 상대 평균, 구간 = 영상 (photo.json group) 단위 bootstrap 2000, seed 0. 층 = tool == handle → 부위.
손실 = 상대 ≥ 0.5 → A4 < 0.5, 고침 = 반대. 주의: 후보 IoU (cands iou) 와 A4 IoU 는 계산 해상도가 다를 수 있음 (작은 차이).
python grpo_pipeline/a4q_vs_keep.py → out/a4/vs_keep_full.json, A4Q_VSKEEP 줄"""
import json, os, collections, numpy as np
P = os.environ["AFF_ROOT"]; O = f"{P}/out/tfz2"
E = json.load(open(f"{P}/out/a4/evalq_full.json")); A = {r["id"]: r["iou"] for r in E["rows"]}
PH = json.load(open(f"{O}/photo.json")); G = {g["id"]: g for g in json.load(open(f"{O}/groups_val_J2k5.json"))}; R = json.load(open(f"{O}/run_J2k5/val_3.json"))
ids = sorted(A); miss = [i for i in ids if i not in G or i not in R]
def keep(i):
    g = G[i]; dc = next((c for c in g["cands"] if "3" in c["srcs"]), None); cs = sorted(g["cands"], key=lambda c: c["cid"])
    return dc["iou"] if dc is not None else (cs[0]["iou"] if cs else PH[i]["empty_iou"])
ids = [i for i in ids if i not in miss]
VAL = {"기본 유지": {i: keep(i) for i in ids}, "J2": {i: R[i]["iou"] for i in ids}, "v1": {i: PH[i]["v1"] for i in ids}}
st = {i: "part" if PH[i]["tool"] == "handle" else "whole" for i in ids}; GR = collections.defaultdict(list); [GR[PH[i]["group"]].append(i) for i in ids]
def boot(f, B=2000):
    GK = sorted(GR); rng = np.random.default_rng(0); vs = []
    for _ in range(B):
        xs = [i for gk in rng.choice(GK, len(GK)) for i in GR[gk]]; v = f(xs)
        if v is not None: vs.append(v)
    return [round(float(x), 4) for x in np.percentile(vs, [2.5, 97.5])] if vs else None
OUT = dict(n=len(ids), missing=len(miss), videos=len(GR), A4={s_: round(float(np.mean([A[i] for i in ids if s_ == "all" or st[i] == s_])), 4) for s_ in ("all", "part", "whole")})
for k, v in VAL.items():
    d = {}
    for s_ in ("all", "part", "whole"):
        f = lambda xs, s_=s_: (float(np.mean([A[i] - v[i] for i in xs if s_ == "all" or st[i] == s_])) if any(s_ == "all" or st[i] == s_ for i in xs) else None)
        sub = [i for i in ids if s_ == "all" or st[i] == s_]
        d[s_] = dict(n=len(sub), ref=round(float(np.mean([v[i] for i in sub])), 4), diff=round(f(sub), 4), ci=boot(f),
                     better=sum(A[i] - v[i] > .05 for i in sub), worse=sum(A[i] - v[i] < -.05 for i in sub),
                     ref_ok=sum(v[i] >= .5 for i in sub), lost=sum(v[i] >= .5 > A[i] for i in sub), ref_bad=sum(v[i] < .5 for i in sub), fixed=sum(v[i] < .5 <= A[i] for i in sub))
    OUT[f"A4 − {k}"] = d
json.dump(OUT, open(f"{P}/out/a4/vs_keep_full.json", "w"), ensure_ascii=False, indent=1)
print("A4Q_VSKEEP", json.dumps(OUT, ensure_ascii=False), flush=True)
