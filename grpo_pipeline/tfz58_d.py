"""design_tfgrpo.md §58-D (사용자 2026-12-02 "D. 밀린 확인" 2 · 3) — 저장 기록 + 정답만 (새 예측 없음), CPU, env ipeval, cwd $P/ipe, 문 T46_SCORE_OK.
D-2: UMD test 에서 경험용 (umd4_exp) 도구의 쌍을 뺀 나머지 (+ 참고: 개발용 umd4_val 도구도 뺀 것) 로 final · a4 · keep · brex 의 gIoU · cIoU + 구간, 짝 차 final − a4 · final − keep.
     도구 = id 의 앞 두 조각 (<도구>_<번호>, 예: knife_06). 사진별 값 = out/tfz46/score46_tfz4umd_s2.json (없으면 s1) rows (1 차 · 2 차 채점과 같은 값).
D-3: 3DOI 물체 전체 층 (rows st 에 whole) 에서 final IoU < a4 IoU − 0.05 인 사진을 갈래로 (첫째로 맞는 것):
     ① final ≥ 0.5 (둘 다 맞음) ② 풀 최고 < 0.5 ③ 보기 5 개 최고 < 0.5 ④ J2 고름 < 0.5 ⑤ J2 고름 ≥ 0.5 · final < 0.5. 함께: 보기에 "Whole object" 표시가 있었는지.
python grpo_pipeline/tfz58_d.py → out/tfz58/d2.json · d3.json, T58D 줄"""
import json, os, sys, collections, numpy as np
sys.path.insert(0, "grpo_pipeline"); import tfz46_lib as T, tfz58_lib as L
P = T.P; OUT = f"{P}/out/tfz58"; os.makedirs(OUT, exist_ok=True)
if not T.gate(): print("T58D_LOCKED", flush=True); sys.exit(9)
J = T.J
def rows_of(B):
    f2 = f"{P}/out/tfz46/score46_{B}_s2.json"; f = f2 if os.path.exists(f2) else f"{P}/out/tfz46/score46_{B}_s1.json"; return J(f)["rows"], os.path.basename(f)
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5))  # tfz46_score.py 60 줄
tool = lambda s: "_".join(os.path.basename(s).split("_")[:2])
# ---------------- D-2 ----------------
R, src = rows_of("tfz4umd"); TB = f"{P}/out/tfx/bundles"
EXP = {tool(x["image"]) for x in J(f"{TB}/umd4_exp.json")}; DEV = {tool(x["image"]) for x in J(f"{TB}/umd4_val.json")}
ids = sorted(R); TT = {i: tool(i) for i in ids}; ALLT = set(TT.values())
SUB = {"all": ids, "excl_exp": [i for i in ids if TT[i] not in EXP], "excl_exp_dev": [i for i in ids if TT[i] not in EXP | DEV]}
LN = [k for k in ("final", "a4", "keep", "brex") if all(k in R[i] for i in ids)]
D2 = dict(src=src, n_tools_test=len(ALLT), exp_tools=len(EXP), exp_tools_in_test=len(EXP & ALLT), dev_tools=len(DEV), dev_tools_in_test=len(DEV & ALLT), exp_dev_union_in_test=len((EXP | DEV) & ALLT), sub={})
for s, S in SUB.items():
    if not S: D2["sub"][s] = dict(n=0); continue
    bt = L.Boot([R[i]["group"] for i in S]); o = dict(n=len(S), n_groups=bt.ng, n_tools=len({TT[i] for i in S}), lines={}, diff={})
    for k in LN:
        g, gci = bt.mean([R[i][k]["iou"] for i in S]); c, cci = bt.ratio([R[i][k]["I"] for i in S], [R[i][k]["U"] for i in S])
        o["lines"][k] = dict(gIoU=L.r4(g), gIoU_ci=[L.r4(v) for v in gci], cIoU=L.r4(c), cIoU_ci=[L.r4(v) for v in cci])
    for k in ("a4", "keep"):
        if k in LN:
            d = [R[i]["final"]["iou"] - R[i][k]["iou"] for i in S]; e, ci = bt.mean(d)
            o["diff"][f"final-{k}"] = dict(d=L.r4(e), ci=[L.r4(v) for v in ci], better05=sum(v > .05 for v in d), worse05=sum(v < -.05 for v in d))
    D2["sub"][s] = o
    print("T58D D2", s, json.dumps(dict(n=o["n"], tools=o["n_tools"], **{k: (v["gIoU"], v["cIoU"]) for k, v in o["lines"].items()}, **{k: (v["d"], v["ci"]) for k, v in o["diff"].items()}), ensure_ascii=False), flush=True)
json.dump(D2, open(f"{OUT}/d2.json", "w"), ensure_ascii=False, indent=1)
# ---------------- D-3 ----------------
B = "tfz2"; R3, src3 = rows_of(B); X = {x["id"]: x for x in T.bundle(B)}; F = T.final41(B); CH = T.chunk_of(B)
W = [i for i in sorted(R3) if "whole" in R3[i]["st"]]; BAD = [i for i in W if R3[i]["final"]["iou"] < R3[i]["a4"]["iou"] - .05]
GCACHE, PCACHE = {}, {}
def groups_of(ch):
    if ch not in GCACHE: GCACHE[ch] = {g["id"]: g for g in J(f"{P}/out/t41_{ch}/groups_val_J2k5.json")}
    return GCACHE[ch]
def photo_of(ch):
    if ch not in PCACHE: PCACHE[ch] = J(f"{P}/out/{ch}/photo_test.json")
    return PCACHE[ch]
CAT = collections.Counter(); per = {}; LAB = collections.Counter()
for i in BAD:
    ch = CH[i]; f = F[i]; g = groups_of(ch)[i]; ph = photo_of(ch)[i]; gt, _ = T.gt_of(B, X[i]); GH, GW = gt.shape
    z = np.load(f"{P}/out/{ch}/pool/{i}.npz"); H, Wd = [int(v) for v in z["shape"]]; M = T.unp(z["masks"], H, Wd)
    pidx = [n for n, q in enumerate(ph["pool"]) if q["layer"] <= 4]
    piou = {n: rag(T.rz(M[n], GH, GW), gt) for n in pidx}
    oiou = {c["cid"]: piou.get(c["pool_idx"], rag(T.rz(M[c["pool_idx"]], GH, GW), gt)) for c in g["cands"]}
    bp = max(piou.values(), default=0.0); b5 = max(oiou.values(), default=0.0); fi = R3[i]["final"]["iou"]; ji = R3[i]["j2"]["iou"]; ai = R3[i]["a4"]["iou"]
    whole_lab = any(c.get("label") == "Whole object" for c in g["cands"]); whole_ok = any(c.get("label") == "Whole object" and oiou[c["cid"]] >= .5 for c in g["cands"])
    c_ = ("1_both_ok" if fi >= .5 else "2_pool_none" if bp < .5 else "3_lost_before5" if b5 < .5 else "4_stage1_missed" if ji < .5 else "5_stage2_dropped")
    CAT[c_] += 1; LAB[(c_, whole_lab)] += 1
    per[i] = dict(cat=c_, final=L.r4(fi), a4=L.r4(ai), j2=L.r4(ji), best_pool=L.r4(bp), best5=L.r4(b5), whole_label=whole_lab, whole_label_ok=whole_ok, has_default=f["default"] is not None,
                  final_is_default=f["final"] == f["default"], j2_is_default=f["j2"] == f["default"], n_opts=len(g["cands"]), group=R3[i]["group"])
D3 = dict(src=src3, n_whole=len(W), n_bad=len(BAD), cats=dict(sorted(CAT.items())), whole_label_by_cat={f"{k[0]}|{'표시있음' if k[1] else '표시없음'}": v for k, v in sorted(LAB.items())},
          extra=dict(stage2_dropped_default_kept=sum(1 for v in per.values() if v["cat"] == "5_stage2_dropped" and v["final_is_default"]),
                     stage1_missed_j2_is_default=sum(1 for v in per.values() if v["cat"] == "4_stage1_missed" and v["j2_is_default"]),
                     whole_label_ok_but_not_picked=sum(1 for v in per.values() if v["whole_label_ok"] and v["cat"] in ("4_stage1_missed", "5_stage2_dropped"))),
          photos=per)
json.dump(D3, open(f"{OUT}/d3.json", "w"), ensure_ascii=False, indent=1)
print("T58D D3", json.dumps({k: D3[k] for k in ("n_whole", "n_bad", "cats", "whole_label_by_cat", "extra")}, ensure_ascii=False), flush=True)
print("T58D_END", flush=True)
