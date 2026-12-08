"""design_tfgrpo.md §58-C3 · C4 채점 (CPU, env ipeval, cwd $P/ipe, 문 T46_SCORE_OK). 1 차 채점과 같은 정답 · IoU (tfz46_lib.gt_of · rz · rag) · 같은 마스크 꺼내기 (tfz46_lib.ours_masks 의 final).
조건 고름 = test_pools/<조각>/z58<cond>/final58.json. 비교 줄 = score46_<B>_s2 (없으면 s1) rows 의 final (확정) · a4 (A4-Agent) · keep (기본 후보).
층: all · part · whole = tfz51 strata_s2 (없으면 s1) photos[id][0] ("정답이 부위인 사진만" = part). 끝난 조각의 사진만 (k 를 적음).
짝 차 = 조건 − final · 조건 − a4 (사진별, 묶음 부트스트랩 2,000 번 seed 0) + cIoU 차 · 고름이 확정과 다른 사진 수.
python grpo_pipeline/tfz58_score.py --cond z0|x → out/tfz58/c_<cond>.json, T58S 줄"""
import json, os, sys, collections, argparse, numpy as np
sys.path.insert(0, "grpo_pipeline"); import tfz46_lib as T, tfz58_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("--cond", required=True, choices=["z0", "x"]); ap.add_argument("--bench", default="tfz2,tfz4umd,tfz3ra"); a = ap.parse_args()
P = T.P; OUT = f"{P}/out/tfz58"; os.makedirs(OUT, exist_ok=True)
if not T.gate(): print("T58S_LOCKED", flush=True); sys.exit(9)
J = T.J
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5)), I, U  # tfz46_score.py 60 줄
s51 = f"{P}/out/tfz51/strata_s2.json"; s51 = s51 if os.path.exists(s51) else f"{P}/out/tfz51/strata_s1.json"; ST = J(s51)["out"]
RES = dict(cond=a.cond, strata_src=os.path.basename(s51))
for B in a.bench.split(","):
    f2 = f"{P}/out/tfz46/score46_{B}_s2.json"; R = J(f2 if os.path.exists(f2) else f"{P}/out/tfz46/score46_{B}_s1.json")["rows"]; X = T.bundle(B); CH = T.chunk_of(B); PH = ST[B]["photos"]
    FC = {}; rows = {}; same = 0
    for x in X:
        i = x["id"]; ch = CH[i]
        if ch not in FC:
            fp = f"{P}/test_pools/{ch}/z58{a.cond}/final58.json"; FC[ch] = J(fp)["rows"] if os.path.exists(fp) else None
        if FC[ch] is None or i not in FC[ch]: continue
        f = FC[ch][i]; om, _ = T.ours_masks(ch, i, f); g, _ = T.gt_of(B, x); GH, GW = g.shape; v, I_, U_ = rag(T.rz(om["final"], GH, GW), g)
        r0 = R[i]; same += f["final"] == r0["pick"]["final"]
        rows[i] = dict(group=r0["group"], st=[PH[i][0]] if PH[i][0] in ("part", "whole") else [], cond=dict(iou=v, I=I_, U=U_), **{k: r0[k] for k in ("final", "a4", "keep") if k in r0})
    ids = sorted(rows); o = dict(k=len(ids), n_total=len(X), chunks_done=sorted(c for c, v in FC.items() if v is not None), same_pick_as_final=same)
    if ids:
        tab = {}; dif = {}
        for s in ("all", "part", "whole"):
            S = [i for i in ids if s == "all" or s in rows[i]["st"]]
            if not S: continue
            bt = L.Boot([rows[i]["group"] for i in S]); t = dict(n=len(S), n_groups=bt.ng)
            for k in ("cond", "final", "a4", "keep"):
                if all(k in rows[i] for i in S):
                    gm, gci = bt.mean([rows[i][k]["iou"] for i in S]); cm, cci = bt.ratio([rows[i][k]["I"] for i in S], [rows[i][k]["U"] for i in S])
                    t[k] = dict(gIoU=L.r4(gm), gIoU_ci=[L.r4(v) for v in gci], cIoU=L.r4(cm), cIoU_ci=[L.r4(v) for v in cci] if cci else None)
            tab[s] = t; dif[s] = {}
            for k in ("final", "a4"):
                if all(k in rows[i] for i in S):
                    d = [rows[i]["cond"]["iou"] - rows[i][k]["iou"] for i in S]; e, ci = bt.mean(d)
                    dc = sum(rows[i]["cond"]["I"] for i in S) / max(1, sum(rows[i]["cond"]["U"] for i in S)) - sum(rows[i][k]["I"] for i in S) / max(1, sum(rows[i][k]["U"] for i in S))
                    dif[s][f"cond-{k}"] = dict(d=L.r4(e), ci=[L.r4(v) for v in ci], dc=L.r4(dc), better05=sum(v > .05 for v in d), worse05=sum(v < -.05 for v in d))
        o.update(table=tab, diff=dif)
        for s in tab: print("T58S", a.cond, B, s, json.dumps({k: (v["gIoU"], v["cIoU"]) for k, v in tab[s].items() if isinstance(v, dict)}), json.dumps({k: (v["d"], v["ci"]) for k, v in dif[s].items()}), flush=True)
    print("T58S", a.cond, B, "k", o["k"], "/", o["n_total"], "고름 확정과 같음", same, flush=True); RES[B] = o
json.dump(RES, open(f"{OUT}/c_{a.cond}.json", "w"), ensure_ascii=False, indent=1); print("T58S_END", a.cond, flush=True)
