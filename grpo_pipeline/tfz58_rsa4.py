"""(12-06 저녁, 사용자 "다시 쌓은 경험으로 돌린 test 에서 Ours(seed) − A4-Agent") tfz58_rstest.py 를 글자 그대로 옮기고 A4 (score46 rows 의 a4 = 표 1 의 A4, 저장된 사진별 IoU · I · U) 를 조건에 더한 판.
짝 차 = conf − a4 · r1 − a4 · r2 − a4 · z2 − a4 (+ 원래 다섯 개: rs_test.json 과 같은지 대조용). 출력 out/tfz58/rs_a4.json, RSA4 줄. 새 예측 없음 (seed · 확정 · z2 는 저장된 고름 + 풀 마스크를 같은 꺼내기로 채점).
원본 머리말: design_tfgrpo.md §58-RS test 채점 (CPU, env ipeval, cwd $P/ipe, 문 = tfz46_lib.gate). 정답 · IoU · 마스크 꺼내기 = tfz58_dec.py 와 같음.
조건 (1 단계 = 확정 t41 그대로, 2 단계만): z2 (빈 L = 2 단계 경험 없음, A5000) · conf (확정 L, A5000: z58f5 가 있으면 그것, 없으면 t41/gpu41.txt 가 모두 A5000 인 조각의 확정 final (score46 rows)) ·
  r1 · r2 (다시 쌓은 L, z58r1 · z58r2). seed 는 그 벤치마크 모든 조각이 끝났을 때만 넣음 (아니면 k 만 적음). seed STOP 이면 몫 = 0 (적기만).
몫 = conf − z2 (확정 몫) · r1 − z2 · r2 − z2, 확정과의 차 = r1 − conf · r2 − conf. 사진별 짝 차, 영상 단위 부트스트랩 2,000 번 seed 0 (층마다 그 층 사진의 영상), gIoU + cIoU (Boot.ratio_combo).
층 = 전체 · 부위 (out/tfz51/strata_s2.json 의 part, tfz58_dec 와 같음). 판정 (몫, 전체 층 gIoU): 구간 아래 끝 > 0 → "재현됨", 아니면 "재현 안 됨 (0 걸침 / 반대 방향)".
python grpo_pipeline/tfz58_rstest.py [--bench tfz2,tfz4umd,tfz3ra] → out/tfz58/rs_test.json, RST 줄"""
import json, os, sys, argparse, numpy as np
sys.path.insert(0, "grpo_pipeline"); import tfz46_lib as T, tfz58_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("--bench", default="tfz2,tfz4umd,tfz3ra"); a = ap.parse_args()
P = T.P; OUT = f"{P}/out/tfz58"; os.makedirs(OUT, exist_ok=True)
if not T.gate(): print("RSA4_LOCKED", flush=True); sys.exit(9)
J = T.J
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5)), I, U  # tfz46_score.py 60 줄
s51 = f"{P}/out/tfz51/strata_s2.json"; s51 = s51 if os.path.exists(s51) else f"{P}/out/tfz51/strata_s1.json"; ST = J(s51)["out"]
DIFF = {"확정 몫 conf-z2": ("conf", "z2"), "s1 몫 r1-z2": ("r1", "z2"), "s2 몫 r2-z2": ("r2", "z2"), "r1-conf": ("r1", "conf"), "r2-conf": ("r2", "conf"),
        "conf-a4": ("conf", "a4"), "r1-a4": ("r1", "a4"), "r2-a4": ("r2", "a4"), "z2-a4": ("z2", "a4")}  # (12-06 저녁) A4 대비 넷
SHARE_K = ("확정 몫 conf-z2", "s1 몫 r1-z2", "s2 몫 r2-z2")
def verdict(ci): return None if not ci else ("재현됨" if ci[0] > 0 else ("재현 안 됨 (반대 방향)" if ci[1] < 0 else "재현 안 됨 (0 걸침)"))
def fin58(ch, c): fp = f"{P}/test_pools/{ch}/z58{c}/final58.json"; return J(fp)["rows"] if os.path.exists(fp) else None
def gpu41(ch):
    fp = f"{P}/test_pools/{ch}/t41/gpu41.txt"
    if not os.path.exists(fp): return None
    t = open(fp).read(); return "A5000" if "A5000" in t and "A6000" not in t else ("A6000" if "A6000" in t and "A5000" not in t else "섞임")
RES = dict(strata_src=os.path.basename(s51))
for B in a.bench.split(","):
    f2 = f"{P}/out/tfz46/score46_{B}_s2.json"; R = J(f2 if os.path.exists(f2) else f"{P}/out/tfz46/score46_{B}_s1.json")["rows"]; X = T.bundle(B); CH = T.chunk_of(B); PH = ST[B]["photos"]
    chs = sorted({CH[x["id"]] for x in X}); FC = {(ch, c): fin58(ch, c) for ch in chs for c in ("z2", "f5", "r1", "r2")}
    confsrc = {ch: ("f5" if FC[(ch, "f5")] is not None else ("t41" if gpu41(ch) == "A5000" else None)) for ch in chs}
    stop = {k: os.path.exists(f"{OUT}/rs/{B}/s{k[1]}/STOP58.json") for k in ("r1", "r2")}
    seeds = [k for k in ("r1", "r2") if all(FC[(ch, k)] is not None for ch in chs)]
    o = dict(n_total=len(X), conf_source=confsrc, gpu41={ch: gpu41(ch) for ch in chs}, seed_stop=stop, seeds_done=seeds,
             seed_chunks_done={k: sum(FC[(ch, k)] is not None for ch in chs) for k in ("r1", "r2")}, n_chunks=len(chs))
    if any(v is None for v in confsrc.values()) or any(FC[(ch, "z2")] is None for ch in chs):
        print("RSA4", B, "확정 (A5000) 또는 z2 가 빠진 조각 있음", confsrc, flush=True); o["skipped"] = "conf/z2 빠짐"; RES[B] = o; continue
    conds = ["conf", "z2"] + seeds + ["a4"]; rows = {}; pd = {f"{k} vs conf": 0 for k in seeds}; pd.update({f"{k} vs z2": 0 for k in seeds}); pd["conf vs z2"] = 0
    for x in X:
        i = x["id"]; ch = CH[i]; g, _ = T.gt_of(B, x); GH, GW = g.shape; r0 = R[i]
        row = dict(group=r0["group"], st=[PH[i][0]] if PH[i][0] in ("part", "whole") else []); pick = {}
        row["a4"] = dict(iou=r0["a4"]["iou"], I=r0["a4"]["I"], U=r0["a4"]["U"])  # (12-06 저녁) 표 1 의 A4 (score46 rows)
        for c in conds:
            if c == "a4": continue
            if c == "conf" and confsrc[ch] == "t41": row[c] = dict(iou=r0["final"]["iou"], I=r0["final"]["I"], U=r0["final"]["U"]); pick[c] = r0["pick"]["final"]; continue
            f = FC[(ch, "f5" if c == "conf" else c)][i]; om, _ = T.ours_masks(ch, i, f); v, I_, U_ = rag(T.rz(om["final"], GH, GW), g); row[c] = dict(iou=v, I=I_, U=U_); pick[c] = f["final"]
        for k in seeds: pd[f"{k} vs conf"] += pick[k] != pick["conf"]; pd[f"{k} vs z2"] += pick[k] != pick["z2"]
        pd["conf vs z2"] += pick["conf"] != pick["z2"]; rows[i] = row
    ids = sorted(rows); o.update(k=len(ids), pick_differs=pd, table={}, diff={})
    for s in ("all", "part"):
        Ss = [i for i in ids if s == "all" or s in rows[i]["st"]]
        if not Ss: continue
        bt = L.Boot([rows[i]["group"] for i in Ss]); t = dict(n=len(Ss), n_groups=bt.ng)
        for c in conds:
            gm, gci = bt.mean([rows[i][c]["iou"] for i in Ss]); cm, cci = bt.ratio([rows[i][c]["I"] for i in Ss], [rows[i][c]["U"] for i in Ss])
            t[c] = dict(gIoU=L.r4(gm), gIoU_ci=[L.r4(v) for v in gci], cIoU=L.r4(cm), cIoU_ci=[L.r4(v) for v in cci] if cci else None)
        o["table"][s] = t; o["diff"][s] = {}
        for nm, (u, w) in DIFF.items():
            if u not in conds or w not in conds: continue
            d = [rows[i][u]["iou"] - rows[i][w]["iou"] for i in Ss]; e, ci = bt.mean(d)
            ec, cc = bt.ratio_combo([(1, [rows[i][u]["I"] for i in Ss], [rows[i][u]["U"] for i in Ss]), (-1, [rows[i][w]["I"] for i in Ss], [rows[i][w]["U"] for i in Ss])])
            x_ = dict(d=L.r4(e), ci=[L.r4(v) for v in ci], dc=L.r4(ec), dc_ci=[L.r4(v) for v in cc] if cc else None, dir_differs=bool(e * ec < 0) if ec is not None else None,
                      better05=sum(v > .05 for v in d), worse05=sum(v < -.05 for v in d))
            if nm in SHARE_K and s == "all": x_["verdict"] = verdict(x_["ci"])
            o["diff"][s][nm] = x_
        print("RSA4", B, s, "n", len(Ss), json.dumps({c: (t[c]["gIoU"], t[c]["cIoU"]) for c in conds}),
              json.dumps({k: (v["d"], v["ci"], v["dc"], v["dc_ci"], v.get("verdict", ""), "방향 다름" if v["dir_differs"] else "") for k, v in o["diff"][s].items()}, ensure_ascii=False), flush=True)
    print("RSA4", B, "k", len(ids), "/", len(X), "확정 출처", confsrc, "seed 끝", seeds, "STOP", stop, "고름 다름", pd, flush=True); RES[B] = o
fo = f"{OUT}/rs_a4{'' if a.bench == 'tfz2,tfz4umd,tfz3ra' else '_' + a.bench.replace(',', '_')}.json"; json.dump(RES, open(fo, "w"), ensure_ascii=False, indent=1); print("RSA4_END", fo, flush=True)
