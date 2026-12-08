"""design_tfgrpo.md §58-C3S 채점: 경험의 몫을 단계별로 (CPU, env ipeval, cwd $P/ipe, 문 T46_SCORE_OK). 정답 · IoU · 마스크 꺼내기 = tfz58_score.py 와 같음 (tfz46_lib.gt_of · rz · ours_masks, rag).
조건 = 확정 (score46_<B>_s2 rows 의 final) · z0 (C-3, 경험 없음) · z1 (1 단계 경험 · 사례만 뺌) · z2 (2 단계 경험만 뺌) — 네 조건이 다 있는 사진만 (k 를 적음). A4 도 같이.
짝 차 (gIoU 사진별, 묶음 부트스트랩 2,000 번 seed 0, 층 all · part · whole):
  전체 몫 = final − z0 · 1 단계 몫 (2 단계 경험 있을 때) = final − z1 · 2 단계 몫 (1 단계 경험 있을 때) = final − z2
  1 단계 몫 (2 단계 경험 없을 때) = z2 − z0 · 2 단계 몫 (1 단계 경험 없을 때) = z1 − z0 · 겹침 = (final − z1) − (z2 − z0) = final − z1 − z2 + z0. 조건 − A4 도.
고름 바뀐 사진 수 (확정과 다른 final 고름). python grpo_pipeline/tfz58_dec.py [--bench tfz2] → out/tfz58/c_stage.json, T58D 줄
(12-04 더함) 모든 짝 차에 cIoU 차 (dc, 같은 재표집 2,000 번 seed 0) · gIoU 와 방향이 다르면 dir_differs. final-a4 · z0-a4 = 표 1 A4-Agent 대비.
(12-04 더함, §58-사용자 결정 3) --a5: final = 확정 설정 2 단계 A5000 다시 (z58f5), A6000 확정은 final6 으로 같이 → 같은 GPU 끼리 몫 + A5000 − A6000 확정 차 · 고름 다른 수 → c_stage_a5[_bench].json"""
import json, os, sys, argparse, numpy as np
sys.path.insert(0, "grpo_pipeline"); import tfz46_lib as T, tfz58_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("--bench", default="tfz2,tfz3ra,tfz4umd"); ap.add_argument("--a5", action="store_true", help="§58-사용자 결정 3: final = 확정 설정 A5000 다시 (z58f5), A6000 확정 = final6"); a = ap.parse_args()
P = T.P; OUT = f"{P}/out/tfz58"; os.makedirs(OUT, exist_ok=True)
if not T.gate(): print("T58D_LOCKED", flush=True); sys.exit(9)
J = T.J; CONDS = ("z0", "z1", "z2") + (("f5",) if a.a5 else ())
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5)), I, U  # tfz46_score.py 60 줄
s51 = f"{P}/out/tfz51/strata_s2.json"; s51 = s51 if os.path.exists(s51) else f"{P}/out/tfz51/strata_s1.json"; ST = J(s51)["out"]
DIFF = {"전체 몫 final-z0": ("final", "z0"), "1단계 몫 (2단계 있음) final-z1": ("final", "z1"), "2단계 몫 (1단계 있음) final-z2": ("final", "z2"),
        "1단계 몫 (2단계 없음) z2-z0": ("z2", "z0"), "2단계 몫 (1단계 없음) z1-z0": ("z1", "z0"), "z1-a4": ("z1", "a4"), "z2-a4": ("z2", "a4"),
        "final-a4": ("final", "a4"), "z0-a4": ("z0", "a4")}  # (12-04 더함) 표 1 A4-Agent 대비 — gIoU 와 cIoU 짝 차 (dc · dc_ci, 같은 재표집), 방향 다르면 dir_differs
if a.a5: DIFF["A5000 확정 − A6000 확정 final-final6"] = ("final", "final6")
RES = dict(strata_src=os.path.basename(s51), a5=a.a5)
for B in a.bench.split(","):
    f2 = f"{P}/out/tfz46/score46_{B}_s2.json"; R = J(f2 if os.path.exists(f2) else f"{P}/out/tfz46/score46_{B}_s1.json")["rows"]; X = T.bundle(B); CH = T.chunk_of(B); PH = ST[B]["photos"]
    FC = {}; rows = {}; changed = {c: 0 for c in CONDS}; vs5 = {c: 0 for c in ("z0", "z1", "z2")}; same_pick_iou_off = 0
    for x in X:
        i = x["id"]; ch = CH[i]
        for c in CONDS:
            if (ch, c) not in FC:
                fp = f"{P}/test_pools/{ch}/z58{c}/final58.json"; FC[(ch, c)] = J(fp)["rows"] if os.path.exists(fp) else None
        if any(FC[(ch, c)] is None or i not in FC[(ch, c)] for c in CONDS): continue
        g, _ = T.gt_of(B, x); GH, GW = g.shape; r0 = R[i]; row = dict(group=r0["group"], st=[PH[i][0]] if PH[i][0] in ("part", "whole") else [], final=r0["final"], a4=r0["a4"])
        for c in CONDS:
            f = FC[(ch, c)][i]; om, _ = T.ours_masks(ch, i, f); v, I_, U_ = rag(T.rz(om["final"], GH, GW), g); row[c] = dict(iou=v, I=I_, U=U_); changed[c] += f["final"] != r0["pick"]["final"]
        if a.a5:  # final = A5000 확정 (f5), final6 = A6000 확정 (score46)
            same_pick_iou_off += (FC[(ch, "f5")][i]["final"] == r0["pick"]["final"]) and abs(row["f5"]["iou"] - r0["final"]["iou"]) > 1e-6
            for c in ("z0", "z1", "z2"): vs5[c] += FC[(ch, c)][i]["final"] != FC[(ch, "f5")][i]["final"]
            row["final6"] = row["final"]; row["final"] = row.pop("f5")
        rows[i] = row
    ids = sorted(rows); o = dict(k=len(ids), n_total=len(X), chunks_done=sorted({c for (c, k), v in FC.items() if all(FC.get((c, q)) is not None for q in CONDS)}), pick_differs_from_final=changed)
    if a.a5: o.update(pick_differs_from_f5=vs5, same_pick_iou_mismatch=same_pick_iou_off)
    if ids:
        tab = {}; dif = {}
        for s in ("all", "part", "whole"):
            S = [i for i in ids if s == "all" or s in rows[i]["st"]]
            if not S: continue
            bt = L.Boot([rows[i]["group"] for i in S]); t = dict(n=len(S), n_groups=bt.ng)
            for k in ("final", "z0", "z1", "z2", "a4") + (("final6",) if a.a5 else ()):
                gm, gci = bt.mean([rows[i][k]["iou"] for i in S]); cm, cci = bt.ratio([rows[i][k]["I"] for i in S], [rows[i][k]["U"] for i in S])
                t[k] = dict(gIoU=L.r4(gm), gIoU_ci=[L.r4(v) for v in gci], cIoU=L.r4(cm), cIoU_ci=[L.r4(v) for v in cci] if cci else None)
            tab[s] = t; dif[s] = {}
            for nm, (u, w) in DIFF.items():
                d = [rows[i][u]["iou"] - rows[i][w]["iou"] for i in S]; e, ci = bt.mean(d); dif[s][nm] = dict(d=L.r4(e), ci=[L.r4(v) for v in ci], better05=sum(v > .05 for v in d), worse05=sum(v < -.05 for v in d))
                ec, cc = bt.ratio_combo([(1, [rows[i][u]["I"] for i in S], [rows[i][u]["U"] for i in S]), (-1, [rows[i][w]["I"] for i in S], [rows[i][w]["U"] for i in S])])
                dif[s][nm].update(dc=L.r4(ec), dc_ci=[L.r4(v) for v in cc] if cc else None, dir_differs=bool(e * ec < 0))
            d = [rows[i]["final"]["iou"] - rows[i]["z1"]["iou"] - rows[i]["z2"]["iou"] + rows[i]["z0"]["iou"] for i in S]; e, ci = bt.mean(d); dif[s]["겹침 final-z1-z2+z0"] = dict(d=L.r4(e), ci=[L.r4(v) for v in ci])
            IU = lambda k: ([rows[i][k]["I"] for i in S], [rows[i][k]["U"] for i in S]); ec, cc = bt.ratio_combo([(1, *IU("final")), (-1, *IU("z1")), (-1, *IU("z2")), (1, *IU("z0"))])
            dif[s]["겹침 final-z1-z2+z0"].update(dc=L.r4(ec), dc_ci=[L.r4(v) for v in cc] if cc else None, dir_differs=bool(e * ec < 0))
        o.update(table=tab, diff=dif)
        for s in tab: print("T58D", B, s, json.dumps({k: (v["gIoU"], v["cIoU"]) for k, v in tab[s].items() if isinstance(v, dict)}), json.dumps({k: (v["d"], v["ci"], v.get("dc"), v.get("dc_ci"), "방향 다름" if v.get("dir_differs") else "") for k, v in dif[s].items()}, ensure_ascii=False), flush=True)
    print("T58D", B, "k", o["k"], "/", o["n_total"], "고름이 확정과 다름", changed, *(("A5000 확정과 다름", vs5, "같은 고름인데 IoU 다름", same_pick_iou_off) if a.a5 else ()), flush=True); RES[B] = o
fo = f"{OUT}/c_stage{'_a5' if a.a5 else ''}{'' if a.bench == 'tfz2,tfz3ra,tfz4umd' else '_' + a.bench.replace(',', '_')}.json"; json.dump(RES, open(fo, "w"), ensure_ascii=False, indent=1); print("T58D_END", fo, flush=True)
