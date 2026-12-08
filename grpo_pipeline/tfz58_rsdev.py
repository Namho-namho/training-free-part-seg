"""design_tfgrpo.md §58-RS 개발용 채점 (CPU, env ipeval, cwd $P/ipe). 개발용이라 정답 봄. 결과 전 고정한 셈 그대로.
조건 = a (확정 L, j44c) · n (빈 L) · r1 · r2 (다시 쌓은 L) — tfz58_a2.py score 가 쓴 사진별 최종 고름 out/tfz58/a2picks_<B>.json.
마스크: 고름 → 풀 마스크 (pool npz, part_dev 후보 pool_idx; "J2" = j2_pick, 그것이 없으면 빈 마스크; None = 빈 마스크). 정답 = tfz_prep.py 와 같은 읽기 (풀 해상도로 줄임).
  다시 센 IoU (tfz_prep.rag) 가 part_dev 의 값 (후보 iou · j2_iou · empty_iou) 과 1e-4 넘게 다르면 RSD_STOP (rc 4).
층 = 전체 · 정답이 부위인 사진만: 3DOI = part_dev st, UMD · ReasonAff = tfz51_strata.objinfo 와 같은 규칙을 개발용 덤프 out/bench/<B>ragnet/dump 에 (정답 원래 크기; 정답 빈 · 물체 마스크 없음은 층에서 뺌).
몫 (사진별 짝 차, 영상 단위 부트스트랩 2,000 번 seed 0, 층마다 그 층 사진의 영상으로 — tfz58_dec.py 와 같음): 확정 몫 a − n · s1 몫 r1 − n · s2 몫 r2 − n · r1 − a · r2 − a.
  gIoU 차 + 구간, cIoU 차 (ΣI/ΣU, 같은 재표집, Boot.ratio_combo) + 구간, 방향 다름, 0.05 넘게 좋아짐 / 나빠짐, 고름 다른 사진 수.
  판정 (몫만, 전체 층 gIoU): 구간 아래 끝 > 0 → "재현됨", 아니면 "재현 안 됨 (0 걸침)" / "재현 안 됨 (반대 방향)" (위 끝 < 0). 부위 층 · cIoU 는 값만.
python grpo_pipeline/tfz58_rsdev.py [--bench tfz2,tfz4umd,tfz3ra] → out/tfz58/rs_dev.json, RSD 줄"""
import json, os, sys, argparse, numpy as np
from PIL import Image
sys.path.insert(0, "grpo_pipeline"); import tfz58_lib as L, tfz_ds, comb_lib as CL
ap = argparse.ArgumentParser(); ap.add_argument("--bench", default="tfz2,tfz4umd,tfz3ra"); a = ap.parse_args()
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); J = lambda p: json.load(open(p)); OUT = f"{P}/out/tfz58"; os.makedirs(OUT, exist_ok=True)
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5)), I, U  # tfz_prep.py 21 줄 + I · U
def rz(m, H, W): return m if m.shape == (H, W) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0  # tfz_prep.py 25 줄
def gt_full(tag, s):  # tfz_prep.py 26–27 줄 (th = 0), 원래 크기
    if tfz_ds.cfg(tag)["rag"]: x = np.array(Image.open(s["gt"])); return (x[..., 0] if x.ndim == 3 else x) > 0
    return tfz_ds.gt_raw(s, tag, 0)
COV, SHARE = 0.9, 0.5  # tfz51_strata.py
def objinfo(dp, g):  # tfz51_strata.objinfo 와 같은 규칙 (덤프 경로만 개발용)
    if not os.path.exists(dp): return None
    z = np.load(dp)
    if "obj" not in z.files or z["obj"].size == 0: return None
    H, W = [int(v) for v in z["shape"]]; om = CL.unp(z["obj"], H, W); inst = CL.instances(om, np.asarray(z["obj_scores"]))
    GH, GW = g.shape; ms = [m for m in (rz(om[i], GH, GW) for i in inst) if m.any()]
    if not ms: return None
    gs = max(1, int(g.sum())); rec = [(int((g & m).sum()) / int(m.sum()), int((g & m).sum()) / gs) for m in ms]
    k = max(range(len(rec)), key=lambda j: (rec[j][0] >= COV and rec[j][1] >= SHARE, rec[j][0])); return bool(rec[k][0] >= COV and rec[k][1] >= SHARE)
DIFF = {"확정 몫 a-n": ("a", "n"), "s1 몫 r1-n": ("r1", "n"), "s2 몫 r2-n": ("r2", "n"), "r1-a": ("r1", "a"), "r2-a": ("r2", "a")}
SHARE_K = ("확정 몫 a-n", "s1 몫 r1-n", "s2 몫 r2-n")
def verdict(ci): return None if not ci else ("재현됨" if ci[0] > 0 else ("재현 안 됨 (반대 방향)" if ci[1] < 0 else "재현 안 됨 (0 걸침)"))
RES = {}
for B in a.bench.split(","):
    pf = f"{OUT}/a2picks_{B}.json"
    if not os.path.exists(pf): print("RSD", B, "고름 파일 없음", flush=True); continue
    PK = J(pf); conds = [c for c in ("a", "n", "r1", "r2") if c in PK]
    for k in ("r1", "r2"):
        if os.path.exists(f"{P}/out/tfz58/rs/{B}/s{k[1]}/STOP58.json"): print("RSD", B, k, "seed STOP — 경험 없음, 몫 = 0 으로 보고", flush=True)
    if "a" not in conds or "n" not in conds: print("RSD", B, "a · n 이 다 있어야 함", conds, flush=True); continue
    AC = f"{P}/out/j44c_{B}"; PT = {r["id"]: r for r in J(f"{AC}/vcheck36/part_dev.json")}; ids = sorted(PK["a"]); assert set(ids) == set(PT), (B, len(ids), len(PT))
    S = {x["id"]: x for x in J(f"{P}/out/tfx/bundles/{tfz_ds.cfg(B)['bn']}_val.json")}; POOL = os.path.realpath(f"{AC}/pool")
    rows = {}; bad = []; nst = {"part": 0, "whole": 0, "gt_empty": 0, "noobj": 0}
    for n_, i in enumerate(ids):
        r = PT[i]; z = np.load(f"{POOL}/{i}.npz"); H, W = [int(v) for v in z["shape"]]; gf = gt_full(B, S[i]); g = rz(gf, H, W)
        used = {}
        def mask(c):
            if c == "J2": c = r["j2_pick"]
            if c is None: return np.zeros((H, W), bool)
            pi = int(r["cands"][str(c)]["pool_idx"])
            if pi not in used: used[pi] = CL.unp(z["masks"][[pi]], H, W)[0]
            return used[pi]
        def ref(c): return r["j2_iou"] if c == "J2" else (r["cands"][str(c)]["iou"] if c is not None else r["empty_iou"])  # tfz58_a2 val()
        row = dict(group=r["group"])
        for c in conds:
            pk = PK[c][i]; v, I_, U_ = rag(mask(pk), g); row[c] = dict(iou=v, I=I_, U=U_, pick=pk)
            if abs(v - ref(pk)) > 1e-4: bad.append((c, i, pk, round(v, 5), round(ref(pk), 5)))
        if B == "tfz2": st = r["st"]
        elif not gf.any(): st = "gt_empty"
        else: w = objinfo(f"{P}/out/bench/{B}ragnet/dump/{i}.npz", gf); st = "noobj" if w is None else ("whole" if w else "part")
        row["st"] = st; nst[st] += 1; rows[i] = row
        if n_ % 50 == 0: print("RSD_PROG", B, n_, flush=True)
    if bad: print("RSD_STOP", B, "다시 센 IoU 가 part_dev 와 다름", len(bad), bad[:5], flush=True); sys.exit(4)
    o = dict(n=len(ids), conds=conds, strata_count=nst, table={}, diff={}, pick_differs={})
    for c in conds:
        if c != "a": o["pick_differs"][f"{c} vs a"] = sum(rows[i][c]["pick"] != rows[i]["a"]["pick"] for i in ids)
        if c not in ("a", "n"): o["pick_differs"][f"{c} vs n"] = sum(rows[i][c]["pick"] != rows[i]["n"]["pick"] for i in ids)
    for s in ("all", "part"):
        Ss = [i for i in ids if s == "all" or rows[i]["st"] == "part"]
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
            x = dict(d=L.r4(e), ci=[L.r4(v) for v in ci], dc=L.r4(ec), dc_ci=[L.r4(v) for v in cc] if cc else None, dir_differs=bool(e * ec < 0) if ec is not None else None,
                     better05=sum(v > .05 for v in d), worse05=sum(v < -.05 for v in d))
            if nm in SHARE_K and s == "all": x["verdict"] = verdict(x["ci"])
            o["diff"][s][nm] = x
        print("RSD", B, s, "n", len(Ss), json.dumps({c: (t[c]["gIoU"], t[c]["cIoU"]) for c in conds}),
              json.dumps({k: (v["d"], v["ci"], v["dc"], v["dc_ci"], v.get("verdict", ""), "방향 다름" if v["dir_differs"] else "") for k, v in o["diff"][s].items()}, ensure_ascii=False), flush=True)
    print("RSD", B, "층 수", nst, "고름 다름", o["pick_differs"], flush=True); RES[B] = o
fo = f"{OUT}/rs_dev{'' if a.bench == 'tfz2,tfz4umd,tfz3ra' else '_' + a.bench.replace(',', '_')}.json"; json.dump(RES, open(fo, "w"), ensure_ascii=False, indent=1); print("RSD_END", fo, flush=True)
