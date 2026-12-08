"""design_tfgrpo.md §58-B2 채점: Evol-SAM3 (evo58_run.py) test 예측 — tfz49_s3a_score.py (SAM3 Agent 채점) 와 같은 정답 · IoU · 영상 단위 붓스트랩 (CPU, env ipeval, cwd $P/ipe, 문 = tfz46_lib.gate).
부분집합 (결과 보기 전 고정): 벤치마크마다 evo58_run 과 같은 순서 (id 정렬 → random.Random(0).shuffle) 의 앞에서부터 meta.json 이 이어서 있는 데까지 = k 장 (--upto N 이면 앞 N 장까지만). 실패 · 마스크 없음 = 빈 마스크.
같은 k 장에서 확정 · 기본 유지 · v1 · A4 (2 차 채점 파일 a4 가 있을 때) 줄 = 1 차 채점 사진별 값 (score46_<B>_s2 있으면 s2, 없으면 s1 rows). SAM3 Agent (a4test/s3a) 가 그 k 장을 다 끝냈으면 s3a 줄도 (같은 방식으로 채점).
차: 확정 − Evol · A4 − Evol · SAM3 Agent − Evol (사진별 차, 영상 단위 95 %, 2,000 번, seed 0). 출력 out/evo58/score[_upto<N>].json, T58E 줄.
python grpo_pipeline/evo58_score.py [--upto 200]"""
import json, os, sys, random, argparse, collections, numpy as np
from PIL import Image
sys.path.insert(0, "grpo_pipeline"); import tfz46_lib as T
ap = argparse.ArgumentParser(); ap.add_argument("--upto", type=int, default=0); ap.add_argument("--root", default=""); a = ap.parse_args()
P = T.P; R0 = a.root or f"{P}/a4test/evo58"; RS = f"{P}/a4test/s3a"; OD = f"{P}/out/evo58"; os.makedirs(OD, exist_ok=True)
if not T.gate(): print("T58E_LOCKED", flush=True); sys.exit(9)
def r4(x): return None if x is None else round(float(x), 4)
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5)), I, U  # tfz46_score.py 60 줄
def pred(root, B, i, GH, GW):
    mt = json.load(open(f"{root}/{B}/{i}/meta.json")); mp = f"{root}/{B}/{i}/mask.png"
    m = (np.array(Image.open(mp).convert("L")) > 0) if (mt["status"] == "ok" and os.path.exists(mp)) else np.zeros((GH, GW), bool); return mt, m
OUT = dict(upto=a.upto, root=R0)
for B in ("tfz3ra", "tfz4umd", "tfz2"):
    X = {x["id"]: x for x in T.bundle(B)}; ids = sorted(X); random.Random(0).shuffle(ids); k = 0; lim = a.upto if a.upto > 0 else len(ids)
    while k < min(lim, len(ids)) and os.path.exists(f"{R0}/{B}/{ids[k]}/meta.json"): k += 1
    if k == 0: OUT[B] = dict(k=0); print("T58E", B, "k 0", flush=True); continue
    sub = ids[:k]; f2 = f"{P}/out/tfz46/score46_{B}_s2.json"; S = T.J(f2 if os.path.exists(f2) else f"{P}/out/tfz46/score46_{B}_s1.json"); rows = S["rows"]
    has_s3a = all(os.path.exists(f"{RS}/{B}/{i}/meta.json") for i in sub)
    lines = ["evo"] + [ln for ln in ("final", "keep", "v1", "a4") if all(ln in rows[i] for i in sub)] + (["s3a"] if has_s3a else [])  # tfz49 와 같은 줄 (없는 줄은 뺌)
    R = {}; meta = []
    for i in sub:
        x = X[i]; g, _ = T.gt_of(B, x); GH, GW = g.shape; mt, m = pred(R0, B, i, GH, GW); meta.append(mt)
        v, I_, U_ = rag(T.rz(m, GH, GW), g); r = dict(group=rows[i]["group"], st=rows[i]["st"], evo=dict(iou=v, I=I_, U=U_))
        for ln in ("final", "keep", "v1", "a4"):
            if ln in lines: r[ln] = rows[i][ln]
        if has_s3a: _, m3 = pred(RS, B, i, GH, GW); v3, I3, U3 = rag(T.rz(m3, GH, GW), g); r["s3a"] = dict(iou=v3, I=I3, U=U3)
        R[i] = r
    GR = collections.defaultdict(list); [GR[R[i]["group"]].append(i) for i in sub]; GK = sorted(GR)
    rng = np.random.default_rng(0); DR = [rng.choice(len(GK), len(GK)) for _ in range(2000)]
    gidx = np.array([GK.index(R[i]["group"]) for i in sub]); WG = np.stack([np.bincount(dr, minlength=len(GK)) for dr in DR])[:, gidx].astype(np.float64)
    SUBS = ["all"] + sorted({s for i in sub for s in R[i]["st"]}); MASK = {s: np.array([s == "all" or s in R[i]["st"] for i in sub]) for s in SUBS}
    vec = lambda ln, key: np.array([R[i][ln][key] for i in sub], np.float64)
    def pct(v): return [r4(q) for q in np.percentile(v[np.isfinite(v)], [2.5, 97.5])]
    def bmean(x, s): w = WG[:, MASK[s]]; return pct((w @ x[MASK[s]]) / np.maximum(w.sum(1), 1e-9))
    def bratio(I, U, s): w = WG[:, MASK[s]]; return pct((w @ I[MASK[s]]) / np.maximum(w @ U[MASK[s]], 1e-9))
    TAB = {}
    for s in SUBS:
        m = MASK[s]; TAB[s] = dict(n=int(m.sum()))
        for ln in lines:
            I, U, v = vec(ln, "I"), vec(ln, "U"), vec(ln, "iou"); TAB[s][ln] = dict(gIoU=r4(v[m].mean()), gIoU_ci=bmean(v, s), cIoU=r4(I[m].sum() / max(1, U[m].sum())), cIoU_ci=bratio(I, U, s))
    CMP = {}
    for a_ in [ln for ln in ("final", "a4", "s3a") if ln in lines]:
        dv = vec(a_, "iou") - vec("evo", "iou"); CMP[f"{a_}-evo"] = {s: dict(n=int(MASK[s].sum()), d=r4(dv[MASK[s]].mean()), ci=bmean(dv, s), better05=int((dv[MASK[s]] > .05).sum()), worse05=int((dv[MASK[s]] < -.05).sum())) for s in SUBS}
    st = collections.Counter(mt["status"] for mt in meta); secs = [mt["sec"] for mt in meta]; calls = [mt.get("llm_calls") or 0 for mt in meta]
    OUT[B] = dict(k=k, n_total=len(ids), n_groups=len(GK), lines=lines, table=TAB, comp=CMP, status=dict(st), sec_mean=r4(np.mean(secs)), sec_median=r4(np.median(secs)), llm_calls_mean=r4(np.mean(calls)),
                  peak_reserved_gib_max=max([mt.get("peak_reserved_gib") or 0 for mt in meta]), coord_conv=sorted({str(mt.get("coord_conv")) for mt in meta}), a4_source="s2" if os.path.exists(f2) else "s1")
    print("T58E", B, json.dumps({kk: OUT[B][kk] for kk in ("k", "n_total", "status", "sec_mean", "llm_calls_mean", "peak_reserved_gib_max")}, ensure_ascii=False), json.dumps(TAB["all"], ensure_ascii=False), json.dumps({c: v["all"] for c, v in CMP.items()}, ensure_ascii=False), flush=True)
fo = f"{OD}/score{'_upto' + str(a.upto) if a.upto else ''}.json"; json.dump(OUT, open(fo, "w"), ensure_ascii=False, indent=1); print("T58E_END", fo, flush=True)
