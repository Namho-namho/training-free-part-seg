"""design_tfgrpo.md §58-B2 채점: VASA (Qwen3.5) test 예측 — tfz49_s3a_score.py (SAM3 Agent 채점) 와 같은 코드 · 규칙 (CPU, env ipeval, cwd $P/ipe, 문 = tfz46_lib.gate).
부분집합 (결과 보기 전 고정): 벤치마크마다 vas58_run.py 와 같은 순서 (id 정렬 → random.Random(0).shuffle) 의 앞에서부터 meta.json 이 이어서 있는 데까지 = k 장 (--cap 이 있으면 k ≤ cap). 실패 · 마스크 없음 = 빈 마스크.
같은 k 장에서 확정 · A4 (있을 때) · 기본 유지 · v1 줄 = 1 차 채점 사진별 값 (score46_<B>_s2 있으면 s2, 없으면 s1 rows). 그 k 장이 모두 SAM3 Agent (a4test/s3a) 에도 있으면 s3a 줄도 (같은 셈).
차: 확정 − VASA · A4 − VASA (사진별 차, 영상 단위 95 %, 2,000 번, seed 0). 출력 out/tfz58/vas_score.json, T58V 줄."""
import json, os, sys, random, argparse, collections, numpy as np
from PIL import Image
sys.path.insert(0, "grpo_pipeline"); import tfz46_lib as T
ap = argparse.ArgumentParser(); ap.add_argument("--cap", type=int, default=0); a = ap.parse_args()
P = T.P; R0 = f"{P}/a4test/vas"; RS = f"{P}/a4test/s3a"; os.makedirs(f"{P}/out/tfz58", exist_ok=True)
if not T.gate(): print("T58V_LOCKED", flush=True); sys.exit(9)
def r4(x): return None if x is None else round(float(x), 4)
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5)), I, U
def pred_iou(root, B, i, GH, GW, g):  # tfz49_s3a_score.py 와 같은 읽기
    mt = json.load(open(f"{root}/{B}/{i}/meta.json")); mp = f"{root}/{B}/{i}/mask.png"
    m = (np.array(Image.open(mp).convert("L")) > 0) if (mt["status"] == "ok" and os.path.exists(mp)) else np.zeros((GH, GW), bool)
    v, I_, U_ = rag(T.rz(m, GH, GW), g); return dict(iou=v, I=I_, U=U_), mt
OUT = {}
for B in ("tfz3ra", "tfz4umd", "tfz2"):
    X = {x["id"]: x for x in T.bundle(B)}; ids = sorted(X); random.Random(0).shuffle(ids); k = 0
    while k < len(ids) and (a.cap <= 0 or k < a.cap) and os.path.exists(f"{R0}/{B}/{ids[k]}/meta.json"): k += 1
    if k == 0: OUT[B] = dict(k=0); print("T58V", B, "k 0", flush=True); continue
    sub = ids[:k]; f2 = f"{P}/out/tfz46/score46_{B}_s2.json"; S = T.J(f2 if os.path.exists(f2) else f"{P}/out/tfz46/score46_{B}_s1.json"); rows = S["rows"]
    with_s3a = all(os.path.exists(f"{RS}/{B}/{i}/meta.json") for i in sub)
    lines = ["vas"] + [ln for ln in ("final", "keep", "v1", "a4") if all(ln in rows[i] for i in sub)] + (["s3a"] if with_s3a else [])  # tfz49: final · keep · v1 늘 + a4 있을 때
    R = {}; meta = []
    for i in sub:
        x = X[i]; g, _ = T.gt_of(B, x); GH, GW = g.shape; vr, mt = pred_iou(R0, B, i, GH, GW, g); meta.append(mt)
        r = dict(group=rows[i]["group"], st=rows[i]["st"], vas=vr)
        for ln in ("final", "keep", "v1", "a4"):
            if ln in lines: r[ln] = rows[i][ln]
        if with_s3a: r["s3a"] = pred_iou(RS, B, i, GH, GW, g)[0]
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
        dv = vec(a_, "iou") - vec("vas", "iou"); CMP[f"{a_}-vas"] = {s: dict(n=int(MASK[s].sum()), d=r4(dv[MASK[s]].mean()), ci=bmean(dv, s), better05=int((dv[MASK[s]] > .05).sum()), worse05=int((dv[MASK[s]] < -.05).sum())) for s in SUBS}
    st = collections.Counter(mt["status"] for mt in meta); te = collections.Counter(str(mt.get("termination")) for mt in meta); secs = [mt["sec"] for mt in meta]
    OUT[B] = dict(k=k, n_total=len(ids), n_groups=len(GK), lines=lines, table=TAB, comp=CMP, status=dict(st), termination=dict(te), sec_mean=r4(np.mean(secs)), sec_median=r4(np.median(secs)),
                  llm_calls_mean=r4(np.mean([mt.get("llm_calls") or 0 for mt in meta])), workers=dict(collections.Counter(mt.get("worker", "?").rsplit("_", 1)[0] for mt in meta)), a4_source="s2" if os.path.exists(f2) else "s1")
    print("T58V", B, json.dumps({kk: OUT[B][kk] for kk in ("k", "n_total", "status", "sec_mean", "llm_calls_mean")}, ensure_ascii=False), json.dumps(TAB["all"], ensure_ascii=False), json.dumps({c: v["all"] for c, v in CMP.items()}, ensure_ascii=False), flush=True)
json.dump(OUT, open(f"{P}/out/tfz58/vas_score.json", "w"), ensure_ascii=False, indent=1); print("T58V_END", flush=True)
