"""design_tfgrpo.md §56 채점: AffordanceVLM-7B · LISA-7B-v1 test 예측 (lmrun.py → out/lmu/<모델>/<B>/<id>.json · .png) 을 1 차 채점과 같은 코드로.
정답 · IoU = tfz46_lib.gt_of (정답 > 0) · tfz46_score.rag (I / (U + 1e-5), 둘 다 비면 1) · 예측을 정답 크기로 최근접 맞춤 (tfz46_lib.rz). no_pred · oom · error = 빈 마스크 (A4 와 같은 처리).
부분집합 (결과 보기 전 고정) = 두 모델이 모두 끝낸 사진 (둘 다 json 있음). 벤치마크마다 따로.
줄: affvlm · lisa (여기서 셈) · a4 (A4-Agent) · final (Ours) · keep (기본 후보) = 1 차 채점 사진별 값 (out/tfz46/score46_<B>_s2 있으면 s2, 없으면 s1 의 rows).
층: all · part · whole = §51 규칙 (out/tfz51/strata_s2 있으면 s2, 없으면 s1 의 photos[id][0]; 정답 빈 사진 · 물체 마스크 없음은 all 에만).
표 · 영상 단위 부트스트랩 (2,000 번, seed 0) · 짝 차 = tfz51_strata.py (= tfz46_score.py 78–111 줄) 그대로, 부분집합의 사진 · 영상 묶음으로. 짝 차 = final − affvlm · final − lisa · final − a4.
대조: lmfig (§53) 이 같은 모델 · 설정으로 그린 사진이 부분집합에 있으면 그 IoU (out/tfz52/slides3_only3_results_affvlm_lisa.json) 와 같은지.
--tag 가 있으면 그 벤치마크만 (umd = tfz4umd) → out/tfz55/lm_score_<tag>.json. 없으면 둘 다 → out/tfz55/lm_score.json. T55 줄."""
import json, os, sys, argparse, random, collections, numpy as np
from PIL import Image
sys.path.insert(0, "grpo_pipeline"); import tfz46_lib as T
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default=""); ap.add_argument("--models", default="affvlm,lisa"); ap.add_argument("--suffix", default=""); a = ap.parse_args()  # §58-C1: --models affvlm_val,lisa_val (검증 형식) · --tag 3doi
P = T.P; LM = f"{P}/out/lmu"; os.makedirs(f"{P}/out/tfz55", exist_ok=True)
if not T.gate(): print("T55_LOCKED", flush=True); sys.exit(9)
def r4(x): return None if x is None else round(float(x), 4)
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5)), I, U  # tfz46_score.py 60 줄
MODELS = tuple(a.models.split(",")); BS = {"umd": ["tfz4umd"], "ra": ["tfz3ra"], "3doi": ["tfz2"], "": ["tfz4umd", "tfz3ra"]}[a.tag]
LMFIG = {}
_f = f"{P}/out/tfz52/slides3_only3_results_affvlm_lisa.json"
if os.path.exists(_f):
    for r in (T.J(_f).get("figs") or T.J(_f).get("records") or []):
        if isinstance(r, dict) and "id" in r and "iou" in r: LMFIG[(r.get("bench"), str(r["id"]))] = r["iou"]
BN = {"tfz4umd": "UMD", "tfz3ra": "ReasonAff", "tfz2": "3DOI"}
OUT = {}
for B in BS:
    X = {x["id"]: x for x in T.bundle(B)}; order = sorted(X); random.Random(0).shuffle(order)
    done = {m: {i for i in order if os.path.exists(f"{LM}/{m}/{B}/{i}.json")} for m in MODELS}
    ids = [i for i in order if all(i in done[m] for m in MODELS)]; prefix = 0
    while prefix < len(order) and all(order[prefix] in done[m] for m in MODELS): prefix += 1  # 12-02 고침: 모델 이름을 affvlm · lisa 로 박아 둬서 --models affvlm_val,lisa_val 에서 KeyError (내 실수)
    print("T55", B, "끝낸 수", {m: len(done[m]) for m in MODELS}, "둘 다", len(ids), "Random(0) 앞에서부터 이어진 수", prefix, flush=True)
    if not ids: OUT[B] = dict(k=0); continue
    f2 = f"{P}/out/tfz46/score46_{B}_s2.json"; S = T.J(f2 if os.path.exists(f2) else f"{P}/out/tfz46/score46_{B}_s1.json"); rows0 = S["rows"]
    s51 = f"{P}/out/tfz51/strata_s2.json"; s51 = s51 if os.path.exists(s51) else f"{P}/out/tfz51/strata_s1.json"; PH = T.J(s51)["out"][B]["photos"]
    LN = list(MODELS) + [k for k in ("a4", "final", "keep") if all(k in rows0[i] for i in ids)]
    rows = {}; st = collections.Counter(); secs = collections.defaultdict(list)
    for i in ids:
        x = X[i]; g, _ = T.gt_of(B, x); GH, GW = g.shape; r = dict(group=rows0[i]["group"], st51=[PH[i][0]] if PH[i][0] in ("part", "whole") else [])
        for m in MODELS:
            mt = T.J(f"{LM}/{m}/{B}/{i}.json"); st[f"{m}:{mt['status']}"] += 1; secs[m].append(mt["sec"]); mp = f"{LM}/{m}/{B}/{i}.png"
            pm = (np.array(Image.open(mp).convert("L")) > 0) if (mt["status"] == "ok" and os.path.exists(mp)) else np.zeros((GH, GW), bool)
            v, I_, U_ = rag(T.rz(pm, GH, GW), g); r[m] = dict(iou=v, I=I_, U=U_)
        for k in LN:
            if k not in MODELS: r[k] = rows0[i][k]
        rows[i] = r
    # --- 셈 (tfz51_strata.py 그대로 = tfz46_score.py 78–111 줄, 사진 · 영상 묶음 = 부분집합) ---
    GR = collections.defaultdict(list); [GR[rows[i]["group"]].append(i) for i in ids]; GK = sorted(GR)
    rng = np.random.default_rng(0); DRAWS = [rng.choice(len(GK), len(GK)) for _ in range(2000)]
    gidx = np.array([GK.index(rows[i]["group"]) for i in ids]); WG = np.stack([np.bincount(dr, minlength=len(GK)) for dr in DRAWS])[:, gidx].astype(np.float64)
    rng2 = np.random.default_rng(0); WP = np.stack([np.bincount(rng2.choice(len(ids), len(ids)), minlength=len(ids)) for _ in range(2000)]).astype(np.float64)
    SUBS = ["all"] + sorted({s for i in ids for s in rows[i]["st51"]}); inS = lambda i, s: s == "all" or s in rows[i]["st51"]
    MASK = {s: np.array([inS(i, s) for i in ids]) for s in SUBS}
    def vec(k, key): return np.array([rows[i][k][key] if k in rows[i] else np.nan for i in ids], np.float64)
    def pct(v): v = v[np.isfinite(v)]; return [r4(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) else None
    def bmean(x, sub, W=None):
        W = WG if W is None else W; m = MASK[sub] & np.isfinite(x); w = W[:, m]; den = w.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"): return pct(np.where(den > 0, (w @ x[m]) / den, np.nan))
    def bratio(I, U, sub):
        m = MASK[sub] & np.isfinite(I); w = WG[:, m]; den = w @ U[m]
        with np.errstate(invalid="ignore", divide="ignore"): return pct(np.where(den > 0, (w @ I[m]) / den, np.nan))
    def gmean(k, xs, key="iou"): xs = [i for i in xs if k in rows[i]]; return float(np.mean([rows[i][k][key] for i in xs])) if xs else None
    def cmean(k, xs, I="I", U="U"): xs = [i for i in xs if k in rows[i]]; u = sum(rows[i][k][U] for i in xs); return (sum(rows[i][k][I] for i in xs) / u) if u else None
    TAB = {}
    for s in SUBS:
        S_ = [i for i in ids if inS(i, s)]; t = dict(n=len(S_), n_groups=len({rows[i]["group"] for i in S_}))
        for k in LN:
            Sk = [i for i in S_ if k in rows[i]]
            t[k] = dict(n=len(Sk), gIoU=r4(gmean(k, Sk)), gIoU_ci=bmean(vec(k, "iou"), s), cIoU=r4(cmean(k, Sk)), cIoU_ci=bratio(vec(k, "I"), vec(k, "U"), s))
        TAB[s] = t
    def comp(k1, k2):
        out = {}; dv = vec(k1, "iou") - vec(k2, "iou")
        for s in SUBS:
            S_ = [i for i in ids if inS(i, s) and k1 in rows[i] and k2 in rows[i]]; d = [rows[i][k1]["iou"] - rows[i][k2]["iou"] for i in S_]
            if not S_: continue
            out[s] = dict(n=len(S_), d=r4(np.mean(d)), ci=bmean(dv, s), ci_photo=bmean(dv, s, WP),
                          dc=r4((cmean(k1, S_) or 0) - (cmean(k2, S_) or 0)), win=sum(v > 0 for v in d), lose=sum(v < 0 for v in d), better05=sum(v > .05 for v in d), worse05=sum(v < -.05 for v in d),
                          recovered=sum(rows[i][k2]["iou"] < .5 <= rows[i][k1]["iou"] for i in S_), lost=sum(rows[i][k2]["iou"] >= .5 > rows[i][k1]["iou"] for i in S_))
        return out
    CMP = {f"final-{k}": comp("final", k) for k in list(MODELS) + ["a4"] if k in LN}
    chk = [dict(id=i, model=m, here=r4(rows[i][m]["iou"]), lmfig=r4(LMFIG[(BN[B], i)][m])) for i in ids if (BN[B], i) in LMFIG for m in MODELS if m in LMFIG[(BN[B], i)]]
    OUT[B] = dict(k=len(ids), prefix=prefix, n_total=len(order), done={m: len(done[m]) for m in MODELS}, n_groups=len(GK), lines=LN, strata_src=os.path.basename(s51), a4_src=os.path.basename(f2) if os.path.exists(f2) else f"score46_{B}_s1.json",
                  status=dict(st), sec_mean={m: r4(np.mean(secs[m])) for m in MODELS}, table=TAB, comp=CMP, lmfig_check=chk, lmfig_same=all(c["here"] == c["lmfig"] for c in chk) if chk else None)
    for s in SUBS: print("T55", B, s, json.dumps({k: (TAB[s][k]["n"], TAB[s][k]["gIoU"], TAB[s][k]["cIoU"]) for k in LN}), json.dumps({c: (v[s]["d"], v[s]["ci"]) for c, v in CMP.items() if s in v}), flush=True)
    print("T55", B, "상태", dict(st), "lmfig 대조", chk, flush=True)
fn = f"{P}/out/tfz55/lm_score{'_' + a.tag if a.tag else ''}{'_' + a.suffix if a.suffix else ''}.json"; json.dump(OUT, open(fn, "w"), ensure_ascii=False, indent=1); print("T55_END", fn, flush=True)
