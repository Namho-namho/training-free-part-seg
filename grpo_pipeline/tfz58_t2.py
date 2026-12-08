"""design_tfgrpo.md §58-표 표 2 (사용자 2026-12-04 "표 2 에 Ours (경험 없음) 줄 추가, 비교군마다 확정 − 비교군 · 경험 없음 − 비교군 두 짝 차와 구간") 채점 (CPU, env ipeval, cwd $P/ipe, 문 = tfz46_lib.gate).
사진 = 벤치마크마다 id 정렬 → random.Random(0).shuffle → 앞 --cap (300) 장 (s3a_run · vas58_run · evo58_run 과 같은 순서).
비교군 = SAM3 Agent (a4test/s3a) · VASA (a4test/vas) · Evol-SAM3 (a4test/evo58). 읽기 · 실패 · 마스크 없음 = 빈 마스크 = tfz49_s3a_score · vas58_score · evo58_score 와 같음.
비교군마다 k = 그 순서의 앞에서부터 meta.json 이 이어서 있는 장 수 (≤ cap) → 그 k 장에서:
  줄 = 비교군 · Ours (확정 = score46_<B>_s2 (없으면 s1) rows 의 final) · Ours (경험 없음 = C-3 z58z0 final58 고름 마스크, tfz58_dec.py 와 같은 꺼내기) · A4 (rows 에 있을 때),
  gIoU / cIoU 와 영상 단위 95 % (2,000 번, seed 0), 짝 차 = 확정 − 비교군 · 경험 없음 − 비교군 (사진별 gIoU 차, 같은 붓스트랩), 0.05 넘게 좋음 / 나쁨 수, 비교군 실패 수 (status ≠ ok).
  층 = all + rows 의 st (지금까지 비교군 채점과 같은 층).
경험 없음 고름이 없는 사진 (C-3 조각 빠짐) 이 있으면 멈춤 (C-3 는 15 조각 다 끝남).
(12-04 더함) 짝 차마다 cIoU 차 (dc = ΣI/ΣU 차, 같은 재표집 구간 dc_ci) · gIoU 와 방향이 다르면 dir_differs. A4-Agent 도 비교 대상 (a4, k = 앞 300 장 전부): 확정 − A4 · 경험 없음 − A4.
(12-06 더함, §58-C2) A4-Agent (Dreamer 있음) = 비교군 a4d (a4test/a4d, dr58_collect.py 꼴), 짝 차에 A4 (Dreamer 없음) − A4d 를 더함. 다른 비교군 칸은 그대로.
(12-06 저녁 더함, 사용자 "표 2 부위 칸의 ReasonAff · UMD 채우기") --s51: 층을 rows 의 st 대신 tfz51 strata (out/tfz51/strata_s2.json 의 part / whole, tfz58_rstest · tfz58_dec 와 같음) 로,
  Dreamer (a4d) 는 뺌 (진행 중), 출력 out/tfz58/t2_s51.json. --s51 없으면 예전과 같음.
python grpo_pipeline/tfz58_t2.py [--cap 300] [--bench tfz3ra,tfz4umd,tfz2] [--s51] → out/tfz58/t2.json (--s51 이면 t2_s51.json), T58T 줄"""
import json, os, sys, random, argparse, collections, numpy as np
from PIL import Image
sys.path.insert(0, "grpo_pipeline"); import tfz46_lib as T
ap = argparse.ArgumentParser(); ap.add_argument("--cap", type=int, default=300); ap.add_argument("--bench", default="tfz3ra,tfz4umd,tfz2"); ap.add_argument("--s51", action="store_true"); ap.add_argument("--keep-a4d", action="store_true"); a = ap.parse_args()  # (12-07) --keep-a4d: --s51 에서도 Dreamer 줄을 둠 → t2_s51_a4d.json
P = T.P; ROOT = {"s3a": f"{P}/a4test/s3a", "vas": f"{P}/a4test/vas", "evo": f"{P}/a4test/evo58", "a4d": f"{P}/a4test/a4d"}; OUTD = f"{P}/out/tfz58"; os.makedirs(OUTD, exist_ok=True)
if a.s51 and not a.keep_a4d: ROOT.pop("a4d")
if a.s51: ST51 = T.J(f"{P}/out/tfz51/strata_s2.json")["out"]  # (12-06 저녁) tfz51 층, Dreamer 뺌
if not T.gate(): print("T58T_LOCKED", flush=True); sys.exit(9)
def r4(x): return None if x is None else round(float(x), 4)
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5)), I, U  # tfz46_score.py 60 줄
def pred(root, B, i, GH, GW, g):  # tfz49_s3a_score · vas58_score · evo58_score 와 같은 읽기
    mt = json.load(open(f"{root}/{B}/{i}/meta.json")); mp = f"{root}/{B}/{i}/mask.png"
    m = (np.array(Image.open(mp).convert("L")) > 0) if (mt["status"] == "ok" and os.path.exists(mp)) else np.zeros((GH, GW), bool)
    v, I_, U_ = rag(T.rz(m, GH, GW), g); return dict(iou=v, I=I_, U=U_), mt
OUT = dict(cap=a.cap)
for B in a.bench.split(","):
    X = {x["id"]: x for x in T.bundle(B)}; ids = sorted(X); random.Random(0).shuffle(ids); ids = ids[:a.cap]
    K = {}
    for mth, root in ROOT.items():
        k = 0
        while k < len(ids) and os.path.exists(f"{root}/{B}/{ids[k]}/meta.json"): k += 1
        K[mth] = k
    kmax = max(K.values())
    if kmax == 0: OUT[B] = dict(k=K); print("T58T", B, "k", K, flush=True); continue
    f2 = f"{P}/out/tfz46/score46_{B}_s2.json"; rows = T.J(f2 if os.path.exists(f2) else f"{P}/out/tfz46/score46_{B}_s1.json")["rows"]; CH = T.chunk_of(B); FC = {}
    BASE = {}  # 사진마다 정답 · 확정 · 경험 없음 · A4 한 번만
    for i in ids[:kmax]:
        ch = CH[i]
        if ch not in FC: fp = f"{P}/test_pools/{ch}/z58z0/final58.json"; FC[ch] = T.J(fp)["rows"] if os.path.exists(fp) else {}
        assert i in FC[ch], ("경험 없음 고름 없음", B, ch, i)
        g, _ = T.gt_of(B, X[i]); GH, GW = g.shape; om, _ = T.ours_masks(ch, i, FC[ch][i]); v, I_, U_ = rag(T.rz(om["final"], GH, GW), g)
        BASE[i] = dict(g=g, group=rows[i]["group"], st=(([ST51[B]["photos"][i][0]] if ST51[B]["photos"][i][0] in ("part", "whole") else []) if a.s51 else rows[i]["st"]), final=rows[i]["final"], z0=dict(iou=v, I=I_, U=U_), **({"a4": rows[i]["a4"]} if "a4" in rows[i] else {}))
    OB = dict(k=K, n_total=len(X), a4_source="s2" if os.path.exists(f2) else "s1", methods={})
    K["a4"] = len(ids[:kmax]) if all("a4" in BASE[i] for i in ids[:kmax]) else 0; OB["k"] = K  # (12-04 더함) A4-Agent 도 같은 셈으로 (확정 − A4 · 경험 없음 − A4)
    for mth in list(ROOT) + ["a4"]:
        k = K[mth]; root = ROOT.get(mth)
        if k == 0: continue
        sub = ids[:k]; R = {}; meta = []
        for i in sub:
            b = BASE[i]; GH, GW = b["g"].shape
            if mth == "a4": pr, mt = b["a4"], dict(status="ok")  # A4 실패 = 이미 빈 마스크로 셈 (score46)
            else: pr, mt = pred(root, B, i, GH, GW, b["g"])
            meta.append(mt)
            R[i] = dict(group=b["group"], st=b["st"], X=pr, final=b["final"], z0=b["z0"], **({"a4": b["a4"]} if "a4" in b else {}))
        lines = ["X", "final", "z0"] + (["a4"] if mth != "a4" and all("a4" in R[i] for i in sub) else [])
        GR = collections.defaultdict(list); [GR[R[i]["group"]].append(i) for i in sub]; GK = sorted(GR); gi = {gk: n for n, gk in enumerate(GK)}
        rng = np.random.default_rng(0); DR = [rng.choice(len(GK), len(GK)) for _ in range(2000)]
        gidx = np.array([gi[R[i]["group"]] for i in sub]); WG = np.stack([np.bincount(dr, minlength=len(GK)) for dr in DR])[:, gidx].astype(np.float64)
        SUBS = ["all"] + sorted({s for i in sub for s in R[i]["st"]}); MASK = {s: np.array([s == "all" or s in R[i]["st"] for i in sub]) for s in SUBS}
        vec = lambda ln, key: np.array([R[i][ln][key] for i in sub], np.float64)
        def pct(v): v = v[np.isfinite(v)]; return [r4(q) for q in np.percentile(v, [2.5, 97.5])]
        def bmean(x, s): w = WG[:, MASK[s]]; return pct((w @ x[MASK[s]]) / np.maximum(w.sum(1), 1e-9))
        def bratio(I, U, s): w = WG[:, MASK[s]]; return pct((w @ I[MASK[s]]) / np.maximum(w @ U[MASK[s]], 1e-9))
        def bratio_diff(I1, U1, I2, U2, s): w = WG[:, MASK[s]]; m = MASK[s]; return pct((w @ I1[m]) / np.maximum(w @ U1[m], 1e-9) - (w @ I2[m]) / np.maximum(w @ U2[m], 1e-9))
        TAB = {}
        for s in SUBS:
            m = MASK[s]; TAB[s] = dict(n=int(m.sum()))
            for ln in lines:
                I, U, v = vec(ln, "I"), vec(ln, "U"), vec(ln, "iou"); TAB[s][mth if ln == "X" else ln] = dict(gIoU=r4(v[m].mean()), gIoU_ci=bmean(v, s), cIoU=r4(I[m].sum() / max(1, U[m].sum())), cIoU_ci=bratio(I, U, s))
        CMP = {}
        for u in ("final", "z0") + (("a4",) if mth == "a4d" and "a4" in lines else ()):  # (12-06) A4d 는 A4 (Dreamer 없음) − A4d 도
            dv = vec(u, "iou") - vec("X", "iou"); Iu, Uu, Ix, Ux = vec(u, "I"), vec(u, "U"), vec("X", "I"), vec("X", "U")
            def cd(s): m = MASK[s]; return float(Iu[m].sum() / max(1, Uu[m].sum()) - Ix[m].sum() / max(1, Ux[m].sum()))
            CMP[f"{u}-{mth}"] = {s: dict(n=int(MASK[s].sum()), d=r4(dv[MASK[s]].mean()), ci=bmean(dv, s), dc=r4(cd(s)), dc_ci=bratio_diff(Iu, Uu, Ix, Ux, s), dir_differs=bool(dv[MASK[s]].mean() * cd(s) < 0),
                                         better05=int((dv[MASK[s]] > .05).sum()), worse05=int((dv[MASK[s]] < -.05).sum())) for s in SUBS}
        st = collections.Counter(mt["status"] for mt in meta)
        OB["methods"][mth] = dict(k=k, n_groups=len(GK), fail=sum(v for s_, v in st.items() if s_ != "ok"), status=dict(st), table=TAB, comp=CMP)
        print("T58T", B, mth, "k", k, "실패", OB["methods"][mth]["fail"], json.dumps({ln: (v["gIoU"], v["cIoU"]) for ln, v in TAB["all"].items() if isinstance(v, dict)}),
              json.dumps({c: (v["all"]["d"], v["all"]["ci"], v["all"]["dc"], v["all"]["dc_ci"], "방향 다름" if v["all"]["dir_differs"] else "") for c, v in CMP.items()}, ensure_ascii=False), flush=True)
    OUT[B] = OB
fo = f"{OUTD}/t2{'_s51' if a.s51 else ''}{'_a4d' if a.keep_a4d else ''}{'' if a.bench == 'tfz3ra,tfz4umd,tfz2' else '_' + a.bench.replace(',', '_')}.json"; json.dump(OUT, open(fo, "w"), ensure_ascii=False, indent=1); print("T58T_END", fo, flush=True)
