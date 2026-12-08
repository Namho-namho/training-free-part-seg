"""design_tfgrpo.md §46 (사용자 2026-11-30 "test 채점: 두 번에 나눠서", 채점 잠금 해제 허가) · §42.3 (채점 계획, 고정) — test 채점 (CPU, env ipeval, cwd $P/ipe).
문: 환경 T46_SCORE_OK=1 + 표시 파일 $P/tmp/t46_score_ok. 없으면 정답을 열기 전에 멈춤 (rc 9).
채점 전 확인 (하나라도 다르면 정답을 열지 않고 멈춤, rc 4 — T46_STOP 줄): 예측 파일 수 = 항목 수 (우리 final41 · 비교군 base41 · A4 마스크 + 실패, 빠짐 0),
  코드 · 경험 묶음 해시 = out/tfz37/hash41.txt (§41) 전부, groups42.json sha256 앞 16 = 49b743fbb6c89a39.
--stage 1 : UMD · ReasonAff 모든 줄, 3DOI 는 A4 (탐욕 8192) 줄 빼고 모든 줄. 민감도 = 온도 0.7 A4 (3DOI 1,012 · ReasonAff 첫 조각 150).
--stage 2 : 3DOI 를 A4 줄까지 다시 셈 → 1 차 숫자와 같은지 대조 (T46_S2_SAME) + A4 줄 · 확정 − A4 를 더함. 1 차 파일은 안 덮음.
줄 (§42.3): v1 (기본 후보) · v1 점→SAM (bpt) · 이름→Rex-Omni→SAM2 (brex) · 기본 유지 · J2 단독 · 규칙 A 만 · 확정 방식 · A4 (탐욕 8192) [+ 민감도 A4 온도 0.7]. 대조: b3 (v1 이름 → SAM3) 가 v1 과 다른 사진 수.
칸: gIoU (사진별 IoU 평균) · cIoU (I 합 / U 합), GT > 0 (GT > 127 참고), 전체 · 층별, 영상 단위 95 % (groups42, 붓스트랩 2,000 seed 0, 모든 줄 · 층 같은 재표집). 참고로 사진 단위 구간도.
주 비교: 확정 − 기본 유지 (차 · 구간 · 되찾음 / 잃음 0.5) · 확정 − A4 (차 · 구간 · 우리가 나음 / A4 가 나음: > 0 과 ±0.05 둘 다). 보조: 확정 − J2 단독 · 확정 − v1 · 확정 − 규칙 A 만.
미사용 검증 대조 한 줄 = out/tfz37/score40_<B>.json 의 확정 − 기본 유지 (같은 칸).
python grpo_pipeline/tfz46_score.py --stage 1|2 → out/tfz46/score46_<B>_s<stage>.json (+ 사진별 rows) · T46 줄"""
import json, os, sys, hashlib, collections, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--stage", type=int, required=True, choices=[1, 2]); ap.add_argument("--precheck-only", action="store_true"); a = ap.parse_args()
sys.path.insert(0, "grpo_pipeline"); import tfz46_lib as T
P = T.P; OD = f"{P}/out/tfz46"; os.makedirs(OD, exist_ok=True)
if not T.gate(): print("T46_LOCKED 채점 문 없음 — 정답 안 엶", flush=True); sys.exit(9)
BEN = ["tfz4umd", "tfz3ra", "tfz2"] if a.stage == 1 else ["tfz2"]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
# ---------- 채점 전 확인 (정답 안 엶) ----------
bad = []; pre = {}
ALLOW = {}  # 사용자가 허락한 §41 뒤 바뀐 파일 (한 줄 = "sha256 경로", hash41.txt 와 같은 경로 글자). 파일이 없으면 빈 목록 = §41 해시 그대로만 통과
if os.path.exists(f"{P}/tmp/t46_allow.txt"):
    for ln in open(f"{P}/tmp/t46_allow.txt"):
        if ln.strip() and not ln.startswith("#"): h_, p_ = ln.split(None, 1); ALLOW[p_.strip()] = h_
HL = os.environ.get("T46_HASHES", f"{os.environ['AFF_CODE']}/results/hash_release.txt")  # 저장소 판: 경로를 바꾼 뒤의 해시 목록 (원래 목록 = results/results_tfz37/hash41.txt)
for ln in open(HL):
    ln = ln.strip()
    if not ln or ln.startswith("#"): continue
    h, p = ln.split(None, 1); fp = os.path.expandvars(p) if p.startswith(("/", "$")) else f"{os.environ['AFF_CODE']}/{p}"
    if not os.path.exists(fp): bad.append(f"파일 없음 {p}")
    elif sha(fp) != h:
        if ALLOW.get(p) == sha(fp): pre.setdefault("allowed_changes", []).append(f"{p} {h[:16]} → {ALLOW[p][:16]} (사용자 허락, $P/tmp/t46_allow.txt)")
        else: bad.append(f"해시 다름 {p} (§41 {h[:16]} · 지금 {sha(fp)[:16]})")
pre["hash41_files"] = sum(1 for l in open(HL) if l.strip() and not l.startswith("#"))
g42 = sha(f"{P}/test_pools/bundles/groups42.json")[:16]; pre["groups42"] = g42; pre["mock"] = T.MOCK
if g42 != T.G42_SHA and not T.MOCK: bad.append(f"groups42 해시 {g42}")
G42 = T.J(f"{P}/test_pools/bundles/groups42.json")["group"]
for B in ("tfz2", "tfz4umd", "tfz3ra"):
    X = T.bundle(B); ids = [x["id"] for x in X]; n = len(ids) if T.MOCK else T.BENCH[B]["n"]; c = {}
    if len(ids) != n: bad.append(f"{B} 묶음 {len(ids)} ≠ {n}")
    incomp = [k for k in range(1, T.BENCH[B]["nch"] + 1) if not os.path.exists(f"{P}/test_pools/{T.BENCH[B]['bund']}_{k}/final41.json")]
    if incomp: bad.append(f"{B} final41 없는 조각 {incomp}"); pre[B] = c; continue
    F = T.final41(B); CH = T.chunk_of(B); c["final41_rows"] = len(F); c["final41_missing_pick"] = sum(F[i]["final"] == "MISSING" or F[i].get("a_only") == "MISSING" for i in F)
    if set(F) != set(ids) or c["final41_missing_pick"]: bad.append(f"{B} final41 {len(F)} 행 / 묶음 {n} / MISSING {c['final41_missing_pick']}")
    c["base41"] = sum(os.path.exists(f"{P}/test_pools/{CH[i]}/base41/{i}.npz") for i in ids)
    if c["base41"] != n: bad.append(f"{B} base41 {c['base41']} ≠ {n}")
    c["groups42"] = sum(i in G42[B] for i in ids)
    if c["groups42"] != n: bad.append(f"{B} groups42 {c['groups42']} ≠ {n}")
    need_g8 = B != "tfz2" or a.stage == 2
    st = collections.Counter(T.a4_status(B, x, "g8") for x in X); c["a4_g8"] = dict(st)
    if need_g8 and (st["missing"] or st["mask"] + st["failed"] != n): bad.append(f"{B} A4 탐욕 8192 빠짐 {st['missing']} (마스크 {st['mask']} · 실패 {st['failed']})")
    XS = X if B == "tfz2" else (X[:150] if B == "tfz3ra" else [])
    if XS:
        s7 = collections.Counter(T.a4_status(B, x, "t07") for x in XS); c["a4_t07"] = dict(s7, n=len(XS))
        if s7["missing"]: bad.append(f"{B} A4 온도 0.7 빠짐 {s7['missing']}")
    pre[B] = c
print("T46_PRECHECK", json.dumps(dict(stage=a.stage, bad=bad, **pre), ensure_ascii=False), flush=True)
if bad: print("T46_STOP 채점 전 확인이 다름 — 채점 안 함", flush=True); sys.exit(4)
if a.precheck_only: sys.exit(0)
# ---------- 채점 ----------
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5)), I, U
def r4(x): return None if x is None else round(float(x), 4)
for B in BEN:
    X = T.bundle(B); F = T.final41(B); CH = T.chunk_of(B); use_g8 = B != "tfz2" or a.stage == 2; t07 = {x["id"] for x in (X if B == "tfz2" else X[:150] if B == "tfz3ra" else [])}
    LINES = ["v1", "bpt", "brex", "keep", "j2", "a_only", "final"] + (["a4"] if use_g8 else []) + (["a4t07"] if t07 else [])
    rows = {}; b3diff = 0; fails = collections.Counter()
    for x in X:
        i = x["id"]; f = F[i]; om, (H, W) = T.ours_masks(CH[i], i, f); bm = T.base_masks(CH[i], i); g, g127 = T.gt_of(B, x); GH, GW = g.shape
        b3diff += not np.array_equal(bm["b3"], om["v1"])
        ms = dict(v1=om["v1"], bpt=bm["bpt"], brex=bm["brex"], keep=om["keep"], j2=om["j2"], a_only=om["a_only"], final=om["final"])
        if use_g8:
            m4 = T.a4_mask(B, x, "g8"); fails["a4"] += m4 is None; ms["a4"] = m4 if m4 is not None else np.zeros((GH, GW), bool)
        if i in t07:
            m7 = T.a4_mask(B, x, "t07"); fails["a4t07"] += m7 is None; ms["a4t07"] = m7 if m7 is not None else np.zeros((GH, GW), bool)
        r = dict(group=G42[B][i], st=T.strata(B, x, g), gt_empty=not g.any(), has_default=f["default"] is not None, pick=dict(final=f["final"], keep=f["keep"], j2=f["j2"], default=f["default"]))
        for k, m in ms.items():
            m = T.rz(m, GH, GW); v, I_, U_ = rag(m, g); v127, I7, U7 = rag(m, g127); r[k] = dict(iou=v, I=I_, U=U_, iou127=v127, I127=I7, U127=U7)
        rows[i] = r
    ids = sorted(rows); GR = collections.defaultdict(list); [GR[rows[i]["group"]].append(i) for i in ids]; GK = sorted(GR)
    rng = np.random.default_rng(0); DRAWS = [rng.choice(len(GK), len(GK)) for _ in range(2000)]  # 묶음 번호 (sorted(GR) 순서) — rng.choice(GK, …) 와 같은 뽑기
    gidx = np.array([GK.index(rows[i]["group"]) for i in ids]); WG = np.stack([np.bincount(dr, minlength=len(GK)) for dr in DRAWS])[:, gidx].astype(np.float64)  # 재표집마다 사진의 가중치 (묶음이 뽑힌 횟수)
    rng2 = np.random.default_rng(0); WP = np.stack([np.bincount(rng2.choice(len(ids), len(ids)), minlength=len(ids)) for _ in range(2000)]).astype(np.float64)  # 참고: 사진 단위
    SUBS = ["all"] + sorted({s for i in ids for s in rows[i]["st"]}); inS = lambda i, s: s == "all" or s in rows[i]["st"]
    MASK = {s: np.array([inS(i, s) for i in ids]) for s in SUBS}
    def vec(k, key): return np.array([rows[i][k][key] if k in rows[i] else np.nan for i in ids], np.float64)
    def has(k): return np.array([k in rows[i] for i in ids])
    def pct(v): v = v[np.isfinite(v)]; return [r4(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) else None
    def bmean(x, sub, W=None):  # 재표집별 가중 평균의 95 % 구간 (x 가 nan 인 사진은 뺌)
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
        for k in LINES:
            Sk = [i for i in S_ if k in rows[i]]
            t[k] = dict(n=len(Sk), gIoU=r4(gmean(k, Sk)), gIoU_ci=bmean(vec(k, "iou"), s), cIoU=r4(cmean(k, Sk)), cIoU_ci=bratio(vec(k, "I"), vec(k, "U"), s),
                        gIoU127=r4(gmean(k, Sk, "iou127")), cIoU127=r4(cmean(k, Sk, "I127", "U127")))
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
    CMP = {"final-keep": comp("final", "keep"), "final-j2": comp("final", "j2"), "final-v1": comp("final", "v1"), "final-a_only": comp("final", "a_only")}
    if use_g8: CMP["final-a4"] = comp("final", "a4")
    if t07: CMP["final-a4t07"] = comp("final", "a4t07")
    HO = None
    if os.path.exists(f"{P}/out/tfz37/score40_{B}.json"):
        h = T.J(f"{P}/out/tfz37/score40_{B}.json")["table"]["all"]; HO = dict(n=h["n"], keep=h["keep"]["mean"], final=h["final"]["mean"], d=h["final"]["d"], ci=h["final"]["ci"], recovered=h["final"]["recovered"], lost=h["final"]["lost"])
    OUT = dict(bench=B, stage=a.stage, n=len(ids), n_groups=len(GK), lines=LINES, strata=SUBS, table=TAB, comp=CMP, a4_failed=dict(fails), b3_vs_v1_diff_photos=b3diff,
               n_gt_empty=sum(rows[i]["gt_empty"] for i in ids), n_with_default=sum(rows[i]["has_default"] for i in ids), holdout_final_keep=HO, precheck=pre[B],
               note="A4 = A4-Agent (Qwen3.5-27B NF4, Dreamer 없음, 탐욕 · 출력 한도 8192); a4t07 = 온도 0.7 민감도 (3DOI 1,012 · ReasonAff 첫 조각 150)")
    fo = f"{OD}/score46_{B}_s{a.stage}.json"; json.dump(dict(OUT, rows=rows), open(fo + ".tmp", "w"), ensure_ascii=False); os.replace(fo + ".tmp", fo)
    if a.stage == 2 and os.path.exists(f"{OD}/score46_{B}_s1.json"):  # 1 차 숫자와 같은지 (A4 줄 · 그 비교 밖)
        S1 = T.J(f"{OD}/score46_{B}_s1.json"); same = all(S1["table"][s][k] == TAB[s][k] for s in SUBS for k in S1["lines"]) and all(S1["comp"][c] == CMP[c] for c in S1["comp"])
        print("T46_S2_SAME", B, same, flush=True)
    print("T46", B, json.dumps({k: OUT[k] for k in ("stage", "n", "n_groups", "a4_failed", "b3_vs_v1_diff_photos", "n_gt_empty", "holdout_final_keep")}, ensure_ascii=False), flush=True)
    print("T46_ALL", B, json.dumps({k: TAB["all"][k] for k in LINES}, ensure_ascii=False), flush=True)
    print("T46_CMP", B, json.dumps({c: v.get("all") for c, v in CMP.items()}, ensure_ascii=False), flush=True)
print("T46_END stage", a.stage, flush=True)
