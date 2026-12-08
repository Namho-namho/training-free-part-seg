"""design_tfgrpo.md §51 (사용자 2026-11-30 밤 "부위 분할인데 사실상 물체 찾기 아니냐"): test 를 정답이 '부위' / '물체 전체' 인 사진으로 나눠, 이미 채점된 사진별 IoU 로만 다시 셈 — 새 예측 없음.
사진별 IoU = out/tfz46/score46_<B>_s2.json (2 차 채점, 있으면) 아니면 _s1.json 의 rows. 정답은 층 나누기에만 읽음 (tfz46_lib.gt_of, 문 = tfz46_lib.gate).
층 (결과 보기 전 고정):
  3DOI = 이미 있는 층 그대로 (rows st: part 401 / whole 611; tfz46_lib.strata).
  UMD · ReasonAff = 정답 (> 0) 이 '저장된 물체 마스크' 를 덮는 비율. 물체 마스크 = 벤치 덤프 out/bench/<조각>ragnet/dump/<id>.npz 의 obj (v1 물체 이름 → SAM3) 인스턴스
    (comb_lib.instances: 점수 ≥ 0.5, 없으면 1 등, 서로 IoU ≥ 0.8 이면 하나 — 풀 단계와 후보 표시 'Whole object / Object part' 가 쓰는 것과 같은 마스크), 정답 크기로 최근접 맞춤.
    물체 전체 = 어느 한 인스턴스 Oi 에서 |정답 ∩ Oi| / |Oi| ≥ 0.9 이고 |정답 ∩ Oi| / |정답| ≥ 0.5. 부위 = 그 밖.
      (사용자 예시 = 물체 마스크의 90 % 이상을 덮으면 물체 전체. 내가 더한 것 두 가지 — 보고: 인스턴스마다 (같은 물체가 여럿인 사진), 뒤 조건 (정답 안의 작은 조각 마스크를 물체로 잘못 세지 않게).)
    따로 셈 (두 층 어디에도 안 넣음): 정답 빈 사진 · 물체 마스크 없음 (덤프 없음 또는 인스턴스 화소 0).
  참고 셈 (층에 안 씀): (a) 사용자 예시 글자 그대로 = 인스턴스 합집합 O 에 |정답 ∩ O| / |O| ≥ 0.9 · (b) UMD 정답 라벨 합 (label_rank.mat gt_label > 0, 어느 칸이든) 을 물체로
    · (c) 3DOI 에 같은 규칙을 적용 → 이미 있는 층과 맞는 수 (규칙이 얼마나 믿을 만한지).
셈: 층마다 줄 keep (기본 후보 유지) · brex (이름→Rex-Omni→SAM2) · a4 (A4-Agent 탐욕 8192; 3DOI 는 2 차 채점 뒤) · final (Ours) 의 gIoU · cIoU + 영상 단위 95 % 구간,
    짝 차 final − a4 · final − brex. 부트스트랩 · 표 · 짝 차 함수 = tfz46_score.py 78–111 줄 그대로 (영상 묶음 2,000 번, seed 0).
대조 (먼저): 같은 함수로 all 층 표 (줄마다 n · gIoU · 구간 · cIoU · 구간) 와 final − keep 을 다시 셈 → 저장된 table["all"] · comp["final-keep"]["all"] 와 같아야 함. 다르면 T51_STOP (rc 4).
CPU, env ipeval, cwd $P/ipe → out/tfz51/strata_<s1|s2>.json (3DOI 2 차 채점 파일이 있으면 s2), T51 줄."""
import json, os, sys, collections, numpy as np
sys.path.insert(0, "grpo_pipeline"); import tfz46_lib as T, comb_lib as L
P = T.P; os.makedirs(f"{P}/out/tfz51", exist_ok=True)
if not T.gate(): print("T51_LOCKED", flush=True); sys.exit(9)
def r4(x): return None if x is None else round(float(x), 4)  # tfz46_score 61 줄
COV, SHARE = 0.9, 0.5
def objinfo(B, sid, g, CH):
    p = f"{P}/out/bench/{CH[sid]}ragnet/dump/{sid}.npz"
    if not os.path.exists(p): return None
    z = np.load(p)
    if "obj" not in z.files or z["obj"].size == 0: return None
    H, W = [int(v) for v in z["shape"]]; om = L.unp(z["obj"], H, W); inst = L.instances(om, np.asarray(z["obj_scores"]))
    GH, GW = g.shape; ms = [m for m in (T.rz(om[i], GH, GW) for i in inst) if m.any()]
    if not ms: return None
    gs = max(1, int(g.sum())); rec = [(int((g & m).sum()) / int(m.sum()), int((g & m).sum()) / gs) for m in ms]
    U = np.logical_or.reduce(ms); cu = int((g & U).sum()) / int(U.sum()); k = max(range(len(rec)), key=lambda j: (rec[j][0] >= COV and rec[j][1] >= SHARE, rec[j][0]))
    return dict(whole=bool(rec[k][0] >= COV and rec[k][1] >= SHARE), cov=rec[k][0], share=rec[k][1], cov_union=cu, lit=bool(cu >= COV),
                cov_only=bool(any(c >= COV for c, _ in rec)), n_inst=len(ms))
S2 = os.path.exists(f"{P}/out/tfz46/score46_tfz2_s2.json"); OUT = {}; bad = []
for B in ("tfz2", "tfz4umd", "tfz3ra"):
    f2 = f"{P}/out/tfz46/score46_{B}_s2.json"; src = "s2" if os.path.exists(f2) else "s1"; S = T.J(f2 if src == "s2" else f"{P}/out/tfz46/score46_{B}_s1.json"); rows = S["rows"]
    LN = [k for k in ("keep", "brex", "a4", "final") if k in S["lines"]]; X = {x["id"]: x for x in T.bundle(B)}; CH = T.chunk_of(B); assert set(X) == set(rows), (B, len(X), len(rows))
    # --- 층 (정답은 여기서만) ---
    ST = {}; PH = {}; ref = collections.Counter()
    for n_, sid in enumerate(sorted(rows)):
        g, _ = T.gt_of(B, X[sid]); oi = None if not g.any() else objinfo(B, sid, g, CH); auto = "gt_empty" if not g.any() else ("noobj" if oi is None else ("whole" if oi["whole"] else "part"))
        if B == "tfz2":
            old = [s for s in rows[sid]["st"] if s in ("part", "whole")]; assert len(old) == 1, (sid, rows[sid]["st"]); ST[sid] = old[0]; ref[f"3doi_old_{old[0]}__rule_{auto}"] += 1
        else: ST[sid] = auto
        if oi is not None:
            ref[f"lit_{'whole' if oi['lit'] else 'part'}__rule_{auto}"] += 1
            if oi["cov_only"] and not oi["whole"]: ref["guard_or_instance_changed_to_part"] += 1
        if B == "tfz4umd" and g.any():
            import scipy.io
            Ul = (scipy.io.loadmat(X[sid]["image"].replace("_rgb.jpg", "_label_rank.mat"))["gt_label"] > 0).any(axis=2); cl = int((g & Ul).sum()) / max(1, int(Ul.sum()))
            ref[f"umdlabel_{'whole' if cl >= COV else 'part'}__rule_{auto}"] += 1
        PH[sid] = [ST[sid], auto] + ([r4(oi["cov"]), r4(oi["share"]), r4(oi["cov_union"]), oi["n_inst"]] if oi else [])
        if n_ % 200 == 0: print("T51_PROG", B, n_, flush=True)
    for sid in rows: rows[sid]["st51"] = [ST[sid]]
    # --- 셈 (tfz46_score.py 78–111 줄 그대로, 층만 st51) ---
    ids = sorted(rows); GR = collections.defaultdict(list); [GR[rows[i]["group"]].append(i) for i in ids]; GK = sorted(GR)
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
    # --- 대조: all 층이 저장된 값과 같은지 ---
    if os.environ.get("T51_MOCK_SELF") == "1":  # 로컬 가짜 자료 시험에서만 (서버 실행에서는 안 씀)
        S["table"]["all"] = {**S["table"].get("all", {}), **json.loads(json.dumps({k: TAB["all"][k] for k in LN}))}; S["comp"]["final-keep"] = json.loads(json.dumps(comp("final", "keep")))
    KEYS = ("n", "gIoU", "gIoU_ci", "cIoU", "cIoU_ci"); mis = [k for k in LN if any(json.loads(json.dumps(TAB["all"][k][q])) != S["table"].get("all", {}).get(k, {}).get(q, "없음") for q in KEYS)]
    fk = json.loads(json.dumps(comp("final", "keep")["all"]))
    if mis or fk != S["comp"].get("final-keep", {}).get("all"):
        bad.append(B); print("T51_CHECK_FAIL", B, mis, json.dumps(fk), json.dumps(S["comp"].get("final-keep", {}).get("all")), flush=True); continue
    CMP = {f"final-{k}": comp("final", k) for k in ("a4", "brex") if k in LN}
    cnt = collections.Counter(ST.values()); pw = cnt["part"] + cnt["whole"]
    OUT[B] = dict(source=src, lines=LN, n=len(ids), n_groups=len(GK), counts=dict(cnt), whole_ratio_of_part_whole=r4(cnt["whole"] / pw) if pw else None, whole_ratio_of_all=r4(cnt["whole"] / len(ids)),
                  ref=dict(ref), check_all_same=True, table=TAB, comp=CMP, photos=PH)
    print("T51", B, src, json.dumps(dict(counts=dict(cnt), whole_ratio=OUT[B]["whole_ratio_of_part_whole"], ref=dict(ref)), ensure_ascii=False), flush=True)
    for s in SUBS: print("T51", B, s, json.dumps({k: (TAB[s][k]["gIoU"], TAB[s][k]["cIoU"]) for k in LN}), json.dumps({c: (v[s]["d"], v[s]["ci"]) for c, v in CMP.items() if s in v}), flush=True)
fn = f"{P}/out/tfz51/strata_{'s2' if S2 else 's1'}.json"
json.dump(dict(rule="design_tfgrpo.md §51, 부트스트랩 = tfz46_score 78–111 줄", cov=COV, share=SHARE, out=OUT, check_fail=bad), open(fn, "w"), ensure_ascii=False, indent=1)
print("T51_END" if not bad else "T51_STOP", fn, bad, flush=True); sys.exit(4 if bad else 0)
