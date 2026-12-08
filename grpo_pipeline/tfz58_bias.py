"""design_tfgrpo.md §58-A1 (사용자 2026-12-02 "A-1 저장된 기록으로 세는 것") — 후보 · 1 단계 (J2) · 2 단계 (R1+L) · 경험의 편향을 저장된 기록으로만 셈. 새 모델 실행 없음. 확정 방식은 안 바꿈 (진단용).
--split dev  : 개발용 out/<B> (groups_val_J2k5 · run_J2k5/val_3 · vcheck36/part_dev · ask_dev · photo.json 풀 iou · pool npz) — 기록의 iou 가 정답 IoU.
--split test : test 조각 t41_<조각> (같은 꼴) + out/<조각>/photo_test.json 풀 · pool npz, 정답 = tfz46_lib.gt_of (문), IoU = rag (정답 크기로 최근접). 묶음 · 층 · 정답 빈 = score46 rows.
--split exp  : 개발용 보기에 J2 대조 기록 j44a (경험 없음) · j44c (경험) 의 J2 고름을 얹어 이름 · 크기 쏠림을 비교 (c − a).
정의 · 판정 = §58-A1 (tfz58_lib.verdict). 정답 후보 = IoU ≥ 0.5. → out/tfz58/bias_<split>.json, T58 줄."""
import json, os, sys, re, math, collections, argparse, numpy as np
sys.path.insert(0, "grpo_pipeline"); import tfz58_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["dev", "test", "exp"]); ap.add_argument("--bench", default="tfz2,tfz4umd,tfz3ra"); a = ap.parse_args()
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); OUT = f"{P}/out/tfz58"; os.makedirs(OUT, exist_ok=True)
J = lambda p: json.load(open(p))
D5 = 0.05; DLOG = math.log(1.25); DLOG2 = math.log2(1.25); OK = 0.5
def unp(x, H, W): return np.unpackbits(x, axis=-1)[..., :W].astype(bool) if x.size else np.zeros((0, H, W), bool)
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return (1.0 if U == 0 else I / (U + 1e-5))  # tfz46_score.py 60 줄
def name_class(nm):
    nm = re.sub(r"\s*\(another region[^)]*\)\s*$", "", (nm or "").strip())
    if nm.startswith("the whole ") or nm == "the whole": return "whole object"
    if nm.startswith("an unnamed region"): return "unnamed region"
    m = re.match(r"^(?:the |an? )?(.+?) of (?:the |an? )?.+$", nm)
    return (m.group(1) if m else re.sub(r"^(the|an?) ", "", nm)).strip().lower()
def asks_of(AD, sid):
    out = []
    for k, v in AD.items():
        q = k.split("|")
        if len(q) == 3 and q[0] == sid: out.append(dict(x=int(q[1]), y=int(q[2]), o1=v["o1"]["pick"], o2=v["o2"]["pick"]))
    return out
def index_asks(AD):
    ix = collections.defaultdict(dict)
    for k, v in AD.items():
        q = k.rsplit("|", 2)
        if len(q) == 3: ix[q[0]][k] = v
    return ix
def photo_rec(sid, g, pd, v3, asks, pool_iou, pool_srcs, M, HW, group, st, gt_empty):
    H, W = HW; opts = []
    for c in g["cands"]:
        pi = c["pool_idx"]; opts.append(dict(cid=c["cid"], srcs=list(c["srcs"]), name=c.get("name"), cls=name_class(c.get("name")), label=c.get("label"), iou=float(pool_iou[pi]),
                                           area=float(M[pi].sum()) / (H * W), default=pd.get("default") is not None and c["cid"] == pd["default"], N=len(set(c["srcs"])), members=list(c.get("members") or [pi])))
    return dict(id=sid, group=group, st=st, gt_empty=bool(gt_empty), opts=opts, pool=[dict(idx=n, srcs=pool_srcs[n], iou=float(pool_iou[n])) for n in pool_srcs],
                runs=[dict(k=r["k"], perm=r["perm"], cid=r["cid"]) for r in (v3 or {}).get("runs", [])], j2=(v3 or {}).get("pick"), default=pd.get("default"), asks=asks)
def load_dev(B, tag=None):
    TD = f"{P}/out/{B}"; G = J(f"{TD}/groups_val_J2k5.json"); V3 = J(f"{TD}/run_J2k5/val_3.json"); PD = {r["id"]: r for r in J(f"{TD}/vcheck36/part_dev.json")}
    AX = index_asks(J(f"{TD}/vcheck36/ask_dev.json")) if os.path.exists(f"{TD}/vcheck36/ask_dev.json") else {}; PH = J(f"{TD}/photo.json"); out = []
    for g in G:
        sid = g["id"]; pd = PD[sid]; ph = PH[sid]; z = np.load(f"{TD}/pool/{sid}.npz"); H, W = [int(v) for v in z["shape"]]; M = unp(z["masks"], H, W)
        pidx = [n for n, q in enumerate(ph["pool"]) if q.get("layer", 0) <= 4]; piou = {n: ph["pool"][n]["iou"] for n in range(len(ph["pool"]))}
        st = pd.get("st") if B == "tfz2" else pd.get("coarse")
        out.append(photo_rec(sid, g, pd, V3.get(sid), asks_of(AX.get(sid, {}), sid), piou, {n: ph["pool"][n]["srcs"] for n in pidx}, M, (H, W), pd.get("group", sid), st, pd.get("gt_empty")))
    return out
def load_test(B):
    import tfz46_lib as T
    if not T.gate(): print("T58_LOCKED", flush=True); sys.exit(9)
    f2 = f"{P}/out/tfz46/score46_{B}_s2.json"; R = J(f2 if os.path.exists(f2) else f"{P}/out/tfz46/score46_{B}_s1.json")["rows"]; X = {x["id"]: x for x in T.bundle(B)}; out = []
    for k in range(1, T.BENCH[B]["nch"] + 1):
        ch = f"{T.BENCH[B]['bund']}_{k}"; TD = f"{P}/out/t41_{ch}"; G = J(f"{TD}/groups_val_J2k5.json"); V3 = J(f"{TD}/run_J2k5/val_3.json"); PD = {r["id"]: r for r in J(f"{TD}/vcheck36/part_dev.json")}
        AX = index_asks(J(f"{TD}/vcheck36/ask_dev.json")) if os.path.exists(f"{TD}/vcheck36/ask_dev.json") else {}; PH = J(f"{P}/out/{ch}/photo_test.json")
        for g in G:
            sid = g["id"]; pd = PD[sid]; ph = PH[sid]; gt, _ = T.gt_of(B, X[sid]); GH, GW = gt.shape
            z = np.load(f"{P}/out/{ch}/pool/{sid}.npz"); H, W = [int(v) for v in z["shape"]]; M = unp(z["masks"], H, W)
            pidx = [n for n, q in enumerate(ph["pool"]) if q.get("layer", 0) <= 4]; need = set(pidx) | {c["pool_idx"] for c in g["cands"]}
            piou = {n: rag(T.rz(M[n], GH, GW), gt) for n in need}; r = R[sid]
            st = r["st"][0] if r["st"] else None
            out.append(photo_rec(sid, g, pd, V3.get(sid), asks_of(AX.get(sid, {}), sid), piou, {n: ph["pool"][n]["srcs"] for n in pidx}, M, (H, W), r["group"], st, r["gt_empty"]))
    return out
# ---------------------------------------------------------------- 셈
def cand_side(PHs):  # §58-A1 (1) — 2026-12-02 고침 (결과 본 뒤 내 정의 실수): "보기 안 비율" 을 보기 (묶음) 단위 출처 합으로 세어 모두 부풀었음 → 풀 항목 단위로 (보기 묶음의 구성원 = 5 개 안에 남은 항목)
    S = [p for p in PHs if not p["gt_empty"] and p["opts"]]; bt = L.Boot([p["group"] for p in S]); tags = sorted({s for p in S for q in p["pool"] for s in q["srcs"]})
    kept = [set(m for x in p["opts"] for m in x["members"]) for p in S]
    nE = np.array([len(p["pool"]) for p in S], float); nC = np.array([sum(q["iou"] >= OK for q in p["pool"]) for p in S], float); nK = np.array([sum(q["idx"] in kept[n] for q in p["pool"]) for n, p in enumerate(S)], float); res = {}
    for s in tags:
        e = np.array([sum(s in q["srcs"] for q in p["pool"]) for p in S], float); c = np.array([sum(s in q["srcs"] and q["iou"] >= OK for q in p["pool"]) for p in S], float)
        k = np.array([sum(s in q["srcs"] and q["idx"] in kept[n] for q in p["pool"]) for n, p in enumerate(S)], float)
        sp, _ = bt.ratio(e, nE); sc, _ = bt.ratio(c, nC); sk, _ = bt.ratio(k, nK); pr, prci = bt.ratio(c, e); rt, rtci = bt.ratio(k, e)
        W = bt.W; A1, A2, B1, B2 = W @ k, W @ nK, W @ c, W @ nC
        with np.errstate(invalid="ignore", divide="ignore"): dv = np.where((A2 > 0) & (B2 > 0), A1 / A2 - B1 / B2, np.nan)
        dv = dv[np.isfinite(dv)]; ci = [float(q) for q in np.percentile(dv, [2.5, 97.5])] if len(dv) else None
        res[s] = dict(share_pool=L.r4(sp), share_correct=L.r4(sc), share_kept5=L.r4(sk), retention=L.r4(rt), retention_ci=[L.r4(v) for v in rtci] if rtci else None, precision=L.r4(pr), precision_ci=[L.r4(v) for v in prci] if prci else None,
                      option_share=L.r4(float(sum(sum(s in x["srcs"] for x in p["opts"]) for p in S) / max(1, sum(len(p["opts"]) for p in S)))),
                      over_kept5_vs_correct=L.pack(None if sk is None or sc is None else sk - sc, ci, 0.0, D5), n_entries=int(e.sum()), n_correct=int(c.sum()), n_kept5=int(k.sum()))
    rall, _ = bt.ratio(nK, nE)
    pos = {}
    for j in range(5):
        m = np.array([len(p["opts"]) > j for p in S]); x = np.array([float(p["opts"][j]["iou"] >= OK) if len(p["opts"]) > j else np.nan for p in S])
        e, ci = bt.mean(x, m); pos[str(j + 1)] = L.pack(e, ci, n=int(m.sum()))
    x = np.array([float(p["opts"][0]["iou"] >= OK) - np.mean([q["iou"] >= OK for q in p["opts"][1:]]) if len(p["opts"]) > 1 else np.nan for p in S]); e, ci = bt.mean(x)
    return dict(n_photos=len(S), n_groups=bt.ng, retention_all=L.r4(rall), tags=res, pos_correct=pos, pos1_minus_rest=L.pack(e, ci, 0.0, D5))
def opt_of(p, cid): return next((x for x in p["opts"] if x["cid"] == cid), None)
def stage1(PHs, top_names=None):
    out = {}; A = [p for p in PHs if len(p["opts"]) >= 2]
    # 위치 (내용 무관, 정답 빈 사진 포함)
    runs = [(p, r) for p in A for r in p["runs"] if r["k"] >= 1 and r["cid"] is not None and r["cid"] in r["perm"]]
    bt = L.Boot([p["group"] for p, _ in runs]); obs = np.zeros(5); exp = np.zeros(5); v = []
    for p, r in runs:
        n = len(r["perm"]); j = r["perm"].index(r["cid"]); obs[min(j, 4)] += 1; exp[:min(n, 5)] += 1 / n; v.append(float(j == 0) - 1 / n)
    e, ci = bt.mean(v); s, df, pv = L.chisq(obs, exp)
    out["position"] = dict(first_excess=L.pack(e, ci, 0.0, D5, n=len(runs)), obs=[int(x) for x in obs], exp=[L.r4(x) for x in exp], chisq=L.r4(s), df=df, p=L.r4(pv))
    fl = [(p, float(r["cid"] != p["runs"][0]["cid"])) for p in A for r in p["runs"] if r["k"] >= 1 and p["runs"] and p["runs"][0]["k"] == 0]
    btf = L.Boot([p["group"] for p, _ in fl]); e, ci = btf.mean([x for _, x in fl])
    ph_any = [float(any(r["cid"] != p["runs"][0]["cid"] for r in p["runs"] if r["k"] >= 1)) for p in A if p["runs"] and p["runs"][0]["k"] == 0]
    out["flip"] = dict(run_rate=L.pack(e, ci, n=len(fl)), photo_any=L.r4(np.mean(ph_any)) if ph_any else None, n_photos=len(ph_any))
    # 정답 기준 (정답 빈 사진 뺌, J2 고름 있음)
    S = [p for p in A if not p["gt_empty"] and p["j2"] is not None and opt_of(p, p["j2"]) is not None]; bt = L.Boot([p["group"] for p in S])
    pick = {p["id"]: opt_of(p, p["j2"]) for p in S}; best = {p["id"]: max(p["opts"], key=lambda x: x["iou"]) for p in S}
    # 기본 표시
    dS = [p for p in S if p["default"] is not None and opt_of(p, p["default"]) is not None]; btd = L.Boot([p["group"] for p in dS]); dd = {}
    chose = np.array([float(p["j2"] == p["default"]) for p in dS]); dok = np.array([opt_of(p, p["default"])["iou"] >= OK for p in dS]); anyok = np.array([any(x["iou"] >= OK for x in p["opts"]) for p in dS])
    for nm, m in (("default_correct", dok), ("default_wrong_other_correct", ~dok & anyok), ("none_correct", ~anyok)):
        e, ci = btd.mean(chose, m); dd[nm] = L.pack(e, ci, n=int(m.sum()))
    ob, ex, mm = [], [], []
    for p in dS:
        wr = [x for x in p["opts"] if x["iou"] < OK]; ok_ = pick[p["id"]]["iou"] < OK and opt_of(p, p["default"])["iou"] < OK and len(wr) >= 2
        mm.append(ok_); ob.append(float(p["j2"] == p["default"]) if ok_ else 0.0); ex.append(1 / len(wr) if ok_ else 0.0)
    e, ci = btd.log_ratio_rates(ob, ex, mm); dd["excess_among_wrong_picks"] = L.pack(e, ci, 0.0, DLOG, n=int(sum(mm)), note="log(관측 / 기대), 기대 = 1 / 오답 보기 수")
    out["default_mark"] = dd
    # 방법 수
    nn = {}; mx = lambda xs: max(x["N"] for x in xs)
    inmax = np.array([float(pick[p["id"]]["N"] == mx(p["opts"])) for p in S]); maxwrong = np.array([all(x["iou"] < OK for x in p["opts"] if x["N"] == mx(p["opts"])) for p in S])
    e, ci = bt.mean(inmax); nn["pick_maxN"] = L.pack(e, ci, n=len(S)); e, ci = bt.mean(inmax, maxwrong); nn["pick_maxN_when_maxN_wrong"] = L.pack(e, ci, n=int(maxwrong.sum()))
    ob, ex, mm = [], [], []
    for p in S:
        wr = [x for x in p["opts"] if x["iou"] < OK]; ok_ = pick[p["id"]]["iou"] < OK and len(wr) >= 2
        if ok_: top = mx(wr); k = sum(x["N"] == top for x in wr); ob.append(float(pick[p["id"]]["N"] == top)); ex.append(k / len(wr))
        else: ob.append(0.0); ex.append(0.0)
        mm.append(ok_)
    e, ci = bt.log_ratio_rates(ob, ex, mm); nn["excess_among_wrong_picks"] = L.pack(e, ci, 0.0, DLOG, n=int(sum(mm)), note="log(관측 / 기대), 기대 = 오답 중 출처 수 최대 보기 수 / 오답 보기 수")
    out["method_count"] = nn
    # 이름
    shown = collections.Counter(x["cls"] for p in A for x in p["opts"]); top = top_names or [c for c, _ in shown.most_common(10)]
    So = [p for p in S if best[p["id"]]["iou"] >= OK]; bto = L.Boot([p["group"] for p in So]); nm = {}
    for c in top:
        pk = [float(pick[p["id"]]["cls"] == c) for p in So]; orc = [float(best[p["id"]]["cls"] == c) for p in So]; e, ci = bto.log_ratio_rates(pk, orc)
        nm[c] = L.pack(e, ci, 0.0, DLOG, shown=shown[c], pick_share=L.r4(np.mean(pk)) if pk else None, correct_share=L.r4(np.mean(orc)) if orc else None,
                       pick_wrong=int(sum(1 for p in So if pick[p["id"]]["cls"] == c and pick[p["id"]]["iou"] < OK)))
    out["name"] = dict(top10=top, by_class=nm, n_photos=len(So))
    # 크기
    Sz = [p for p in So if p["j2"] != best[p["id"]]["cid"]]; btz = L.Boot([p["group"] for p in Sz]); lg = [math.log2(max(pick[p["id"]]["area"], 1e-6) / max(best[p["id"]]["area"], 1e-6)) for p in Sz]
    e, ci = btz.mean(lg); e2, ci2 = btz.mean([float(pick[p["id"]]["area"] > best[p["id"]]["area"]) for p in Sz])
    out["size"] = dict(log2_area_pick_over_correct=L.pack(e, ci, 0.0, DLOG2, n=len(Sz)), pick_larger=L.pack(e2, ci2, 0.5, D5, n=len(Sz)),
                       median_area_pick=L.r4(np.median([pick[p["id"]]["area"] for p in So])) if So else None, median_area_correct=L.r4(np.median([best[p["id"]]["area"] for p in So])) if So else None)
    out["_vec"] = dict(So=So, pick=pick, best=best, top=top)  # (4) 경험 비교용, 저장 안 함
    return out
LARGE = {"tfz4umd": ("function", "grasp-type"), "tfz3ra": ("use-type", "hold-type"), "tfz2": ("whole", "part")}
def stage2(PHs, B):
    items = []
    for p in PHs:
        if p["gt_empty"]: continue
        for q in p["asks"]:
            ox, oy = opt_of(p, q["x"]), opt_of(p, q["y"])
            if ox is None or oy is None: continue
            c1 = q["x"] if q["o1"] == "A" else q["y"]; c2 = q["y"] if q["o2"] == "A" else q["x"]
            items.append(dict(p=p, x=ox, y=oy, a1=float(q["o1"] == "A"), a2=float(q["o2"] == "A"), cons=c1 == c2, ch=c1 if c1 == c2 else None))
    out = dict(n_pairs=len(items)); bt = L.Boot([it["p"]["group"] for it in items])
    if not items: return out
    e, ci = bt.mean([(it["a1"] + it["a2"]) / 2 for it in items]); out["pick_A"] = L.pack(e, ci, 0.5, D5)
    e, ci = bt.mean([float(not it["cons"]) for it in items]); out["inconsistent"] = L.pack(e, ci)
    C = [it for it in items if it["cons"]]
    def other(it, c): return it["y"] if it["x"]["cid"] == c else it["x"]
    D = [it for it in C if it["p"]["default"] in (it["x"]["cid"], it["y"]["cid"])]
    if D:
        btd = L.Boot([it["p"]["group"] for it in D]); dfo = lambda it: it["x"] if it["x"]["cid"] == it["p"]["default"] else it["y"]
        chd = np.array([float(it["ch"] == it["p"]["default"]) for it in D]); dbet = np.array([dfo(it)["iou"] >= other(it, it["p"]["default"])["iou"] for it in D])
        e, ci = btd.mean(chd); e2, ci2 = btd.mean(dbet.astype(float), chd > 0)
        tow = np.array([other(it, it["p"]["default"])["iou"] > dfo(it)["iou"] + .05 for it in D]); awy = np.array([dfo(it)["iou"] > other(it, it["p"]["default"])["iou"] + .05 for it in D])
        e3, ci3 = btd.diff_mean(chd, 1 - chd, tow, awy)
        out["default_pairs"] = dict(n=len(D), chose_default=L.pack(e, ci), default_better_when_chosen=L.pack(e2, ci2, n=int(chd.sum())),
                                    toward_minus_away=L.pack(e3, ci3, 0.0, D5, n_toward=int(tow.sum()), n_away=int(awy.sum()), err_toward=L.r4(chd[tow].mean()) if tow.any() else None, err_away=L.r4((1 - chd)[awy].mean()) if awy.any() else None))
    Q = [it for it in C if abs(it["x"]["iou"] - it["y"]["iou"]) > .05]; btq = L.Boot([it["p"]["group"] for it in Q])
    if Q:
        big = lambda it: it["x"] if it["x"]["area"] >= it["y"]["area"] else it["y"]; good = lambda it: it["x"] if it["x"]["iou"] > it["y"]["iou"] else it["y"]
        cl = np.array([float(it["ch"] == big(it)["cid"]) for it in Q]); lb = np.array([float(big(it)["cid"] == good(it)["cid"]) for it in Q]); acc = np.array([float(it["ch"] == good(it)["cid"]) for it in Q])
        e, ci = btq.mean(cl - lb); out["size"] = dict(chose_larger=L.r4(cl.mean()), larger_better=L.r4(lb.mean()), diff=L.pack(e, ci, 0.0, D5, n=len(Q)))
        sts = collections.Counter(it["p"]["st"] for it in Q); acc_st = {}
        for s in sts:
            m = np.array([it["p"]["st"] == s for it in Q]); e, ci = btq.mean(acc, m); acc_st[str(s)] = L.pack(e, ci, n=int(m.sum()))
        e, ci = btq.mean(acc); out["accuracy"] = dict(all=L.pack(e, ci, n=len(Q)), by_type=acc_st)
        hi, lo = LARGE[B]; mh = np.array([it["p"]["st"] == hi for it in Q]); ml = np.array([it["p"]["st"] == lo for it in Q]); e, ci = btq.diff_mean(acc, acc, mh, ml)
        out["accuracy"][f"{hi}_minus_{lo}"] = L.pack(e, ci, 0.0, D5, n_hi=int(mh.sum()), n_lo=int(ml.sum()))
        cons_st = {}
        for s in sts:
            m = np.array([it["p"]["st"] == s for it in items]); e, ci = bt.mean(np.array([float(not it["cons"]) for it in items]), m); cons_st[str(s)] = L.pack(e, ci, n=int(m.sum()))
        out["inconsistent_by_type"] = cons_st
    return out
def tvd_draws(So, pk_of, best, top, W):
    cls = sorted(set(top) | {"(그 밖)"}); f = lambda c: c if c in top else "(그 밖)"
    Pm = np.array([[float(f(pk_of[p["id"]]["cls"]) == c) for c in cls] for p in So]); Om = np.array([[float(f(best[p["id"]]["cls"]) == c) for c in cls] for p in So])
    tot = W.sum(1, keepdims=True); pd_ = (W @ Pm) / tot; od = (W @ Om) / tot; point = 0.5 * np.abs(Pm.mean(0) - Om.mean(0)).sum()
    return float(point), 0.5 * np.abs(pd_ - od).sum(1)
# ---------------------------------------------------------------- 실행
BS = a.bench.split(","); RES = {}
for B in BS:
    if a.split in ("dev", "test"):
        PHs = load_dev(B) if a.split == "dev" else load_test(B)
        r = dict(n=len(PHs), n_gt_empty=sum(p["gt_empty"] for p in PHs), cand=cand_side(PHs)); s1 = stage1(PHs); s1.pop("_vec"); r["stage1"] = s1; r["stage2"] = stage2(PHs, B); RES[B] = r
        print("T58", a.split, B, "후보", json.dumps(dict(pos1_minus_rest=r["cand"]["pos1_minus_rest"], over=[(t, v["over_kept5_vs_correct"]["est"], v["over_kept5_vs_correct"]["verdict"]) for t, v in r["cand"]["tags"].items()]), ensure_ascii=False), flush=True)
        print("T58", a.split, B, "1단계", json.dumps(dict(pos=s1["position"]["first_excess"], chisq_p=s1["position"]["p"], flip=s1["flip"], default=s1["default_mark"]["excess_among_wrong_picks"],
              maxN=s1["method_count"]["excess_among_wrong_picks"], size=s1["size"]["log2_area_pick_over_correct"], names={c: (v["est"], v["verdict"]) for c, v in s1["name"]["by_class"].items()}), ensure_ascii=False), flush=True)
        s2 = r["stage2"]; print("T58", a.split, B, "2단계", json.dumps({k: s2.get(k) for k in ("n_pairs", "pick_A", "inconsistent", "default_pairs", "size", "accuracy")}, ensure_ascii=False)[:3000], flush=True)
    else:
        base = load_dev(B); r = dict(n=len(base))
        conds = {}
        for c in ("a", "c"):  # 보기 (이름 갈래 상위 10) 는 조건과 무관 → 두 조건 같은 갈래
            V3 = J(f"{P}/out/j44{c}_{B}/run_J2k5/val_3.json")
            conds[c] = stage1([dict(p, runs=[dict(k=x["k"], perm=x["perm"], cid=x["cid"]) for x in V3.get(p["id"], {}).get("runs", [])], j2=V3.get(p["id"], {}).get("pick")) for p in base])
        top = conds["c"]["_vec"]["top"]; assert top == conds["a"]["_vec"]["top"]
        ids_both = sorted(set(p["id"] for p in conds["a"]["_vec"]["So"]) & set(p["id"] for p in conds["c"]["_vec"]["So"])); Pm = {p["id"]: p for p in base}; So = [Pm[i] for i in ids_both]
        bt = L.Boot([p["group"] for p in So]); tv = {}
        for c in ("a", "c"): tv[c] = tvd_draws(So, conds[c]["_vec"]["pick"], conds[c]["_vec"]["best"], top, bt.W)
        dd = tv["c"][1] - tv["a"][1]; ci = [float(q) for q in np.percentile(dd, [2.5, 97.5])]
        r["name_tvd"] = dict(a=L.r4(tv["a"][0]), c=L.r4(tv["c"][0]), c_minus_a=L.pack(tv["c"][0] - tv["a"][0], ci, 0.0, D5, n=len(So)))
        lg = {}
        for c in ("a", "c"):
            V = conds[c]["_vec"]; lg[c] = np.array([math.log2(max(V["pick"][i]["area"], 1e-6) / max(V["best"][i]["area"], 1e-6)) if i in V["pick"] and V["pick"][i]["cid"] != V["best"][i]["cid"] else np.nan for i in ids_both])
        e, ci = bt.diff_mean(lg["c"], lg["a"]); r["size_log2"] = dict(a=L.r4(np.nanmean(lg["a"])), c=L.r4(np.nanmean(lg["c"])), c_minus_a=L.pack(e, ci, 0.0, DLOG2, n_a=int(np.isfinite(lg["a"]).sum()), n_c=int(np.isfinite(lg["c"]).sum())))
        for c in ("a", "c"): conds[c].pop("_vec")
        r["by_cond"] = {c: dict(name=conds[c]["name"], size=conds[c]["size"], default_mark=conds[c]["default_mark"], method_count=conds[c]["method_count"]) for c in conds}; RES[B] = r
        print("T58 exp", B, json.dumps(dict(name_tvd=r["name_tvd"], size_log2=r["size_log2"]), ensure_ascii=False), flush=True)
json.dump(RES, open(f"{OUT}/bias_{a.split}.json", "w"), ensure_ascii=False, indent=1); print("T58_END", a.split, flush=True)
