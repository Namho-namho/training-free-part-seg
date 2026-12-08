"""design_tfgrpo.md §32: 정답 없는 풀 합치기 · 판단 표 — CPU, env ipeval, cwd $P/ipe. tfz_prep.py 의 1 차 풀 (build) 과 2 차 J2k5 · J2k8 표를 그대로 옮기되
정답 · IoU · 진단 · 통계 · 그림 줄은 모두 뺌 (정답 경로를 읽는 함수가 이 파일에 없음). 층 = L4 고정 (tfz_prep: TAG != tfz → NL − 1).
test   : TFZ_TAG=test3doi_k … (test_pools/bundles/<TAG>.json, 키 = id · image · trps · group) → $P/out/<TAG>/{pool/<id>.npz, photo_test.json, groups_test_J2k5.json, groups_test_J2k8.json}
--check tfz2 [--n 10] : 같은 코드로 RAGNet 확인용 (tfz2, ragnet2_val.json 앞 n 장, 묶음에서 id · image · trps · group 만 씀) 을 만들어 기존 tfz2 pool npz · photo.json · groups_val_J2k5/J2k8 과 같은지 대조
                        → $P/test_pools/check_tfz2/ (기존 파일은 안 건드림). 출력: TP_CHECK 줄 (같음 / 다름 개수).
출력 줄은 성공 · 실패 개수만 (후보 수 · 빈 마스크 같은 통계를 찍지 않음)."""
import json, os, re, sys, collections, argparse, numpy as np
from PIL import Image
sys.path.insert(0, "grpo_pipeline"); import viz as V, comb_lib as L, tfy_fmt as F
ap = argparse.ArgumentParser(); ap.add_argument("--check", default=""); ap.add_argument("--n", type=int, default=10); a = ap.parse_args()
P = os.environ["AFF_ROOT"]; KEYS = ("id", "image", "trps", "group")
if a.check:
    TAG = a.check; BN = {"tfz2": "ragnet2"}[TAG]; DSN = "RAGNet"; SPL = "val"; OUTD = f"{P}/test_pools/check_{TAG}"
    BL = [{k: s[k] for k in KEYS} for s in json.load(open(f"{P}/out/tfx/bundles/{BN}_val.json"))[:a.n]]  # 묶음의 다른 키는 버림
else:
    TAG = os.environ["TFZ_TAG"]; assert TAG.startswith("test"), TAG; SPL = "test"; OUTD = f"{P}/out/{TAG}"
    DSN = "UMD" if TAG.startswith("testumd") else "ReasonAff" if TAG.startswith("testra") else "RAGNet"
    BL = json.load(open(f"{P}/test_pools/bundles/{TAG}.json")); assert all(tuple(s) == KEYS for s in BL)
O = f"{P}/out/{TAG}"; BO = f"{P}/out/bench/{TAG}ragnet"; AX = f"{O}/axes"; DS = f"{TAG}ragnet"; os.makedirs(f"{OUTD}/pool", exist_ok=True)
GEN = {}; [GEN.update(json.load(open(f"{BO}/{f}"))) for f in sorted(os.listdir(BO)) if f.startswith("gen_")]
LAYER = {"3": 0, "13": 0, "E±": 0, "Gsub": 0, "Z2-sam3": 0, "SSpt": 0, "3u": 0, "S": 1, "P": 2, "O": 2, "R": 3, "RP": 3, "K1": 4, "K2": 4, "KU": 4}
RED = ["3", "13", "E±", "Gsub", "Z2-sam3", "SSpt"]; NPRIO = ["3", "S", "P", "RP", "O", "R", "3u", "E±", "Z2-sam3"]; NL = 5; LC = NL - 1
def ld(p):
    try: return np.load(p)
    except FileNotFoundError: return None
def rz(m, H, W): return m if m.shape == (H, W) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
N5 = json.load(open(f"{O}/names5.json"))
def samples(sid):
    texts = [q["text"] for q in N5.get(sid, [])]; z = ld(f"{O}/samp/{sid}.npz"); have = {}
    if z is not None: H, W = [int(v) for v in z["shape"]]; mk = V.unp(z["masks"], H, W); have = {str(t): mk[i] for i, t in enumerate(z["texts"])}
    return texts, have
def wholen(t, obj):
    j = re.match(r"the (.*) of the (.*)$", t.strip())
    if j and (j.group(1) == j.group(2) or (len(j.group(1)) > 2 and j.group(1) in j.group(2))): return f"the whole {j.group(2)}"
    return t.strip()
def label(m, Om, om_found):
    a_ = m.sum(); cov = (m & Om).sum() / Om.sum(); inn = (m & Om).sum() / max(1, a_)
    if not om_found: return "No object mask", float(cov)
    return ("Whole object" if cov >= .8 else "Object part" if inn >= .5 else "Outside the object"), float(cov)
def build(s):  # tfz_prep.build 그대로, 정답 줄 (g · iou · v1 · final · kinds · 진단 · 층 통계 · 이름 글자 확인) 만 뺌
    sid = s["id"]; k = f"{DS}__{sid}"; z = np.load(f"{BO}/dump/{sid}.npz"); H, W, cm, cs, ua, Om, n7 = L.base(z); txt = str(z["concept_text"]); obj = GEN[sid]["object"]; out = []
    add = lambda ms, st_: out.extend((m, st_) for m in ms if m is not None and m.any())
    if len(cs): add([ua], "3")
    zg, ze, zs, z3 = ld(f"{AX}/gran/{k}.npz"), ld(f"{AX}/ex/{k}.npz"), ld(f"{AX}/ss/{k}.npz"), ld(f"{AX}/zoom/sam3/{k}.npz")
    A_ = lambda zz, kk: V.unp(zz[kk], H, W) if kk in zz.files and zz[kk].size else None
    if zg is not None and "G3" in zg.files: add(A_(zg, "G3"), "13")
    if ze is not None:
        ms, kk = A_(ze, "Epm"), "Epm"
        if ms is None: ms, kk = A_(ze, "Ep"), "Ep"
        if ms is not None: add([np.logical_or.reduce(ms[[i for i in range(len(ze[f"{kk}_s"])) if ze[f"{kk}_s"][i] >= .5] or [int(np.argmax(ze[f"{kk}_s"]))]])] if len(ze[f"{kk}_s"]) else [], "E±")
    if zg is not None and "Gsub" in zg.files and zg["Gsub"].size: add(A_(zg, "Gsub"), "Gsub")
    if z3 is not None and "Z2" in z3.files:
        ms = A_(z3, "Z2"); sc = z3["Z2_s"]
        if ms is not None and len(sc): add([np.logical_or.reduce(ms[[i for i in range(len(sc)) if sc[i] >= .5] or [int(np.argmax(sc))]])], "Z2-sam3")
    if zs is not None and "SSpt" in zs.files and zs["SSpt"].size: add(A_(zs, "SSpt"), "SSpt")
    out.sort(key=lambda c: RED.index(c[1])); keep = []
    def put(m, st_, nm=None, c=0):
        io = [V.iou(m, q["m"]) for q in keep]
        if io and max(io) >= .9:
            q = keep[int(np.argmax(io))]
            if st_ not in q["srcs"]: q["srcs"].append(st_)
            if nm is not None: q["names"].setdefault(st_, collections.Counter())[nm] += max(1, c)
            if st_ == "S": q["sc"] += c
            return 0
        keep.append(dict(m=m, srcs=[st_], names={st_: collections.Counter({nm: max(1, c)})} if nm is not None else {}, sc=c if st_ == "S" else 0, layer=LAYER[st_])); return 1
    for m, s_ in out: put(m, s_, txt if s_ in ("3", "E±", "Z2-sam3") else None)
    ms0 = [q["m"] for q in keep]; srcs0 = [q["srcs"] for q in keep]
    if Om.any(): Om = np.logical_or.reduce([Om] + [m for m in ms0 if (m & Om).sum() >= .5 * max(1, m.sum())])
    else:
        c13 = [m for m, s_ in zip(ms0, srcs0) if "13" in s_]; big = max(c13, key=lambda m: m.sum()) if c13 else None
        if big is not None: Om = Om | big
    om_found = bool(Om.any())
    if not om_found: Om = np.ones((H, W), bool)
    hi = [i for i in range(len(cs)) if cs[i] >= .3]; a1 = np.logical_or.reduce(cm[hi]) if hi else None
    if a1 is not None and a1.any(): put(a1, "3u", txt)
    texts, have = samples(sid); miss = 0
    for t, c in sorted(collections.Counter(texts).items(), key=lambda x: (-x[1], x[0])):
        if t not in have: miss += 1; continue
        m = rz(have[t], H, W)
        if m.any(): put(m, "S", t, c)
    PM = {}; zp = ld(f"{O}/parts/{sid}.npz")
    if zp is not None:
        ph_, pw = [int(v) for v in zp["shape"]]; pms = V.unp(zp["masks"], ph_, pw)
        for nm, m in zip([str(x) for x in zp["names"]], pms):
            m = rz(m, H, W)
            if m.any(): PM[f"the {nm} of the {obj}"] = m; put(m, "P", f"the {nm} of the {obj}")
    om_all = V.unp(z["obj"], H, W); osc = np.asarray(z["obj_scores"])
    for i in L.instances(om_all, osc)[:3]:
        if om_all[i].any(): put(om_all[i], "O", f"the whole {obj}")
    zr = ld(f"{O}/rex/{sid}.npz"); rex = None
    if zr is not None: rh, rw = [int(v) for v in zr["shape"]]; rex = rz(V.unp(zr["mask"][None], rh, rw)[0], H, W)
    if rex is not None and rex.any(): put(rex, "R", txt)
    zrp = ld(f"{O}/rexp/{sid}.npz")
    if zrp is not None and zrp["masks"].size:
        rh, rw = [int(v) for v in zrp["shape"]]
        for nm, m in zip([str(x) for x in zrp["names"]], V.unp(zrp["masks"], rh, rw)):
            m = rz(m, H, W)
            if m.any(): put(m, "RP", nm)
    pcs = []; zk = ld(f"{O}/pieces/{sid}.npz"); zk2 = ld(f"{O}/pieces_ss/{sid}.npz")
    ok = lambda m: m.any() and (m & Om).sum() >= .7 * m.sum() and m.sum() >= .02 * Om.sum()
    if om_found and zk is not None and zk["masks"].size:
        kh, kw = [int(v) for v in zk["shape"]]; km = [rz(m, H, W) for m in V.unp(zk["masks"], kh, kw)]
        pcs += [("K1", m) for m in [m for m in km if ok(m)][:15]]
    if om_found and zk2 is not None and "SSobj" in zk2.files and zk2["SSobj"].size:
        kh, kw = [int(v) for v in zk2["shape"]]; pcs += [("K2", m) for m in [rz(m, H, W) for m in V.unp(zk2["SSobj"], kh, kw)] if ok(m)]
    byn = collections.defaultdict(list)
    for st_, m in pcs:
        put(m, st_); best = max(((nm, (m & pm).sum() / m.sum()) for nm, pm in PM.items()), key=lambda x: x[1], default=(None, 0))
        if best[0] and best[1] >= .5: byn[best[0]].append(m)
    for nm, lst in sorted(byn.items()): put(np.logical_or.reduce(lst), "KU", nm)
    dc = next((q for q in keep if "3" in q["srcs"]), None)
    np.savez_compressed(f"{OUTD}/pool/{sid}.npz", masks=np.packbits(np.asarray([q["m"] for q in keep], bool), axis=-1) if keep else np.zeros((0,), np.uint8), shape=np.array([H, W]), om=np.packbits(Om, axis=-1))
    return dict(split=SPL, group=s["group"], fmt=F.fmt(s["trps"]), text=txt, object=obj, has_default=dc is not None, om_found=om_found, sample_missing=miss,
                pool=[dict(srcs=q["srcs"], layer=q["layer"], names={k_: dict(v_) for k_, v_ in q["names"].items()}, sc=q["sc"]) for q in keep])
def name_of(q, m, PMl, Om, om_found, obj):
    for st in NPRIO:
        if st in q["srcs"] and LAYER[st] <= LC and q["names"].get(st):
            return wholen(max(q["names"][st].items(), key=lambda x: (x[1], x[0]))[0] if st != "3" else next(iter(q["names"][st])), obj)
    if om_found and (m & Om).sum() >= .8 * Om.sum(): return f"the whole {obj}"
    b = max(((nm, V.iou(m, pm)) for nm, pm in PMl.items()), key=lambda x: x[1], default=(None, 0))
    return wholen(b[0], obj) if b[0] and b[1] >= .1 else "an unnamed region"
def pair_iou(M):
    if not len(M): return np.zeros((0, 0))
    X = M.reshape(len(M), -1).astype(np.float32); I = X @ X.T; a_ = np.diag(I); U = a_[:, None] + a_[None, :] - I
    return np.where(U > 0, I / np.maximum(U, 1), 0.0)
def split_named(reps, PI, lsrc, dflt):
    out = []
    for r in reps:
        mem = sorted(r["members"], key=lambda i: (0 if i in dflt else 1, -len(set(lsrc[i])), i))
        if r["name"] == "an unnamed region": subs = [(r["name"], mem)]
        else:
            sr = []
            for i in mem:
                h = next((x for x in sr if PI[i, x[0]] >= .5), None)
                if h: h.append(i)
                else: sr.append([i])
            subs = [(r["name"] if k == 0 else f'{r["name"]} (another region{"" if k == 1 else " " + str(k)})', x) for k, x in enumerate(sr)]
        for nm, x in subs:
            rep_ = sorted(x, key=lambda i: (0 if i in dflt else 1, -len(set(lsrc[i])), i))[0]
            out.append(dict(name=nm, rep=rep_, members=x, srcs=sorted({st for i in x for st in lsrc[i]}), default=any(i in dflt for i in x)))
    return [r for r in out if r["default"]] + sorted([r for r in out if not r["default"]], key=lambda r: (-len(r["srcs"]), r["rep"]))
def tables(s, ph):  # tfz_prep 2 차 J2k5 · J2k8 그대로 (iou · 진단 칸 없음)
    sid = s["id"]; z = np.load(f"{OUTD}/pool/{sid}.npz"); H, W = [int(v) for v in z["shape"]]; Om = V.unp(z["om"][None], H, W)[0]; allm = V.unp(z["masks"], H, W) if z["masks"].size else np.zeros((0, H, W), bool)
    obj = ph["object"]; txt = ph["text"]; idx = [i for i, q in enumerate(ph["pool"]) if q["layer"] <= LC]
    lsrc = {i: [st for st in ph["pool"][i]["srcs"] if LAYER[st] <= LC] for i in idx}; dflt = [i for i in idx if "3" in lsrc[i]]
    def nm_of(i, st): q = ph["pool"][i]; return (max(q["names"][st].items(), key=lambda x: (x[1], x[0]))[0] if q["names"].get(st) else txt)
    PI = pair_iou(allm); PMl = {}
    for i in idx:
        if "P" in lsrc[i]: PMl[nm_of(i, "P")] = allm[i]
    grp = collections.OrderedDict()
    for i in idx:
        q = dict(ph["pool"][i], srcs=lsrc[i]); grp.setdefault(name_of(q, allm[i], PMl, Om, ph["om_found"], obj), []).append(i)
    reps = []
    for nm, mem in grp.items():
        rep = sorted(mem, key=lambda i: (0 if i in dflt else 1, -len(set(lsrc[i])), i))[0]; gs = sorted({st for i in mem for st in lsrc[i]})
        reps.append(dict(name=nm, rep=rep, members=mem, srcs=gs, default=any(i in dflt for i in mem)))
    reps = [r for r in reps if r["default"]] + sorted([r for r in reps if not r["default"]], key=lambda r: (-len(r["srcs"]), r["rep"]))
    T = {}
    for TBn, rr in (("J2k5", split_named(reps, PI, lsrc, set(dflt))[:5]), ("J2k8", split_named(reps, PI, lsrc, set(dflt))[:8])):
        C2 = []
        for j, r in enumerate(rr):
            m = allm[r["rep"]]; lab, cov = label(m, Om, ph["om_found"]); lt = lab if lab in ("Outside the object", "No object mask") else f"{lab} (covers {cov:.0%} of the object)"
            C2.append(dict(cid=j, srcs=r["srcs"], name=r["name"], label=lab, cover=cov, npath=len(r["srcs"]), pool_idx=r["rep"], members=r["members"],
                           desc=f'C{j}: "{r["name"]}". {lt}. Found by {len(r["srcs"])} method{"s" if len(r["srcs"]) > 1 else ""}.'))
        T[TBn] = dict(id=sid, ds=DSN, trps=s["trps"], cat=ph["fmt"], cands=C2, image=s["image"])
    return T
PH = {}; GJ = collections.defaultdict(list); FAIL = []
for n, s in enumerate(BL):
    if s["id"] not in GEN or not os.path.exists(f"{BO}/dump/{s['id']}.npz"): FAIL.append((s["id"], "앞 단계 출력 없음")); continue
    try:
        PH[s["id"]] = build(s); T = tables(s, PH[s["id"]])
        for k_, v_ in T.items(): GJ[k_].append(v_)
    except Exception as e: FAIL.append((s["id"], repr(e)[:200]))
if not a.check:
    json.dump(PH, open(f"{OUTD}/photo_test.json", "w"), ensure_ascii=False)
    for k_, v_ in GJ.items(): json.dump(v_, open(f"{OUTD}/groups_test_{k_}.json", "w"), ensure_ascii=False)
    print("TP_PREP", TAG, "성공", len(PH), "실패", len(FAIL), "/", len(BL), flush=True)
    for x in FAIL[:20]: print("TP_PREP_FAIL", *x, flush=True)
else:  # 기존 tfz2 출력과 대조 (정답 칸은 비교에서 뺌)
    PO = json.load(open(f"{O}/photo.json")); GO = {k_: {g["id"]: g for g in json.load(open(f"{O}/groups_val_{k_}.json"))} for k_ in ("J2k5", "J2k8")}
    KC = ("cid", "srcs", "name", "label", "npath", "pool_idx", "members", "desc"); res = collections.Counter(); bad = []
    for sid, ph in PH.items():
        z0, z1 = np.load(f"{O}/pool/{sid}.npz"), np.load(f"{OUTD}/pool/{sid}.npz")
        same_m = all(np.array_equal(z0[k_], z1[k_]) for k_ in ("masks", "shape", "om")); po = PO[sid]
        same_p = [dict(srcs=q["srcs"], layer=q["layer"], names=q["names"], sc=q["sc"]) for q in po["pool"]] == ph["pool"] and all(po[k_] == ph[k_] for k_ in ("text", "object", "has_default", "om_found", "group", "fmt"))
        same_t = all([{k2: c[k2] for k2 in KC} for c in GO[k_][sid]["cands"]] == [{k2: c[k2] for k2 in KC} for c in t_["cands"]] and all(abs(c0["cover"] - c1["cover"]) < 1e-9 for c0, c1 in zip(GO[k_][sid]["cands"], t_["cands"]))
                     and all(GO[k_][sid][f] == t_[f] for f in ("ds", "trps", "cat", "image")) for k_, t_ in ((k_, next(g for g in GJ[k_] if g["id"] == sid)) for k_ in ("J2k5", "J2k8")))
        res["masks"] += same_m; res["photo"] += same_p; res["tables"] += same_t
        if not (same_m and same_p and same_t): bad.append(dict(id=sid, masks=same_m, photo=same_p, tables=same_t))
    print("TP_CHECK", TAG, "사진", len(PH), "실패", len(FAIL), "마스크 같음", res["masks"], "풀 기록 같음", res["photo"], "표 같음", res["tables"], "다름", json.dumps(bad, ensure_ascii=False), flush=True)
    for x in FAIL: print("TP_CHECK_FAIL", *x, flush=True)
