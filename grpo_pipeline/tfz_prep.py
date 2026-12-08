"""design_tfgrpo.md §28.A (층별 풀 · 통계) + §28.B (J0 · J2 판단 표) 준비 (CPU 1 개, env ipeval, cwd $P/ipe). 새 추론 없음. 3DOI 미사용.
층 (차례로, IoU ≥ 0.9 는 하나로 합치고 출처만 더함): L0 = 3 · 13 · E± · Gsub · Z2-sam3 · SSpt (tfm_bench prep 그대로) + 3u | L1 + S | L2 + P · O | L3 + R · RP | L4 + K1 · K2 · KU.
정답은 IoU · 진단 · 통계 · 그림에만. 층 선택 (§28.A) = 확인용 200 에서 L4 비율과 1%p 안의 가장 낮은 층.
python grpo_pipeline/tfz_prep.py → out/tfz/{pool/<id>.npz, pool_stats.json, photo.json, groups_{exp,val}_J0.json, groups_{exp,val}_J2.json, diag_J0.json, diag_J2.json}, figures/tfz/fail_L<k>.png"""
import json, os, re, sys, random, collections, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "grpo_pipeline"); import viz as V, comb_lib as L, tfy_fmt as F
import tfz_ds; TAG = os.environ.get("TFZ_TAG", "tfz"); D = tfz_ds.cfg(TAG); BN = D["bn"]  # §30.19-5: 데이터셋 표 (tfz → ragnet, tfz2 · 그 밖 → ragnet2, tfz3umd → umd, tfz3ra → ra)  # §30.9: TFZ_TAG=tfz2 → 새 묶음 + A1′ (J0 덜 겹치는 것부터, J2 이름 묶음 안 다른 자리 따로 · 보기 5 / 8)
P = os.environ["AFF_ROOT"]; O = f"{P}/out/{TAG}"; BO = f"{P}/out/bench/{TAG}ragnet"; AX = f"{O}/axes"; DS = f"{TAG}ragnet"; FD = f"figures/{TAG}"
for d in (f"{O}/pool", FD): os.makedirs(d, exist_ok=True)
EXP = json.load(open(f"{P}/out/tfx/bundles/{BN}_exp.json")); VAL = json.load(open(f"{P}/out/tfx/bundles/{BN}_val.json")); BI = {s["id"]: s for s in EXP + VAL}
GEN = {}; [GEN.update(json.load(open(f"{BO}/{f}"))) for f in sorted(os.listdir(BO)) if f.startswith("gen_")]
TFX = json.load(open(f"{P}/out/tfx/names/ragnet_0.json")); VAL0 = json.load(open(f"{P}/out/tfy/run/val_0.json"))  # 이름 일치 확인용만
SRC = {"3": "name→SAM3", "13": "point→SAM", "SSpt": "point→Semantic-SAM", "Z2-sam3": "zoom×2 name→SAM3", "E±": "name+example boxes→SAM3", "Gsub": "sub-piece of name mask (SAM auto)",
       "3u": "name→SAM3, all regions with score ≥ 0.3", "S": "another sampled name→SAM3", "P": "part name→SAM3", "O": "object name→SAM3 (one instance)",
       "R": "name→Rex-Omni boxes and points→SAM2", "RP": "part name→Rex-Omni→SAM2", "K1": "piece inside the object (SAM auto)", "K2": "piece inside the object (Semantic-SAM)", "KU": "union of pieces with the same part name"}
LAYER = {"3": 0, "13": 0, "E±": 0, "Gsub": 0, "Z2-sam3": 0, "SSpt": 0, "3u": 0, "S": 1, "P": 2, "O": 2, "R": 3, "RP": 3, "K1": 4, "K2": 4, "KU": 4}
NAMED = {"3", "Z2-sam3", "E±", "Gsub", "3u", "S", "P", "O", "R", "RP", "KU"}; RED = ["3", "13", "E±", "Gsub", "Z2-sam3", "SSpt"]
NPRIO = ["3", "S", "P", "RP", "O", "R", "3u", "E±", "Z2-sam3"]  # §28.B J2 이름 순서
NJ0 = 8; NJ2 = 5; NL = 5
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return 1.0 if U == 0 else I / (U + 1e-5)
def ld(p):
    try: return np.load(p)
    except FileNotFoundError: return None
def rz(m, H, W): return m if m.shape == (H, W) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
def gt(s, H, W, th=0): a = np.array(Image.open(s["gt"])); a = (a[..., 0] if a.ndim == 3 else a) > th; return rz(a, H, W)  # RAGNet: jpg > 0 (주 기준). th=127 = 비교 기준 (사용자 2026-11-24: 주 규약을 정할 때까지 두 기준 다 저장)
if not D["rag"]: gt = lambda s, H, W, th=0: rz(tfz_ds.gt_raw(s, TAG, th), H, W)  # §30.19-5: UMD = label_rank rank 1 (th 안 씀), ReasonAff = png > th
TH = dict(comp_min=.05, loc_in=.10, sev_hi=.5, sev_lo=.2, whole_obj=.7, whole_in=.5, small_in=.7, small_cov=.5, spill_cov=.5, spill_in=.5)  # tfk_diag.py 그대로
def comps(g):
    n, lab = cv2.connectedComponents(g.astype(np.uint8)); cs = [lab == i for i in range(1, n)]; return [c for c in cs if c.sum() >= TH["comp_min"] * g.sum()]
def diag(m, g, gc, Om, iou):
    I = (m & g).sum(); cov = I / max(1, g.sum()); inn = I / max(1, m.sum()); oo = m.sum() / max(1, Om.sum()); cc = [float((m & c).sum() / c.sum()) for c in gc]
    d = dict(cov=float(cov), inn=float(inn), of_obj=float(oo), comp_cov=cc, ngt=len(gc))
    if iou >= .5: k, t = "match", f"matches the correct region: covers {cov:.0%} of it, and {inn:.0%} of the candidate lies inside it."
    elif inn < TH["loc_in"]: k, t = "location", f"wrong location: only {inn:.0%} of the candidate lies inside the correct region; it covers {cov:.0%} of the correct region."
    elif len(gc) >= 2 and max(cc) >= TH["sev_hi"] and min(cc) < TH["sev_lo"]:
        k, t = "one_of_several", f"one of several: the correct region consists of {len(gc)} separate parts; this candidate covers " + ", ".join(f"part {i + 1} {x:.0%}" for i, x in enumerate(cc)) + "."
    elif oo >= TH["whole_obj"] and inn < TH["whole_in"]: k, t = "whole_object", f"whole object: the candidate is {oo:.0%} of the object's area, and only {inn:.0%} of it lies inside the correct region."
    elif inn >= TH["small_in"] and cov < TH["small_cov"]: k, t = "too_small", f"too small: {inn:.0%} of the candidate lies inside the correct region, but it covers only {cov:.0%} of the correct region."
    elif cov >= TH["spill_cov"] and inn < TH["spill_in"]: k, t = "spill", f"too large: it covers {cov:.0%} of the correct region, but only {inn:.0%} of the candidate lies inside it."
    else: k, t = "partial", f"partial overlap: it covers {cov:.0%} of the correct region, and {inn:.0%} of the candidate lies inside it."
    d.update(kind=k, text=t); return d
N5 = json.load(open(f"{O}/names5.json"))
def samples(sid, split):  # §28 (2026-11-23 사용자): 이름 5 번 뽑기는 P1 에서 정상 배치로 새로 만듦 (경험용 · 확인용 같은 방식)
    texts = [q["text"] for q in N5.get(sid, [])]; z = ld(f"{O}/samp/{sid}.npz")
    have = {}
    if z is not None: H, W = [int(v) for v in z["shape"]]; mk = V.unp(z["masks"], H, W); have = {str(t): mk[i] for i, t in enumerate(z["texts"])}
    return texts, have
def wholen(t, obj):
    j = re.match(r"the (.*) of the (.*)$", t.strip())
    if j and (j.group(1) == j.group(2) or (len(j.group(1)) > 2 and j.group(1) in j.group(2))): return f"the whole {j.group(2)}"
    return t.strip()
def label(m, Om, om_found):
    a = m.sum(); cov = (m & Om).sum() / Om.sum(); inn = (m & Om).sum() / max(1, a)
    if not om_found: return "No object mask", float(cov)
    return ("Whole object" if cov >= .8 else "Object part" if inn >= .5 else "Outside the object"), float(cov)
def describe(ms, srcs, snames, scnt, Om, om_found, txt):
    """tfl_prep.describe 와 같은 글 + §28.2 (경로 수, 물체 전체 / 부위 / 물체 밖). 예전 꼬리표 "covers whole object" 는 새 표시로 바꿈."""
    ys, xs = np.nonzero(Om); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    dt = cv2.distanceTransform(Om.astype(np.uint8), cv2.DIST_L2, 3); band = Om & (dt <= .15 * min(x1 - x0 + 1, y1 - y0 + 1))
    area = [m.sum() for m in ms]; rank = {}
    for st in ("13", "SSpt"):
        idx = sorted([i for i, ss in enumerate(srcs) if st in ss], key=lambda i: area[i])
        for r_, i in enumerate(idx): rank[(i, st)] = (r_ + 1, len(idx))
    C = []
    for i, m in enumerate(ms):
        a = m.sum(); src = []
        for st in srcs[i]:
            d = SRC.get(st, st)
            if st in NAMED: d += f' "{snames[i].get(st, txt)}"'
            if (i, st) in rank: d += f" (size {rank[(i, st)][0]} of {rank[(i, st)][1]}, small→large)"
            if st == "S": d += f" ({scnt[i]} of 5 name samples)"
            src.append(d)
        npth = len(set(srcs[i])); lab, cov = label(m, Om, om_found); inn = (m & Om).sum() / a
        lt = lab if lab in ("Outside the object", "No object mask") else f"{lab} (covers {cov:.0%} of the object)"
        yy, xx = np.nonzero(m); cx, cy = (xx.mean() - x0) / max(1, x1 - x0), (yy.mean() - y0) / max(1, y1 - y0)
        pos = ["upper", "middle", "lower"][min(2, max(0, int(cy * 3)))] + "-" + ["left", "center", "right"][min(2, max(0, int(cx * 3)))]
        tags = ["along object edge"] if (m & band).sum() / a >= .5 and cov < .8 else []
        ncomp = cv2.connectedComponents(m.astype(np.uint8))[0] - 1; rel = []
        for j, q in enumerate(ms):
            if j == i: continue
            inter = (m & q).sum()
            if inter >= .9 * q.sum(): rel.append(f"contains C{j}")
            elif inter >= .9 * a: rel.append(f"inside C{j}")
            elif V.iou(m, q) >= .3: rel.append(f"overlaps C{j}")
        desc = (f"C{i}: from {'; '.join(src)}. Same region from {npth} method{'s' if npth > 1 else ''}. {lt}. Area {a / Om.sum():.2f} of object ({inn:.0%} inside object), {pos} of object"
                + (", " + ", ".join(tags) if tags else "") + f", {ncomp} piece{'s' if ncomp > 1 else ''}" + (". " + ", ".join(rel) if rel else "") + ".")
        C.append(dict(cid=i, srcs=list(srcs[i]), desc=desc, npath=npth, label=lab, cover=cov))
    return C
# ---------- 1 차: 층별 풀 ----------
PH = {}; ST = collections.defaultdict(list)
def build(s, split):
    sid = s["id"]; k = f"{DS}__{sid}"; z = np.load(f"{BO}/dump/{sid}.npz"); H, W, cm, cs, ua, Om, n7 = L.base(z); txt = str(z["concept_text"]); obj = GEN[sid]["object"]; g = gt(s, H, W); out = []
    add = lambda ms, st_: out.extend((m, st_) for m in ms if m is not None and m.any())
    if len(cs): add([ua], "3")
    zg, ze, zs, z3 = ld(f"{AX}/gran/{k}.npz"), ld(f"{AX}/ex/{k}.npz"), ld(f"{AX}/ss/{k}.npz"), ld(f"{AX}/zoom/sam3/{k}.npz")
    A_ = lambda zz, kk: V.unp(zz[kk], H, W) if kk in zz.files and zz[kk].size else None
    if zg is not None and "G3" in zg.files: add(A_(zg, "G3"), "13")
    if ze is not None:  # tfm_bench prep 그대로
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
    if Om.any(): Om = np.logical_or.reduce([Om] + [m for m in ms0 if (m & Om).sum() >= .5 * max(1, m.sum())])  # F1F4 (3u 넣기 전)
    else:
        c13 = [m for m, s_ in zip(ms0, srcs0) if "13" in s_]; big = max(c13, key=lambda m: m.sum()) if c13 else None
        if big is not None: Om = Om | big
    om_found = bool(Om.any())
    if not om_found: Om = np.ones((H, W), bool)
    hi = [i for i in range(len(cs)) if cs[i] >= .3]; a1 = np.logical_or.reduce(cm[hi]) if hi else None  # A1
    if a1 is not None and a1.any(): put(a1, "3u", txt)
    texts, have = samples(sid, split); miss = 0  # L1
    for t, c in sorted(collections.Counter(texts).items(), key=lambda x: (-x[1], x[0])):
        if t not in have: miss += 1; continue
        m = rz(have[t], H, W)
        if m.any(): put(m, "S", t, c)
    PM = {}; zp = ld(f"{O}/parts/{sid}.npz")  # L2
    if zp is not None:
        ph, pw = [int(v) for v in zp["shape"]]; pms = V.unp(zp["masks"], ph, pw)
        for nm, m in zip([str(x) for x in zp["names"]], pms):
            m = rz(m, H, W)
            if m.any(): PM[f"the {nm} of the {obj}"] = m; put(m, "P", f"the {nm} of the {obj}")
    om_all = V.unp(z["obj"], H, W); osc = np.asarray(z["obj_scores"])
    for i in L.instances(om_all, osc)[:3]:
        if om_all[i].any(): put(om_all[i], "O", f"the whole {obj}")
    zr = ld(f"{O}/rex/{sid}.npz"); rex = None  # L3
    if zr is not None: rh, rw = [int(v) for v in zr["shape"]]; rex = rz(V.unp(zr["mask"][None], rh, rw)[0], H, W)
    if rex is not None and rex.any(): put(rex, "R", txt)
    zrp = ld(f"{O}/rexp/{sid}.npz")
    if zrp is not None and zrp["masks"].size:
        rh, rw = [int(v) for v in zrp["shape"]]
        for nm, m in zip([str(x) for x in zrp["names"]], V.unp(zrp["masks"], rh, rw)):
            m = rz(m, H, W)
            if m.any(): put(m, "RP", nm)
    pcs = []; zk = ld(f"{O}/pieces/{sid}.npz"); zk2 = ld(f"{O}/pieces_ss/{sid}.npz")  # L4 (F1F4 안 70% 이상, 물체 면적 2% 이상; K1 예측 IoU 상위 15)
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
    g127 = gt(s, H, W, 127)
    for q in keep: q["iou"] = rag(q["m"], g); q["iou127"] = rag(q["m"], g127)
    empty = rag(np.zeros((H, W), bool), g); empty127 = rag(np.zeros((H, W), bool), g127); dc = next((q for q in keep if "3" in q["srcs"]), None)
    v1 = dc["iou"] if dc else empty; fin = v1 if dc else (rag(rex, g) if rex is not None else empty)
    best = [max([q["iou"] for q in keep if q["layer"] <= l] or [0.0]) for l in range(NL)]; ncand = [sum(q["layer"] <= l for q in keep) for l in range(NL)]
    bq = [max([q for q in keep if q["layer"] <= l] or [None], key=lambda q: q["iou"] if q else 0) for l in range(NL)]
    gc = comps(g); oall = om_all.any(axis=0) if len(om_all) else np.zeros((H, W), bool); omiss = bool(g.any() and (oall & g).sum() < .5 * g.sum())
    kinds = [("gt_empty" if not g.any() else "object_miss" if omiss else diag(b["m"], g, gc, Om, b["iou"])["kind"] if b else "no_candidate") if best[l] < .5 else "ok" for l, b in enumerate(bq)]
    cat = s["object"].split("/")[0].lower() if "object" in s else None; ow = [w.rstrip("s") for w in obj.lower().split()]; cw = [w.rstrip("s") for w in re.split(r"[ _-]", cat) if len(w) >= 3] if cat is not None else []
    str_wrong = not (any(w in ow for w in cw) or obj.lower() in cat) if cat is not None else False  # ReasonAff: 묶음에 물체 이름 없음 → 이름 글자 확인 안 함 (str_check False)
    np.savez_compressed(f"{O}/pool/{sid}.npz", masks=np.packbits(np.asarray([q["m"] for q in keep], bool), axis=-1) if keep else np.zeros((0,), np.uint8), shape=np.array([H, W]), om=np.packbits(Om, axis=-1))
    st_f, st_c = tfz_ds.stratum(s, TAG)
    PH[sid] = dict(split=split, group=s["group"], tool=F.tool(s["object"]) if D["rag"] else None, fmt=F.fmt(s["trps"]), text=txt, object=obj, has_default=dc is not None, v1=v1, v1_127=dc["iou127"] if dc else empty127, final=fin, empty_iou=empty, empty_iou127=empty127, gt_empty=not g.any(),
                   om_found=om_found, best=best, ncand=ncand, kinds=kinds, obj_miss=omiss, str_wrong=str_wrong, sample_missing=miss, ngt=len(gc),
                   pool=[dict(srcs=q["srcs"], layer=q["layer"], iou=q["iou"], iou127=q["iou127"], names={k_: dict(v_) for k_, v_ in q["names"].items()}, sc=q["sc"]) for q in keep],
                   **({} if D["rag"] else dict(stratum=st_f, stratum_coarse=st_c, str_check=cat is not None)))
for split, S in (("exp", EXP), ("val", VAL)):
    for n, s in enumerate(S):
        if s["id"] not in GEN: print("이름 없음", s["id"]); continue
        build(s, split)
        if n % 50 == 0: print(split, n, s["id"][:30], PH[s["id"]]["ncand"], flush=True)
# ---------- 층 통계 · 층 고르기 ----------
norm = lambda t: " ".join(str(t).lower().split()); STS = {}
for split in ("val", "exp"):
    ids = [i for i in PH if PH[i]["split"] == split]; n = len(ids); r = dict(n=n, gt_empty=sum(PH[i]["gt_empty"] for i in ids), layers=[])
    for l in range(NL):
        fail = [i for i in ids if PH[i]["best"][l] < .5]
        r["layers"].append(dict(layer=f"L{l}", gt_in_pool=1 - len(fail) / n, gt_in_pool_nonempty=sum(PH[i]["best"][l] >= .5 for i in ids if not PH[i]["gt_empty"]) / max(1, sum(not PH[i]["gt_empty"] for i in ids)),
                                upper=float(np.mean([PH[i]["best"][l] for i in ids])), cands=float(np.mean([PH[i]["ncand"][l] for i in ids])), n_fail=len(fail),
                                fail_kinds=dict(collections.Counter(PH[i]["kinds"][l] for i in fail)), fail_by_tool=dict(collections.Counter(PH[i]["tool"] for i in fail))))
    f0 = [i for i in ids if PH[i]["best"][0] < .5 and not PH[i]["gt_empty"]]
    r["hyp_L0_fail"] = dict(n=len(f0), name_wrong_mask=sum(PH[i]["obj_miss"] for i in f0), name_wrong_str=sum(PH[i]["str_wrong"] for i in f0), either=sum(PH[i]["obj_miss"] or PH[i]["str_wrong"] for i in f0),
                            base_rate_mask=sum(PH[i]["obj_miss"] for i in ids if not PH[i]["gt_empty"]), base_rate_str=sum(PH[i]["str_wrong"] for i in ids if not PH[i]["gt_empty"]))
    r["v1"] = float(np.mean([PH[i]["v1"] for i in ids])); r["final"] = float(np.mean([PH[i]["final"] for i in ids])); r["no_default"] = sum(not PH[i]["has_default"] for i in ids)
    r["sample_missing"] = sum(PH[i]["sample_missing"] for i in ids)
    if split == "val": r["name_same_as_val0"] = sum(norm(PH[i]["text"]) == norm(VAL0[i]["text"]) for i in ids if i in VAL0); r["name_same_as_tfx"] = sum(norm(PH[i]["text"]) == norm(TFX[i]["greedy"]["text"]) for i in ids if i in TFX)
    STS[split] = r; print("TFZ_LAYERS", split, json.dumps({k: v for k, v in r.items() if k != "layers"}, ensure_ascii=False), flush=True)
    for x in r["layers"]: print("  ", json.dumps(x, ensure_ascii=False), flush=True)
LV = [x["gt_in_pool"] for x in STS["val"]["layers"]]; LC = next(l for l in range(NL) if LV[l] >= LV[-1] - .01) if TAG == "tfz" else NL - 1; STS["chosen_layer"] = LC  # §30.9: 새 묶음은 L4 풀 고정 (사용자 "새 묶음에서 L4 풀")
print("TFZ_CHOSEN_LAYER", f"L{LC}", [round(v, 3) for v in LV], flush=True)
# ---------- 2 차: J0 · J2 판단 표 (고른 층) ----------
def name_of(q, m, PMl, Om, om_found, obj):
    for st in NPRIO:
        if st in q["srcs"] and LAYER[st] <= LC and q["names"].get(st):
            return wholen(max(q["names"][st].items(), key=lambda x: (x[1], x[0]))[0] if st != "3" else next(iter(q["names"][st])), obj)
    if om_found and (m & Om).sum() >= .8 * Om.sum(): return f"the whole {obj}"
    b = max(((nm, V.iou(m, pm)) for nm, pm in PMl.items()), key=lambda x: x[1], default=(None, 0))
    return wholen(b[0], obj) if b[0] and b[1] >= .1 else "an unnamed region"
GJ = collections.defaultdict(list); DJ = collections.defaultdict(dict); TBS = ["J0", "J2"] if TAG == "tfz" else ["J0", "J2k5", "J2k8"]
def pair_iou(M):  # tfz_a1.pair_iou 그대로
    if not len(M): return np.zeros((0, 0))
    X = M.reshape(len(M), -1).astype(np.float32); I = X @ X.T; a = np.diag(I); U = a[:, None] + a[None, :] - I
    return np.where(U > 0, I / np.maximum(U, 1), 0.0)
def j0_div(order, lsrc, dflt, PI, k):  # §30.9 A1′ J0 (b): 경로 수가 같으면 이미 뽑은 후보와의 최대 IoU 가 가장 작은 것부터 (같으면 풀 순서) — tfz_a1p.j0_pick mode b 그대로
    sel = [i for i in order if i in dflt][:k]; tiers = collections.OrderedDict()
    for i in [i for i in order if i not in dflt]: tiers.setdefault(len(set(lsrc[i])), []).append(i)
    for npth in sorted(tiers, reverse=True):
        T = list(tiers[npth])
        while T and len(sel) < k:
            i = min(T, key=lambda i: (max([PI[i, j] for j in sel] or [0.0]), i)); sel.append(i); T.remove(i)
    return sel[:k]
def split_named(reps, PI, lsrc, dflt):  # §30.9 A1′ J2 (i): 이름 묶음 안에서 대표와 IoU < 0.5 인 구성 후보를 따로 보기로 ("<이름> (another region)") — tfz_a1p.regroup(split_named=True) 그대로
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
for sid, ph in PH.items():
    s = BI[sid]; z = np.load(f"{O}/pool/{sid}.npz"); H, W = [int(v) for v in z["shape"]]; Om = V.unp(z["om"][None], H, W)[0]; allm = V.unp(z["masks"], H, W) if z["masks"].size else np.zeros((0, H, W), bool)
    g = gt(s, H, W); gc = comps(g); obj = ph["object"]; txt = ph["text"]
    idx = [i for i, q in enumerate(ph["pool"]) if q["layer"] <= LC]
    lsrc = {i: [st for st in ph["pool"][i]["srcs"] if LAYER[st] <= LC] for i in idx}
    dflt = [i for i in idx if "3" in lsrc[i]]
    order = dflt + sorted([i for i in idx if i not in dflt], key=lambda i: (-len(set(lsrc[i])), i))
    def nm_of(i, st): q = ph["pool"][i]; return (max(q["names"][st].items(), key=lambda x: (x[1], x[0]))[0] if q["names"].get(st) else txt)
    # J0 (J1 도 같은 표): 경로 수 상위 8, 기본은 항상
    PI = pair_iou(allm) if TAG != "tfz" else None
    sel = order[:NJ0] if TAG == "tfz" else j0_div(order, lsrc, set(dflt), PI, NJ0)
    C = describe([allm[i] for i in sel], [lsrc[i] for i in sel], [{st: nm_of(i, st) for st in lsrc[i]} for i in sel], [ph["pool"][i]["sc"] if "S" in lsrc[i] else 0 for i in sel], Om, ph["om_found"], txt) if sel else []
    for c, i in zip(C, sel): c["iou"] = ph["pool"][i]["iou"]; c["iou127"] = ph["pool"][i]["iou127"]; c["pool_idx"] = i
    GJ[(ph["split"], "J0")].append(dict(id=sid, ds=D["name"], trps=s["trps"], cat=ph["fmt"], cands=C, image=s["image"]))
    DJ["J0"][sid] = dict(ngt=len(gc), cands={str(c["cid"]): diag(allm[c["pool_idx"]], g, gc, Om, c["iou"]) for c in C})
    # J2: 이름 묶음, 최대 5 (기본 묶음은 항상)
    PMl = {}
    if LC >= 2:
        for i in idx:
            if "P" in lsrc[i]: PMl[nm_of(i, "P")] = allm[i]
    grp = collections.OrderedDict()
    for i in idx:
        q = dict(ph["pool"][i], srcs=lsrc[i]); grp.setdefault(name_of(q, allm[i], PMl, Om, ph["om_found"], obj), []).append(i)
    reps = []
    for nm, mem in grp.items():
        rep = sorted(mem, key=lambda i: (0 if i in dflt else 1, -len(set(lsrc[i])), i))[0]  # 기본 묶음의 대표 = 기본 후보 (갈리면 기본 = v1 유지)
        gs = sorted({st for i in mem for st in lsrc[i]})
        reps.append(dict(name=nm, rep=rep, members=mem, srcs=gs, default=any(i in dflt for i in mem)))
    reps = [r for r in reps if r["default"]] + sorted([r for r in reps if not r["default"]], key=lambda r: (-len(r["srcs"]), r["rep"]))
    VARS = [("J2", reps[:NJ2])] if TAG == "tfz" else [("J2k5", split_named(reps, PI, lsrc, set(dflt))[:5]), ("J2k8", split_named(reps, PI, lsrc, set(dflt))[:8])]
    for TBn, reps in VARS:
     C2 = []
     for j, r in enumerate(reps):
        m = allm[r["rep"]]; lab, cov = label(m, Om, ph["om_found"]); lt = lab if lab in ("Outside the object", "No object mask") else f"{lab} (covers {cov:.0%} of the object)"
        C2.append(dict(cid=j, srcs=r["srcs"], name=r["name"], label=lab, cover=cov, npath=len(r["srcs"]), iou=ph["pool"][r["rep"]]["iou"], iou127=ph["pool"][r["rep"]]["iou127"], pool_idx=r["rep"], members=r["members"],
                       desc=f'C{j}: "{r["name"]}". {lt}. Found by {len(r["srcs"])} method{"s" if len(r["srcs"]) > 1 else ""}.'))
     GJ[(ph["split"], TBn)].append(dict(id=sid, ds=D["name"], trps=s["trps"], cat=ph["fmt"], cands=C2, image=s["image"]))
     DJ[TBn][sid] = dict(ngt=len(gc), cands={str(c["cid"]): diag(allm[c["pool_idx"]], g, gc, Om, c["iou"]) for c in C2})
for (split, j), v in GJ.items(): json.dump(v, open(f"{O}/groups_{split}_{j}.json", "w"), ensure_ascii=False)
for j in TBS: json.dump(dict(th=TH, diag=DJ[j]), open(f"{O}/diag_{j}.json", "w"), ensure_ascii=False)
for split in ("val", "exp"):
    for j in TBS:
        G_ = GJ[(split, j)]; n = len(G_)
        STS[split][f"shown_{j}"] = dict(gt_in_shown=sum(max([c["iou"] for c in g_["cands"]] or [0]) >= .5 for g_ in G_) / n, upper=float(np.mean([max([c["iou"] for c in g_["cands"]] or [PH[g_["id"]]["empty_iou"]]) for g_ in G_])),
                                         cands=float(np.mean([len(g_["cands"]) for g_ in G_])), default_best=sum(any("3" in c["srcs"] for c in g_["cands"]) and max(c["iou"] for c in g_["cands"] if "3" in c["srcs"]) >= max(c["iou"] for c in g_["cands"]) - .02 for g_ in G_ if g_["cands"]) / n)
        print("TFZ_SHOWN", split, j, STS[split][f"shown_{j}"], flush=True)
json.dump(PH, open(f"{O}/photo.json", "w"), ensure_ascii=False); json.dump(STS, open(f"{O}/pool_stats.json", "w"), indent=1, ensure_ascii=False)
# ---------- 그림: 층마다 아직 정답 후보가 없는 확인용 사진 6 장 (seed 0) ----------
try: FT = ImageFont.truetype(os.environ.get("VIZ_FONT", ""), 15)
except Exception: FT = ImageFont.load_default()
def ov(img, m, col, a=.45):
    x = img.copy(); x[m] = (x[m] * (1 - a) + np.array(col) * a).astype(np.uint8); cs_, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(x, cs_, -1, col, 2); return x
for l in range(NL):
    ids = sorted(i for i in PH if PH[i]["split"] == "val" and PH[i]["best"][l] < .5); random.Random(0).shuffle(ids); tiles = []
    for sid in ids[:6]:
        ph = PH[sid]; z = np.load(f"{O}/pool/{sid}.npz"); H, W = [int(v) for v in z["shape"]]; allm = V.unp(z["masks"], H, W) if z["masks"].size else np.zeros((0, H, W), bool)
        img = np.array(Image.open(BI[sid]["image"]).convert("RGB").resize((W, H))); g = gt(BI[sid], H, W)
        cand = [(i, q) for i, q in enumerate(ph["pool"]) if q["layer"] <= l]; bi = max(cand, key=lambda x: x[1]["iou"]) if cand else None; di = next((i for i, q in cand if "3" in q["srcs"]), None)
        pans = [(ov(img, g, (0, 200, 0)) if g.any() else img, "GT" + ("" if g.any() else " (empty)")), (ov(img, allm[di], (220, 0, 0)) if di is not None else img, f"default {ph['pool'][di]['iou']:.2f}" if di is not None else "no default"),
                (ov(img, allm[bi[0]], (0, 90, 255)) if bi else img, f"best L{l} {'+'.join(bi[1]['srcs'])} {bi[1]['iou']:.2f}" if bi else "no candidate")]
        row = []
        for im_, t in pans:
            im_ = Image.fromarray(im_); sc = 300 / max(im_.size); im_ = im_.resize((int(im_.width * sc), int(im_.height * sc))); cv_ = Image.new("RGB", (300, 330), "white"); cv_.paste(im_, (0, 30)); ImageDraw.Draw(cv_).text((4, 6), t[:40], fill="black", font=FT); row.append(cv_)
        rw = Image.new("RGB", (900, 390), "white"); [rw.paste(x, (300 * j, 58)) for j, x in enumerate(row)]
        dr = ImageDraw.Draw(rw); dr.text((4, 4), f"{BI[sid]['trps'][:95]}", fill="black", font=FT); dr.text((4, 28), f"{sid[:40]} | GT obj {BI[sid].get('object', '-')} | v1 \"{ph['text']}\" | type {ph['kinds'][l]} | {ph['tool']}", fill="black", font=FT); tiles.append(rw)
    if tiles: fig = Image.new("RGB", (900, 390 * len(tiles)), "white"); [fig.paste(t, (0, 390 * j)) for j, t in enumerate(tiles)]; fig.save(f"{FD}/fail_L{l}.png")
print("TFZ_PREP_DONE", {k: len(v) for k, v in GJ.items()}, f"L{LC}")
