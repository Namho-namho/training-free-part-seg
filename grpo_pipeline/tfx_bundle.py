"""design_tfgrpo.md §26 1 단계: 벤치마크별 설계용 묶음 (학습 쪽 데이터, 경험용 100 + 확인용 200). CPU, env ipeval, cwd $P/ipe. test 미실행.
python grpo_pipeline/tfx_bundle.py ra|ragnet|umd
- ra:     ReasonAff train_new 1800 (Affordance-R1 학습 데이터). test 600 (ReasonAff · InstructPart) 과 같은 사진은 뺌 (32×32 회색 축소본 거리 + 256 폭 화소 차로 확인). 같은 사진의 여러 부위는 한 묶음(그룹)으로 묶어 경험용 · 확인용을 그룹 단위로 나눔.
- ragnet: RAGNet egoobjects_easy_reasoning_train 12729 (3DOI easy val 과 같은 필드 · '물체 이름이 든 쉬운 지시문' · jpg 마스크 > 0). 영상 id (파일 이름 앞부분) 단위로 나눔. 3DOI test 1012 장과 축소본 거리로 겹침 확인.
- umd:    UMD 평가에 안 쓰는 프레임 (파일 번호 % 30 == 16; 평가는 % 30 == 1, A4 는 위치 % 30 == 2). 도구(105 개) 단위로 경험용 · 확인용을 나눔 (종류마다 약 1/3 경험용). 프레임마다 {고유 행동, grasp} 두 쌍 = 경험용 50 프레임 · 확인용 100 프레임.
출력: out/tfx/bundles/<b>_{exp,val}.json, out/tfx/bundles/<b>_check.json, figures/tfx/bundle_<b>.png"""
import json, os, re, sys, io, random, collections, pickle, zipfile, numpy as np, cv2
from PIL import Image
sys.path.insert(0, "grpo_pipeline"); import viz as V
P = os.environ["AFF_ROOT"]; B = os.environ["DATA_ROOT"]; O = f"{P}/out/tfx/bundles"; F = "figures/tfx"; os.makedirs(O, exist_ok=True); os.makedirs(F, exist_ok=True)
b = sys.argv[1]; NE, NV = 100, 200
def th_arr(g):
    g = g if g.ndim == 2 else cv2.cvtColor(g, cv2.COLOR_RGB2GRAY); h, w = g.shape; return cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32), w / h
def th_file(p): return th_arr(cv2.imread(p, cv2.IMREAD_GRAYSCALE))
def near(t, ar, A, R, use_ar=False):
    """가로세로비는 쓰지 않음 (2026-11-22 수정: ReasonAff train 사진은 정사각형으로 크기가 바뀌어 있어 비율 조건이 같은 사진을 놓침)."""
    d = np.abs(A - t[None]).mean(axis=(1, 2))
    if use_ar: d = np.where(np.abs(R - ar) / ar < .03, d, 1e9)
    j = int(np.argmin(d)); return j, float(d[j])
def mad(a, b_):
    a = cv2.resize(a, (256, 256)).astype(np.float32); c = cv2.resize(b_, (256, 256)).astype(np.float32); return float(np.abs(a - c).mean())
def split_groups(items, gkey, seed=0):
    """그룹 단위로 섞어 경험용 NE · 확인용 NV 행을 채움. 마지막 그룹이 넘치면 그 그룹의 남는 행은 버림 (다른 쪽으로 안 감)."""
    gs = collections.defaultdict(list); [gs[gkey(x)].append(x) for x in items]; ks = sorted(gs); random.Random(seed).shuffle(ks); E, Vv, used = [], [], set()
    for k in ks:
        if len(E) < NE: E += gs[k][:NE - len(E)]; used.add(k)
        elif len(Vv) < NV: Vv += gs[k][:NV - len(Vv)]
        else: break
    return E, Vv
def fig(rows, name, title, gt_fn):
    random.seed(0); pk = random.sample(rows, min(8, len(rows))); cards = []
    for s in pk:
        im = V.load_rgb(s["image"]); g = gt_fn(s, im.shape[:2]); cards.append(V.card(V.panel(im, g, [g], [(0, 110, 230)], size=230, alpha=.45), s["id"][:34], s["trps"][:52], 230, th=40, fs=10))
    rws = [V.row(cards[i:i + 4], gap=4) for i in range(0, len(cards), 4)]; V.stack(rws, header=title).save(f"{F}/{name}.png")
chk = dict(bundle=b)
if b == "ra":
    from datasets import load_from_disk
    D = load_from_disk(f"{B}/reasonaff/train_new")["train"]; meta = D.remove_columns(["image", "mask"]).to_list(); print("train", len(meta), flush=True)
    T = json.load(open(f"{B}/reasonaff/reasonaff_samples.json")); IPD = f"{P}/data/instructpart_test"; ipt = sorted(f for f in os.listdir(f"{IPD}/images"))
    # ReasonAff test 600 = InstructPart test 600 (0 단계: 사진 · 정답 · 부위 이름 600/600 같음) → InstructPart test 와만 비교 (부위 이름이 파일 이름에 있음)
    tt = [th_file(f"{IPD}/images/{f}") for f in ipt]; TA = np.stack([x[0] for x in tt]); TR = np.array([x[1] for x in tt]); tpath = [f"{IPD}/images/{f}" for f in ipt]
    dsg = []
    for d_ in ("dev50", "dev100", "pool"):
        dd = f"{os.environ['AFF_CODE']}/data/{d_}/images"; dsg += [f"{dd}/{f}" for f in sorted(os.listdir(dd))] if os.path.isdir(dd) else []
    dt = [th_file(p) for p in dsg]; DA = np.stack([x[0] for x in dt]); DR = np.array([x[1] for x in dt]); print("test 축소본", len(tt), "설계용 IP 사진", len(dsg), flush=True)
    TH = []; flag = []; dmin = []; insgn = []; dup = []; DI = D.select_columns(["image"]); print("train 사진 크기 예", [DI[k]["image"].size for k in range(3)], flush=True)
    for i in range(len(D)):
        x = DI[i]; im = np.array(x["image"].convert("RGB")); t, ar = th_arr(im); TH.append((t, ar)); j, d = near(t, ar, TA, TR); dmin.append(d)
        same = d < 12 and mad(cv2.imread(tpath[j])[:, :, ::-1], im) < 8; flag.append(same)
        if same:
            gt_t = V.gtm(tpath[j].replace("/images/", "/masks/").rsplit(".", 1)[0] + ".png"); mtr = np.array(D[i]["mask"]) != 0; mtr = cv2.resize(mtr.astype(np.uint8), (gt_t.shape[1], gt_t.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            u = np.logical_or(gt_t, mtr).sum(); dup.append(dict(train=meta[i]["id"], train_part=meta[i]["part_name"], test=os.path.basename(tpath[j]), gt_iou=float(np.logical_and(gt_t, mtr).sum() / u) if u else 1.0, problem=meta[i]["problem"]))
        jd, dd2 = near(t, ar, DA, DR); insgn.append(bool(dd2 < 12 and mad(cv2.imread(dsg[jd])[:, :, ::-1], im) < 8))
        if i % 300 == 0: print("확인", i, round(d, 2), same, flush=True)
    # 같은 사진 묶기 (train 안): 축소본 거리 < 12 → union-find
    A = np.stack([t for t, _ in TH]); R = np.array([a for _, a in TH]); par = list(range(len(A)))
    def fd(u):
        while par[u] != u: par[u] = par[par[u]]; u = par[u]
        return u
    for i in range(len(A)):
        d = np.abs(A[i + 1:] - A[i][None]).mean(axis=(1, 2)); ok = d < 12
        for j in np.nonzero(ok)[0]: par[fd(i)] = fd(i + 1 + int(j))
    grp = [fd(i) for i in range(len(A))]
    items = [dict(idx=i, id=f"ra_{meta[i]['id']}", group=f"g{grp[i]}") for i in range(len(D)) if not flag[i]]
    E, Vv = split_groups(items, lambda x: x["group"]); os.makedirs(f"{B}/reasonaff/bundle/images", exist_ok=True); os.makedirs(f"{B}/reasonaff/bundle/masks", exist_ok=True)
    def out(xs, tag):
        S = []
        for x in xs:
            r = D[x["idx"]]; ip, mp = f"{B}/reasonaff/bundle/images/{x['id']}.png", f"{B}/reasonaff/bundle/masks/{x['id']}.png"; m = np.array(r["mask"]) != 0
            if not os.path.exists(ip): r["image"].convert("RGB").save(ip)
            if not os.path.exists(mp): Image.fromarray(m.astype(np.uint8) * 255).save(mp)
            S.append(dict(id=x["id"], image=ip, gt=mp, trps=r["problem"], part_name=r["part_name"], aff_name=r["aff_name"], group=x["group"], split=tag, in_design_ip=insgn[x["idx"]], gt_empty=not m.any()))
        json.dump(S, open(f"{O}/ra_{tag}.json", "w"), indent=0, ensure_ascii=False); return S
    SE, SV = out(E, "exp"), out(Vv, "val")
    json.dump(dup, open(f"{O}/ra_train_test_dup.json", "w"), indent=1, ensure_ascii=False)
    chk.update(n_train=len(D), same_as_test=int(sum(flag)), same_as_test_same_part=sum(x["gt_iou"] >= .9 for x in dup), same_as_test_parts=collections.Counter(f'{x["train_part"]} | {x["test"].rsplit("-", 1)[-1][:-4]}' for x in dup).most_common(10), test_dist_median=float(np.median(dmin)), test_dist_min=float(np.min(dmin)), n_groups=len(set(grp)), multi_row_groups=sum(1 for g, c in collections.Counter(grp).items() if c > 1),
               exp=len(SE), val=len(SV), group_overlap_exp_val=len({s["group"] for s in SE} & {s["group"] for s in SV}), id_overlap=len({s["id"] for s in SE} & {s["id"] for s in SV}),
               in_design_ip_exp=sum(s["in_design_ip"] for s in SE), in_design_ip_val=sum(s["in_design_ip"] for s in SV), gt_empty=sum(s["gt_empty"] for s in SE + SV),
               same_problem_as_test=sum(meta[x["idx"]]["problem"] in {t["trps"] for t in T} for x in E + Vv), parts_val=collections.Counter(s["part_name"] for s in SV).most_common(12))
    fig(SV, "bundle_ra", "§26 ReasonAff 확인용 묶음 무작위 8 장 (seed 0) | 파랑 = 정답", lambda s, hw: V.gtm(s["gt"], hw))
elif b == "ragnet":
    Z = zipfile.ZipFile(f"{B}/ragnet/data.zip"); names = set(Z.namelist()); d = pickle.loads(Z.read("data/egoobjects_easy_reasoning_train.pkl")); print("ego easy", len(d), flush=True)
    T = json.load(open(f"{B}/3doi/3doi_samples.json")); tt = [th_file(t["image"]) for t in T]; TA = np.stack([x[0] for x in tt]); TR = np.array([x[1] for x in tt])
    vid = lambda x: os.path.basename(x["frame_path"]).split("_")[0]
    items = [dict(k=i, id=f"ego_{i:05d}_{os.path.basename(x['frame_path']).rsplit('.', 1)[0]}", vid=vid(x)) for i, x in enumerate(d) if re.sub("/+", "/", x["frame_path"].lstrip("./")) in names]
    print("파일 있음", len(items), "영상 수", len({x["vid"] for x in items}), flush=True)
    # test 와 같은 사진은 빼야 하므로, 넉넉히 골라 확인 뒤 채움
    gs = collections.defaultdict(list); [gs[x["vid"]].append(x) for x in items]; ks = sorted(gs); random.Random(0).shuffle(ks)
    D_ = f"{B}/ragnet/bundle"; os.makedirs(f"{D_}/images", exist_ok=True); os.makedirs(f"{D_}/masks", exist_ok=True); E, Vv, drop, dmin = [], [], 0, []
    rd = lambda p: Z.read(re.sub("/+", "/", p.lstrip("./")))
    for k in ks:
        tgt = E if len(E) < NE else Vv if len(Vv) < NV else None
        if tgt is None: break
        x = random.Random(k).choice(gs[k]); r = d[x["k"]]; im = cv2.imdecode(np.frombuffer(rd(r["frame_path"]), np.uint8), cv2.IMREAD_COLOR); t, ar = th_arr(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)); j, dd = near(t, ar, TA, TR); dmin.append(dd)
        if dd < 12 and mad(cv2.imread(T[j]["image"]), im) < 8: drop += 1; continue
        ip, mp = f"{D_}/images/{x['id']}.jpg", f"{D_}/masks/{x['id']}.jpg"
        for dst, src in ((ip, r["frame_path"]), (mp, r["mask_path"])):
            if not os.path.exists(dst) or os.path.getsize(dst) == 0: data = rd(src); open(dst, "wb").write(data)
        g = np.array(Image.open(mp)); g = (g[..., 0] if g.ndim == 3 else g) > 0
        tgt.append(dict(id=x["id"], image=ip, gt=mp, trps=r["question"], object=r["task_object_class"], answer=r.get("answer"), group=x["vid"], split="exp" if tgt is E else "val", gt_empty=not g.any()))
    json.dump(E, open(f"{O}/ragnet_exp.json", "w"), indent=0, ensure_ascii=False); json.dump(Vv, open(f"{O}/ragnet_val.json", "w"), indent=0, ensure_ascii=False)
    chk.update(n_source=len(d), n_with_file=len(items), n_videos=len(gs), one_frame_per_video=True, dropped_same_as_test=drop, test_dist_min=float(np.min(dmin)), test_dist_median=float(np.median(dmin)),
               exp=len(E), val=len(Vv), group_overlap_exp_val=len({s["group"] for s in E} & {s["group"] for s in Vv}), gt_empty=sum(s["gt_empty"] for s in E + Vv),
               question_has_object=sum(s["object"].lower() in s["trps"].lower() for s in E + Vv), objects_val=collections.Counter(s["object"] for s in Vv).most_common(12))
    fig(Vv, "bundle_ragnet", "§26 RAGNet(EgoObjects 쉬운 지시문) 확인용 묶음 무작위 8 장 (seed 0) | 파랑 = 정답 (jpg > 0)", lambda s, hw: (lambda g: (g[..., 0] if g.ndim == 3 else g) > 0)(np.array(Image.open(s["gt"]))))
else:
    import scipy.io
    U = f"{B}/umd/part-affordance-dataset/tools"
    AM = {"knife": ["cut", "grasp"], "saw": ["cut", "grasp"], "scissors": ["cut", "grasp"], "shears": ["cut", "grasp"], "scoop": ["scoop", "grasp"], "spoon": ["scoop", "grasp"], "trowel": ["scoop", "grasp"],
          "bowl": ["contain", "grasp"], "cup": ["contain", "grasp"], "ladle": ["contain", "grasp"], "mug": ["contain", "grasp"], "pot": ["contain", "grasp"], "shovel": ["support", "grasp"], "turner": ["support", "grasp"],
          "hammer": ["pound", "grasp"], "mallet": ["pound", "grasp"], "tenderizer": ["pound", "grasp"]}
    NUM = {"grasp": 1, "cut": 2, "scoop": 3, "contain": 4, "pound": 5, "support": 6, "wrap-grasp": 7}
    tools = sorted(os.listdir(U)); bycat = collections.defaultdict(list); [bycat[t.rsplit("_", 1)[0]].append(t) for t in tools]; ex_t, va_t = [], []
    for c in sorted(bycat):
        ts = bycat[c][:]; random.Random(c).shuffle(ts); ne = max(1, round(len(ts) / 3)) if len(ts) >= 2 else 0; ex_t += ts[:ne]; va_t += ts[ne:]
    T = json.load(open(f"{B}/umd/umd_samples.json")); evf = {os.path.basename(s["image"]) for s in T}
    def frames(t):
        fs = sorted(f for f in os.listdir(f"{U}/{t}") if f.endswith("_rgb.jpg")); return [f for f in fs if int(f.split("_")[-2]) % 30 == 16], fs
    def pick(ts, nf, seed):
        rng = random.Random(seed); pool = {t: frames(t)[0] for t in ts}; [rng.shuffle(v) for v in pool.values()]; out = []; order = ts[:]; rng.shuffle(order)
        while len(out) < nf and any(pool.values()):
            for t in order:
                if pool[t] and len(out) < nf: out.append((t, pool[t].pop()))
        return out
    def pairs(fr, tag):
        S = []
        for t, f in fr:
            c = t.rsplit("_", 1)[0]
            for act in AM[c]:
                S.append(dict(id=f"{f[:-8]}_{act}", image=f"{U}/{t}/{f}", trps=f"What part of the {c} should we interact with in order to {act} it?", trps_a4=f"Find the part of the object in the center of the image that can {act}",
                              gt=f"{U}/{t}/{f.replace('_rgb.jpg', '_label_rank.mat')}", action=act, action_index=NUM[act] - 1, object=c, group=t, split=tag))
        return S
    SE, SV = pairs(pick(ex_t, NE // 2, 0), "exp"), pairs(pick(va_t, NV // 2, 1), "val")
    # 평가 프레임과의 거리: 같은 도구의 가장 가까운 평가 프레임 번호 차 · 축소본 거리 (비교: 이웃한 평가 프레임 사이 축소본 거리)
    dist_idx, dist_th, ref_th = [], [], []
    for s in SE + SV:
        t = s["group"]; fi = int(os.path.basename(s["image"]).split("_")[-2]); _, fs = frames(t); ev = [f for f in fs if f in evf]
        k = min(ev, key=lambda f: abs(int(f.split("_")[-2]) - fi)); dist_idx.append(abs(int(k.split("_")[-2]) - fi)); a = th_file(s["image"])[0]; dist_th.append(float(np.abs(a - th_file(f"{U}/{t}/{k}")[0]).mean()))
    for t in random.Random(2).sample(tools, 20):
        ev = sorted(f for f in frames(t)[1] if f in evf)
        for f1, f2 in zip(ev, ev[1:]): ref_th.append(float(np.abs(th_file(f"{U}/{t}/{f1}")[0] - th_file(f"{U}/{t}/{f2}")[0]).mean()))
    json.dump(SE, open(f"{O}/umd_exp.json", "w"), indent=0, ensure_ascii=False); json.dump(SV, open(f"{O}/umd_val.json", "w"), indent=0, ensure_ascii=False)
    def gt(s, hw):
        r = scipy.io.loadmat(s["gt"])["gt_label"].astype(np.float64); c = r[:, :, s["action_index"]]; mx = np.max(r); g = np.where(c == 0, 0, 1 - c / mx); return ((g * 255).astype(np.uint8).astype(np.float32) / 255.0) > 0.5
    chk.update(tools=len(tools), exp_tools=len(ex_t), val_tools=len(va_t), tool_overlap=len(set(ex_t) & set(va_t)), exp=len(SE), val=len(SV), frames_in_eval=sum(os.path.basename(s["image"]) in evf for s in SE + SV),
               frame_idx_gap_min=int(min(dist_idx)), thumb_to_nearest_eval_median=float(np.median(dist_th)), thumb_between_eval_neighbors_median=float(np.median(ref_th)),
               gt_empty=sum(not gt(s, None).any() for s in SE + SV), cats_exp=sorted({s["object"] for s in SE}), cats_val=sorted({s["object"] for s in SV}), tools_in_test=len({s["group"] for s in SE + SV} & {os.path.basename(os.path.dirname(s["image"])) for s in T}))
    fig(SV, "bundle_umd", "§26 UMD 확인용 묶음 무작위 8 쌍 (seed 0, 평가 안 쓰는 프레임) | 파랑 = 정답 (R1 규칙)", gt)
json.dump(chk, open(f"{O}/{b}_check.json", "w"), indent=1, ensure_ascii=False); print("확인", json.dumps(chk, ensure_ascii=False)); print("TFX_BUNDLE_DONE", b)
