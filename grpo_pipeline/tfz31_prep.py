"""design_tfgrpo.md §31 · §31.8 (사용자 2026-11-26) 그림 준비 — CPU 1, env ipeval, cwd $P/ipe (사진은 $DATA_ROOT 에서 읽음). 그림 함수 · 밝기 · 마스크 IoU 는 tfz_vc2_prep.py 그대로 (import).
mode ax  : A′ — 경험용 100 (곳 i: tfz2 groups_exp_J2k5 · run_J2k5/valexp_0) 에서 기본 후보가 있는 사진마다 "기본 vs 표의 다른 보기" 모든 쌍 → out/tfz2/vcheck31/manifest_ax.json (+ ax/ 그림).
           옛 75 쌍 (vcheck2/manifest.json 곳 i) 과 같은 쌍은 orig = True, dir = 그때 방향. 나머지 dir = "x".
           + 새 확인용 (iii) 쌍 (vcheck2/manifest_val.json) 의 관계 값 → vcheck31/rel_val.json (그림 안 만듦, 셈에만).
mode umd : §31.8-4 UMD 경험용 (tfz3umd groups_exp_J2k5 · run_J2k5/valexp_0 = J2 회차 0) 의 fwd + rev 쌍 → out/tfz3umd/vcheck2/manifest_u.json. tfz_vc2_prep.build 와 같은 규칙 (층만 grasp / function, 행동 act 추가).
관계 (정답 안 씀, pool 원 해상도 마스크): 상대가 기본 안의 작은 부분 (상대 넓이 < 기본 0.5 배, 상대의 0.9 이상이 기본 안) = other_inside_default, 반대 = default_inside_other, 마스크 IoU ≥ 0.1 = overlap, 나머지 = separate.
python grpo_pipeline/tfz31_prep.py ax|umd → TFZ31PREP 줄"""
import json, os, sys, numpy as np
os.environ["VC_SET"] = ""  # tfz_vc2_prep 는 함수만 씀 (빌드 안 함)
sys.path.insert(0, "grpo_pipeline"); import tfz_vc2_prep as VP, viz as V
from PIL import Image
P = VP.P; DARK = VP.DARK; mode = sys.argv[1]
def rel(md, ms):
    ad, as_ = int(md.sum()), int(ms.sum()); it = int((md & ms).sum()); cd = it / ad if ad else 0.0; cs = it / as_ if as_ else 0.0; mi = VP.miou(md, ms)
    if as_ and cs >= .9 and as_ < .5 * ad: r = "other_inside_default"
    elif ad and cd >= .9 and ad < .5 * as_: r = "default_inside_other"
    elif mi >= .1: r = "overlap"
    else: r = "separate"
    return dict(rel=r, area_ratio=round(as_ / ad, 4) if ad else None, cov_def=round(cd, 4), cov_other=round(cs, 4))
def rs(m, h, w): return m if m.shape == (h, w) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
if mode == "ax":
    O = f"{P}/out/tfz2"; VD = f"{O}/vcheck31"; os.makedirs(f"{VD}/ax", exist_ok=True)
    PH = json.load(open(f"{O}/photo.json")); G = {g["id"]: g for g in json.load(open(f"{O}/groups_exp_J2k5.json"))}; R = json.load(open(f"{O}/run_J2k5/valexp_0.json"))
    ORIG = {x["id"]: x for x in json.load(open(f"{O}/vcheck2/manifest.json")) if x["place"] == "i"}; MAN = []; nd = 0
    for i in sorted(R):
        g = G[i]; r = R[i]; dc = next((c for c in g["cands"] if "3" in c["srcs"]), None)
        if dc is None or r["pick"] is None: continue
        oth = [c for c in g["cands"] if c["cid"] != dc["cid"]]; nd += 1
        if not oth: continue
        a = np.array(VP.fit(Image.open(g["image"]).convert("RGB"))); h, w = a.shape[:2]
        z = np.load(f"{O}/pool/{i}.npz"); H, W = [int(v) for v in z["shape"]]; ms0 = V.unp(z["masks"][[dc["pool_idx"]] + [c["pool_idx"] for c in oth]], H, W); ms = [rs(m, h, w) for m in ms0]
        can, frac, crop = VP.render(a, ms[0], DARK); fpd = f"{VD}/ax/{i}_def.png"; can.save(fpd)
        dd = dict(cid=dc["cid"], iou=dc["iou"], name=dc["name"], area_frac=round(frac, 4), crop=crop, img=fpd, img_size=list(can.size), empty=not ms[0].any()); o = ORIG.get(i)
        for c, m0, m in zip(oth, ms0[1:], ms[1:]):
            can, frac, crop = VP.render(a, m, DARK); fp = f"{VD}/ax/{i}_c{c['cid']}.png"; can.save(fp); isor = bool(o and o["sw"]["cid"] == c["cid"])
            MAN.append(dict(place="ax", key=f"{i}|c{c['cid']}", dir=o["dir"] if isor else "x", orig=isor, tag="tfz2", id=i, trps=g["trps"], cat=g.get("cat"), st="part" if PH[i]["tool"] == "handle" else "whole",
                            object=PH[i].get("object"), group=PH[i]["group"], size=[w, h], j2_pick=r["pick"], j2_iou=r["iou"], mask_iou=round(VP.miou(ms0[0], m0), 4), dark=DARK, **rel(ms0[0], m0),
                            sw=dict(cid=c["cid"], iou=c["iou"], name=c["name"], area_frac=round(frac, 4), crop=crop, img=fp, img_size=list(can.size), empty=not m.any())))
            MAN[-1]["def"] = dd  # "def" 는 파이썬 예약어라 따로 넣음
    json.dump(MAN, open(f"{VD}/manifest_ax.json", "w"), ensure_ascii=False, indent=1)
    sk = [x for x in MAN if x["mask_iou"] >= .8]; import collections
    print("TFZ31PREP ax 기본 있음", nd, "쌍", len(MAN), "옛 쌍", sum(x["orig"] for x in MAN), "묻지 않음 (마스크 IoU ≥ 0.8)", len(sk), "물을 쌍", len(MAN) - len(sk),
          "부위 / 전체", sum(x["st"] == "part" for x in MAN if x["mask_iou"] < .8), "/", sum(x["st"] == "whole" for x in MAN if x["mask_iou"] < .8),
          "관계", dict(collections.Counter(x["rel"] for x in MAN if x["mask_iou"] < .8)), "영상", len({x["group"] for x in MAN}), flush=True)
    # 새 확인용 (iii) 쌍의 관계 값 (셈에만)
    GV = {g["id"]: g for g in json.load(open(f"{O}/groups_val_J2k5.json"))}; RV = {}
    for x in json.load(open(f"{O}/vcheck2/manifest_val.json")):
        g = GV[x["id"]]; pi = {c["cid"]: c["pool_idx"] for c in g["cands"]}; z = np.load(f"{O}/pool/{x['id']}.npz"); H, W = [int(v) for v in z["shape"]]
        md, ms_ = V.unp(z["masks"][[pi[x["def"]["cid"]], pi[x["sw"]["cid"]]]], H, W); RV[x["id"]] = dict(**rel(md, ms_), def_name=x["def"]["name"], sw_name=x["sw"]["name"], st=x["st"], dir=x["dir"])
    json.dump(RV, open(f"{VD}/rel_val.json", "w"), ensure_ascii=False, indent=1); print("TFZ31PREP rel_val", len(RV), dict(collections.Counter(v["rel"] for v in RV.values())), flush=True)
elif mode == "umd":  # tfz_vc2_prep.build 와 같은 줄 (곳 u), 층만 UMD 식
    O = f"{P}/out/tfz3umd"; VD = f"{O}/vcheck2"; os.makedirs(f"{VD}/u", exist_ok=True)
    PH = json.load(open(f"{O}/photo.json")); G = {g["id"]: g for g in json.load(open(f"{O}/groups_exp_J2k5.json"))}; R = json.load(open(f"{O}/run_J2k5/valexp_0.json")); MAN = []; nd = 0
    for i in sorted(R):
        g = G[i]; r = R[i]; dc = next((c for c in g["cands"] if "3" in c["srcs"]), None)
        if dc is None or r["pick"] is None: continue
        nd += 1
        if r["pick"] != dc["cid"]: dr_, sw, mlp = "fwd", next(c for c in g["cands"] if c["cid"] == r["pick"]), None
        else:
            oth = [c for c in g["cands"] if c["cid"] != dc["cid"]]
            if not oth: continue
            mlp = {c["cid"]: float(np.mean([x["lp"][str(c["cid"])] for x in r["runs"] if x.get("lp") and str(c["cid"]) in x["lp"]] or [-1e9])) for c in oth}
            dr_, sw = "rev", max(oth, key=lambda c: (mlp[c["cid"]], -c["cid"]))
        a = np.array(VP.fit(Image.open(g["image"]).convert("RGB"))); h, w = a.shape[:2]
        z = np.load(f"{O}/pool/{i}.npz"); H, W = [int(v) for v in z["shape"]]; ms0 = V.unp(z["masks"][[dc["pool_idx"], sw["pool_idx"]]], H, W); ms = [rs(m, h, w) for m in ms0]
        act = i.rsplit("_", 1)[1]
        rec = dict(place="u", dir=dr_, mean_lp_sw=mlp[sw["cid"]] if dr_ == "rev" else None, tag="tfz3umd", id=i, trps=g["trps"], cat=g.get("cat"), st="grasp" if act == "grasp" else "function", act=act,
                   group=PH[i]["group"], votes=max(r["votes"].values()) if r["votes"] else 0, size=[w, h], j2_iou=r["iou"], mask_iou=round(VP.miou(ms0[0], ms0[1]), 4), dark=DARK, **rel(ms0[0], ms0[1]))
        for k, c, m in (("def", dc, ms[0]), ("sw", sw, ms[1])):
            can, frac, crop = VP.render(a, m, DARK); fp = f"{VD}/u/{i}_{k}.png"; can.save(fp)
            rec[k] = dict(cid=c["cid"], iou=c["iou"], name=c["name"], area_frac=round(frac, 4), crop=crop, img=fp, img_size=list(can.size), empty=not m.any())
        MAN.append(rec)
    json.dump(MAN, open(f"{VD}/manifest_u.json", "w"), ensure_ascii=False, indent=1)
    print("TFZ31PREP umd 기본 있음", nd, "바꾼 사진", sum(x["dir"] == "fwd" for x in MAN), "기본 그대로 (반대 방향)", sum(x["dir"] == "rev" for x in MAN), "마스크 IoU ≥ 0.8 (묻지 않음)", sum(x["mask_iou"] >= .8 for x in MAN),
          "기본 맞음", sum(x["def"]["iou"] >= .5 for x in MAN), flush=True)
print("TFZ31PREP_DONE", mode, flush=True)
