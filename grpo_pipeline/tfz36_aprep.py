"""design_tfgrpo.md §36.4 UMD · ReasonAff 에 A′ 절차 — 그림 준비 (CPU 1, env ipeval, cwd $P/ipe; 사진은 $DATA_ROOT). 3DOI 의 tfz_vc2_prep.build (곳 i · iii) · tfz31_prep.py ax 와 같은 규칙, 태그만 받음.
--tag T → out/<T>/vcheck36/aprime/
  manifest_exp.json : 경험용 J2 회차 0 (valexp_0) fwd + rev 쌍 (place "i") — R3 (경험 쓰기 재료) 용. tfz_vc2_prep.build 와 같은 상대 고르기.
  manifest_ax.json  : 경험용 기본 vs 표의 다른 보기 모든 쌍 (place "ax", key = id|c<cid>) — A′ 기준 R1 · 반쪽 · 거르기 용. manifest_exp 와 같은 쌍은 orig = True, dir = 그 방향.
  manifest_val.json : 개발용 J2 회차 3 (val_3) fwd + rev 쌍 (place "iii") + 관계 값 — 개발용 R1 · R1+L 용.
층 (st): ReasonAff 는 모두 "part" (§36.4, 전체 Δ). UMD 는 "part" = 기능 층 (cut · scoop · contain · pound · support), "whole" = 잡기 층 (§36.7 사용자 변경). 굵은 층 (coarse) = photo.json stratum_coarse, 영상 = group.
python grpo_pipeline/tfz36_aprep.py --tag tfz3ra → TFZ36APREP 줄"""
import json, os, sys, argparse, collections, numpy as np
os.environ["VC_SET"] = ""
sys.path.insert(0, "grpo_pipeline"); import tfz_vc2_prep as VP, viz as V
from PIL import Image
def rel(md, ms):  # tfz31_prep.rel 그대로
    ad, as_ = int(md.sum()), int(ms.sum()); it = int((md & ms).sum()); cd = it / ad if ad else 0.0; cs = it / as_ if as_ else 0.0; mi = VP.miou(md, ms)
    if as_ and cs >= .9 and as_ < .5 * ad: r = "other_inside_default"
    elif ad and cd >= .9 and ad < .5 * as_: r = "default_inside_other"
    elif mi >= .1: r = "overlap"
    else: r = "separate"
    return dict(rel=r, area_ratio=round(as_ / ad, 4) if ad else None, cov_def=round(cd, 4), cov_other=round(cs, 4))
def rs(m, h, w): return m if m.shape == (h, w) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0  # tfz31_prep.rs
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); a = ap.parse_args()
P = VP.P; DARK = VP.DARK; assert DARK == 0.5 and a.tag not in ("tfz", "tfz2")
O = f"{P}/out/{a.tag}"; VD = f"{O}/vcheck36/aprime"; PH = json.load(open(f"{O}/photo.json"))
for d in ("e", "ax", "v"): os.makedirs(f"{VD}/{d}", exist_ok=True)
UMD = a.tag in ("tfz3umd", "tfz4umd")
def st_of(i):  # §36.7 (사용자 2026-11-26, UMD 결과 보기 전): UMD 는 "부위" 자리 = 기능 층 (행동이 grasp 가 아닌 쌍), "물체 전체" 자리 = 잡기 층 → 거르기 "Δ 부위 ≥ 0" = "기능 층 Δ ≥ 0". ReasonAff = 모두 "part" (전체 Δ 로)
    if UMD: return "part" if PH[i].get("stratum_coarse") == "function" else "whole"
    return "part"
def base(i, g, r, place, w, h):
    return dict(place=place, tag=a.tag, id=i, trps=g["trps"], cat=g.get("cat"), st=st_of(i), coarse=PH[i].get("stratum_coarse"), gt_empty=bool(PH[i].get("gt_empty")), object=PH[i].get("object"),
                group=PH[i]["group"], size=[w, h], j2_pick=r["pick"], j2_iou=r["iou"], dark=DARK)
def side(c, m, fp, arr):
    can, frac, crop = VP.render(arr, m, DARK); can.save(fp)
    return dict(cid=c["cid"], iou=c["iou"], name=c["name"], area_frac=round(frac, 4), crop=crop, img=fp, img_size=list(can.size), empty=not m.any())
def build(gf, rf, place, sub):  # tfz_vc2_prep.build 와 같은 상대 고르기 (fwd = J2 고름, rev = 평균 lp 최고)
    G = {g["id"]: g for g in json.load(open(f"{O}/{gf}"))}; R = json.load(open(f"{O}/{rf}")); MAN = []; nd = 0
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
        arr = np.array(VP.fit(Image.open(g["image"]).convert("RGB"))); h, w = arr.shape[:2]
        z = np.load(f"{O}/pool/{i}.npz"); H, W = [int(v) for v in z["shape"]]; ms0 = V.unp(z["masks"][[dc["pool_idx"], sw["pool_idx"]]], H, W); ms = [rs(m, h, w) for m in ms0]
        rec = dict(base(i, g, r, place, w, h), dir=dr_, mean_lp_sw=mlp[sw["cid"]] if dr_ == "rev" else None, votes=max(r["votes"].values()) if r["votes"] else 0, mask_iou=round(VP.miou(ms0[0], ms0[1]), 4), **rel(ms0[0], ms0[1]))
        rec["def"] = side(dc, ms[0], f"{VD}/{sub}/{i}_def.png", arr); rec["sw"] = side(sw, ms[1], f"{VD}/{sub}/{i}_sw.png", arr); MAN.append(rec)
    return MAN, nd
ME, nde = build("groups_exp_J2k5.json", "run_J2k5/valexp_0.json", "i", "e"); json.dump(ME, open(f"{VD}/manifest_exp.json", "w"), ensure_ascii=False, indent=1)
MV, ndv = build("groups_val_J2k5.json", "run_J2k5/val_3.json", "iii", "v"); json.dump(MV, open(f"{VD}/manifest_val.json", "w"), ensure_ascii=False, indent=1)
# ax: 경험용 기본 vs 다른 보기 모든 쌍 (tfz31_prep ax 와 같음)
G = {g["id"]: g for g in json.load(open(f"{O}/groups_exp_J2k5.json"))}; R = json.load(open(f"{O}/run_J2k5/valexp_0.json")); ORIG = {x["id"]: x for x in ME}; MAN = []
for i in sorted(R):
    g = G[i]; r = R[i]; dc = next((c for c in g["cands"] if "3" in c["srcs"]), None)
    if dc is None or r["pick"] is None: continue
    oth = [c for c in g["cands"] if c["cid"] != dc["cid"]]
    if not oth: continue
    arr = np.array(VP.fit(Image.open(g["image"]).convert("RGB"))); h, w = arr.shape[:2]
    z = np.load(f"{O}/pool/{i}.npz"); H, W = [int(v) for v in z["shape"]]; ms0 = V.unp(z["masks"][[dc["pool_idx"]] + [c["pool_idx"] for c in oth]], H, W); ms = [rs(m, h, w) for m in ms0]
    dd = side(dc, ms[0], f"{VD}/ax/{i}_def.png", arr); o = ORIG.get(i)
    for c, m0, m in zip(oth, ms0[1:], ms[1:]):
        isor = bool(o and o["sw"]["cid"] == c["cid"])
        MAN.append(dict(base(i, g, r, "ax", w, h), key=f"{i}|c{c['cid']}", dir=o["dir"] if isor else "x", orig=isor, mask_iou=round(VP.miou(ms0[0], m0), 4), **rel(ms0[0], m0), sw=side(c, m, f"{VD}/ax/{i}_c{c['cid']}.png", arr)))
        MAN[-1]["def"] = dd
json.dump(MAN, open(f"{VD}/manifest_ax.json", "w"), ensure_ascii=False, indent=1)
C = collections.Counter
print("TFZ36APREP", a.tag, "경험용 기본 있음", nde, "쌍 (fwd/rev)", dict(C(x["dir"] for x in ME)), "물을 쌍", sum(x["mask_iou"] < .8 for x in ME),
      "| ax 쌍", len(MAN), "물을 쌍", sum(x["mask_iou"] < .8 for x in MAN), "영상", len({x["group"] for x in MAN}), "관계", dict(C(x["rel"] for x in MAN if x["mask_iou"] < .8)),
      "| 개발용 기본 있음", ndv, "쌍", dict(C(x["dir"] for x in MV)), "물을 쌍", sum(x["mask_iou"] < .8 for x in MV), flush=True)
