"""design_tfgrpo.md §36.1 모든 쌍 묻기 — 참가 후보 · 그림 (CPU 1, env ipeval, cwd $P/ipe; 사진은 $DATA_ROOT 에서 읽음). 그림 함수 · 밝기 · 마스크 IoU = tfz_vc2_prep.py 그대로 (import).
--tag T --set dev|exp : dev = 개발용 (groups_val_J2k5 · run_J2k5/val_3 = J2 회차 3), exp = 경험용 (groups_exp_J2k5 · run_J2k5/valexp_0 = J2 회차 0).
J2 순위 (기본 아닌 보기): J2 가 고른 것이 기본이 아니면 그것이 1 위, 나머지는 5 번 평균 lp 내림차순 (같으면 cid 작은 쪽) — tfz_vc2_prep.build 의 상대 (fwd = J2 고름, rev = 평균 lp 최고) 와 같게.
참가 (≤ 5): 기본 있음 → 기본 + J2 순 기본 아닌 보기 4 / 기본 없음 → J2 순 5. 이미 뽑힌 참가 후보와 마스크 IoU (pool 원 해상도) ≥ 0.8 이면 건너뜀 (기록).
층: tfz2 = tool (handle → part, 그 밖 → whole). UMD · ReasonAff = 모두 part (정답이 모두 물체 부분), 굵은 층 = photo.json stratum_coarse.
점검 (tfz2 dev): 기본 · A 상대 그림이 vcheck2/iii 기존 PNG 와 화소가 같은지.
python grpo_pipeline/tfz36_prep.py --tag tfz2 --set dev → out/<T>/vcheck36/part_<set>.json + <set>/<id>_c<cid>.png, TFZ36PREP 줄"""
import json, os, sys, argparse, collections, numpy as np
os.environ["VC_SET"] = ""  # tfz_vc2_prep 는 함수만 씀
sys.path.insert(0, "grpo_pipeline"); import tfz_vc2_prep as VP, viz as V
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--set", required=True, choices=["dev", "exp"]); ap.add_argument("--maxp", type=int, default=5); a = ap.parse_args()
P = VP.P; DARK = VP.DARK; assert DARK == 0.5; SKIP = 0.8
O = f"{P}/out/{a.tag}"; VD = f"{O}/vcheck36"; ID = f"{VD}/{a.set}"; os.makedirs(ID, exist_ok=True)
GF, RF = ("groups_val_J2k5.json", "run_J2k5/val_3.json") if a.set == "dev" else ("groups_exp_J2k5.json", "run_J2k5/valexp_0.json")
PH = json.load(open(f"{O}/photo.json")); G = {g["id"]: g for g in json.load(open(f"{O}/{GF}"))}; R = json.load(open(f"{O}/{RF}"))
def st_of(i): return ("part" if PH[i]["tool"] == "handle" else "whole") if a.tag in ("tfz", "tfz2") else "part"
def rs(m, h, w): return m if m.shape == (h, w) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
OUT = []; nsk = 0; npx = collections.Counter()
for i in sorted(R):
    g = G[i]; r = R[i]; cs = {c["cid"]: c for c in g["cands"]}; dc = next((c for c in g["cands"] if "3" in c["srcs"]), None)
    mlp = {c["cid"]: float(np.mean([x["lp"][str(c["cid"])] for x in r["runs"] if x.get("lp") and str(c["cid"]) in x["lp"]] or [-1e9])) for c in g["cands"]}
    oth = [c["cid"] for c in g["cands"] if dc is None or c["cid"] != dc["cid"]]
    order = sorted(oth, key=lambda k: (-mlp[k], k))
    if r["pick"] is not None and r["pick"] in oth: order = [r["pick"]] + [k for k in order if k != r["pick"]]
    rec = dict(id=i, st=st_of(i), coarse=PH[i].get("stratum_coarse"), group=PH[i]["group"], trps=g["trps"], gt_empty=bool(PH[i].get("gt_empty")), empty_iou=PH[i]["empty_iou"],
               default=dc["cid"] if dc else None, j2_pick=r["pick"], j2_iou=r["iou"], j2_order=order, mlp={str(k): round(v, 4) for k, v in mlp.items()},
               cands={str(c["cid"]): dict(iou=c["iou"], name=c["name"], srcs=c["srcs"], label=c.get("label"), pool_idx=c["pool_idx"]) for c in g["cands"]}, parts=[], skipped=[], pair_miou={})
    if g["cands"]:
        im = VP.fit(Image.open(g["image"]).convert("RGB")); arr = np.array(im); h, w = arr.shape[:2]
        z = np.load(f"{O}/pool/{i}.npz"); H, W = [int(v) for v in z["shape"]]; allc = [c["cid"] for c in g["cands"]]
        M0 = dict(zip(allc, V.unp(z["masks"][[cs[k]["pool_idx"] for k in allc]], H, W)))
        want = ([dc["cid"]] if dc else []) + order; chosen = []
        for k in want:
            if len(chosen) >= a.maxp: break
            dup = [(q, VP.miou(M0[k], M0[q])) for q in chosen]; dup = [(q, x) for q, x in dup if x >= SKIP]
            if dup: rec["skipped"].append(dict(cid=k, dup_of=dup[0][0], miou=round(dup[0][1], 4))); nsk += 1; continue
            chosen.append(k)
        for n, k in enumerate(chosen):
            m = rs(M0[k], h, w); can, frac, crop = VP.render(arr, m, DARK); fp = f"{ID}/{i}_c{k}.png"; can.save(fp)
            rec["parts"].append(dict(cid=k, img=fp, area_frac=round(frac, 4), crop=crop, empty=not m.any()))
        for x in range(len(chosen)):
            for y in range(x + 1, len(chosen)): rec["pair_miou"][f"{chosen[x]}|{chosen[y]}"] = round(VP.miou(M0[chosen[x]], M0[chosen[y]]), 4)
        if a.tag == "tfz2" and a.set == "dev" and dc is not None:  # 그림 점검: A′ 때 그림 (vcheck2/iii) 과 화소 대조
            for kk, cid in (("def", dc["cid"]), ("sw", order[0] if order else None)):
                fo = f"{P}/out/tfz2/vcheck2/iii/{i}_{kk}.png"
                if cid is None or not os.path.exists(fo) or cid not in chosen: npx["없음"] += 1; continue
                npx["같음" if np.array_equal(np.array(Image.open(fo)), np.array(Image.open(f"{ID}/{i}_c{cid}.png"))) else "다름"] += 1
    OUT.append(rec)
json.dump(OUT, open(f"{VD}/part_{a.set}.json", "w"), ensure_ascii=False, indent=1)
np_ = [len(x["parts"]) for x in OUT]; npairs = sum(len(x["pair_miou"]) for x in OUT)
print("TFZ36PREP", a.tag, a.set, "사진", len(OUT), "기본 있음", sum(x["default"] is not None for x in OUT), "참가 수", dict(collections.Counter(np_)), "건너뜀 (IoU ≥ 0.8)", nsk,
      "쌍", npairs, "물음", 2 * npairs, "그림 대조 (A′ PNG)", dict(npx), flush=True)
