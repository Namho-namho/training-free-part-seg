"""design_tfgrpo.md §30.19-7 그림 검문 다시 (사용자 2026-11-25) — 그림 만들기 (CPU 1, env ipeval, cwd $P/ipe; 사진은 $DATA_ROOT 에서 읽음).
tfz_vc_prep.py 와 같되 (옛 out/tfz2/vcheck = "측정 결함으로 판정 보류" 는 안 건드림, 새 결과는 out/tfz2/vcheck2):
 (1) 영역 밖 밝기 배수 VC_DARK (옛 0.35). 밝기 확인 5 쌍 (옛 확인용 5 쌍과 같은 고르기) 을 배수 0.35 / 0.5 / 0.65 로 나란히 → figures/tfz2/vc2_bright5.png
 (2) 기본 · 상대 (바꾸려는 것 / 도전 후보) 마스크끼리 IoU (pool 원 해상도, 정답 안 씀) = mask_iou. ≥ 0.8 이면 묻지 않고 기본 유지 (tfz_vc2_gpu.py).
 (3) VC_SET 에 dev 가 있으면 (i)(ii) 241 쌍 → vcheck2/manifest.json + 확인용 5 쌍 (vc2_check5.png), val 이 있으면 (iii) 새 확인용 200 · J2k5 회차 3 → vcheck2/manifest_val.json.
python grpo_pipeline/tfz_vc2_prep.py  (env VC_DARK, VC_SET="dev val") → TFZ_VC2PREP 줄"""
import json, os, sys, random, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "grpo_pipeline"); import viz as V
P = os.environ["AFF_ROOT"]; VD = f"{P}/out/tfz2/vcheck2"; DARK = float(os.environ.get("VC_DARK", "0.5")); SETS = os.environ.get("VC_SET", "dev val").split()
PLACES = {"i": ("tfz2", "groups_exp_J2k5.json", "run_J2k5/valexp_0.json"), "ii": ("tfz", "groups_val_J2.json", "run_J2/val_3.json"), "iii": ("tfz2", "groups_val_J2k5.json", "run_J2k5/val_3.json")}
def fit(im): sc = 1024 / max(im.size); return im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc)))) if sc < 1 else im
def mark(a, m, dark):
    x = a.astype(np.float32); x[~m] *= dark; x = x.astype(np.uint8)
    if m.any():
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); x = np.ascontiguousarray(x); cv2.drawContours(x, cs, -1, (255, 255, 0), 3)
    return x
def render(a, m, dark):  # tfz_vc_prep.render (조각 고친 판) 과 같음, 밝기 배수만 인자
    h, w = m.shape; x = mark(a, m, dark); frac = float(m.sum() / (h * w)); crop = None
    if m.any() and frac < .05:
        ys, xs = np.nonzero(m); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; bw, bh = x1 - x0, y1 - y0
        x0, x1, y0, y1 = x0 - .5 * bw, x1 + .5 * bw, y0 - .5 * bh, y1 + .5 * bh
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; cw, ch = max(64, x1 - x0), max(64, y1 - y0)
        X0, X1, Y0, Y1 = int(max(0, cx - cw / 2)), int(min(w, cx + cw / 2)), int(max(0, cy - ch / 2)), int(min(h, cy + ch / 2))
        sc = min(h / (Y1 - Y0), h / (X1 - X0)); sz = (max(1, int((X1 - X0) * sc)), max(1, int((Y1 - Y0) * sc)))
        mz = np.array(Image.fromarray(m[Y0:Y1, X0:X1].astype(np.uint8) * 255).resize(sz, Image.NEAREST)) > 0
        c = Image.fromarray(mark(np.array(Image.fromarray(a[Y0:Y1, X0:X1]).resize(sz, Image.LANCZOS)), mz, dark))
        can = Image.new("RGB", (w + 8 + h, h), "white"); can.paste(Image.fromarray(x), (0, 0)); can.paste(c, (w + 8 + (h - c.width) // 2, (h - c.height) // 2)); crop = [X0, Y0, X1, Y1]
        return can, frac, crop
    return Image.fromarray(x), frac, crop
def miou(a, b): u = np.logical_or(a, b).sum(); return float(np.logical_and(a, b).sum() / u) if u else 1.0
def build(pls):
    MAN = []; KEEP = {}
    for pl in pls:
        tag, gf, rf = PLACES[pl]; O = f"{P}/out/{tag}"; PH = json.load(open(f"{O}/photo.json")); G = {g["id"]: g for g in json.load(open(f"{O}/{gf}"))}; R = json.load(open(f"{O}/{rf}")); os.makedirs(f"{VD}/{pl}", exist_ok=True)
        nd = 0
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
            im = fit(Image.open(g["image"]).convert("RGB")); a = np.array(im); h, w = a.shape[:2]
            z = np.load(f"{O}/pool/{i}.npz"); H, W = [int(v) for v in z["shape"]]; ms0 = V.unp(z["masks"][[dc["pool_idx"], sw["pool_idx"]]], H, W)
            ms = [m if m.shape == (h, w) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0 for m in ms0]
            rec = dict(place=pl, dir=dr_, mean_lp_sw=mlp[sw["cid"]] if dr_ == "rev" else None, tag=tag, id=i, trps=g["trps"], cat=g.get("cat"), st="part" if PH[i]["tool"] == "handle" else "whole",
                       group=PH[i]["group"], votes=max(r["votes"].values()) if r["votes"] else 0, size=[w, h], j2_iou=r["iou"], mask_iou=round(miou(ms0[0], ms0[1]), 4), dark=DARK)
            for k, c, m in (("def", dc, ms[0]), ("sw", sw, ms[1])):
                can, frac, crop = render(a, m, DARK); fp = f"{VD}/{pl}/{i}_{k}.png"; can.save(fp)
                rec[k] = dict(cid=c["cid"], iou=c["iou"], name=c["name"], area_frac=round(frac, 4), crop=crop, img=fp, img_size=list(can.size), empty=not m.any())
            MAN.append(rec); KEEP[(pl, i)] = (a, ms)
        print("TFZ_VC2PREP", pl, "기본 있음", nd, "바꾼 사진", sum(x["place"] == pl and x["dir"] == "fwd" for x in MAN), "기본 그대로 (반대 방향)", sum(x["place"] == pl and x["dir"] == "rev" for x in MAN),
              "마스크 IoU ≥ 0.8 (묻지 않음)", sum(x["place"] == pl and x["mask_iou"] >= .8 for x in MAN), flush=True)
    return MAN, KEEP
try: FT = ImageFont.truetype(os.environ.get("VIZ_FONT", ""), 15)
except Exception: FT = ImageFont.load_default()
os.makedirs(VD, exist_ok=True); os.makedirs("figures/tfz2/vc2_check", exist_ok=True)
if "dev" in SETS:
    MAN, KEEP = build(("i", "ii")); json.dump(MAN, open(f"{VD}/manifest.json", "w"), ensure_ascii=False, indent=1)
    rng = random.Random(0); SUB = {(p_, d_): [x for x in MAN if x["place"] == p_ and x["dir"] == d_] for p_ in ("i", "ii") for d_ in ("fwd", "rev")}
    for v in SUB.values(): rng.shuffle(v)
    pick = SUB[("i", "fwd")][:2] + SUB[("ii", "fwd")][:1] + SUB[("i", "rev")][:1] + SUB[("ii", "rev")][:1]  # 옛 확인용 5 쌍과 같은 고르기
    if not any(x["def"]["crop"] or x["sw"]["crop"] for x in pick):
        cr = next((x for x in MAN if (x["def"]["crop"] or x["sw"]["crop"]) and x not in pick), None)
        if cr: pick[-1] = cr
    FS = (.35, .5, .65); bs = Image.new("RGB", (1260, 300 * len(pick)), "white"); db = ImageDraw.Draw(bs)
    sheet = Image.new("RGB", (1240, 330 * len(pick)), "white"); dr = ImageDraw.Draw(sheet)
    for n, x in enumerate(pick):
        a, ms = KEEP[(x["place"], x["id"])]
        for j, f in enumerate(FS):  # 밝기 확인: 기본 표시를 배수 셋으로 (조각 없이 사진만)
            t = Image.fromarray(mark(a, ms[0], f)); t.save(f"figures/tfz2/vc2_check/bright_{n}_{f}.jpg", quality=90); t.thumbnail((410, 260)); bs.paste(t, (420 * j, 300 * n + 36))
            db.text((420 * j + 4, 300 * n + 18), f"영역 밖 × {f}", fill="black", font=FT)
        db.text((4, 300 * n + 2), f"({x['place']} {x['dir']}) {x['st']} | {x['trps'][:100]}", fill="black", font=FT)
        for j, k in enumerate(("def", "sw")):
            im = Image.open(x[k]["img"]); im.convert("RGB").save(f"figures/tfz2/vc2_check/{n}_{x['place']}_{k}.jpg", quality=90)
            t = im.copy(); t.thumbnail((610, 290)); sheet.paste(t, (620 * j, 330 * n + 36))
            dr.text((620 * j + 4, 330 * n + 18), f"{'기본' if k == 'def' else ('바꾸려는 것' if x['dir'] == 'fwd' else '도전 후보')} IoU {x[k]['iou']:.2f} 면적 {x[k]['area_frac']:.1%}{' 조각' if x[k]['crop'] else ''} · 마스크끼리 {x['mask_iou']:.2f}", fill="black", font=FT)
        dr.text((4, 330 * n + 2), f"({x['place']} {x['dir']}) {x['st']} | {x['trps'][:100]} | 밖 × {DARK}", fill="black", font=FT)
    bs.save("figures/tfz2/vc2_bright5.png"); sheet.save("figures/tfz2/vc2_check5.png"); print("TFZ_VC2PREP check5", [(x["place"], x["id"]) for x in pick], flush=True)
    print("TFZ_VC2PREP dev 쌍", len(MAN), "조각 붙은 그림", sum(bool(x[k]["crop"]) for x in MAN for k in ("def", "sw")), "빈 마스크", sum(x[k]["empty"] for x in MAN for k in ("def", "sw")), flush=True)
    del KEEP
if "val" in SETS:
    MV, KV = build(("iii",)); del KV; json.dump(MV, open(f"{VD}/manifest_val.json", "w"), ensure_ascii=False, indent=1)
    print("TFZ_VC2PREP val 쌍", len(MV), "기본 맞음 (≥ 0.5)", sum(x["def"]["iou"] >= .5 for x in MV), flush=True)
print("TFZ_VC2PREP_DONE 밝기 배수", DARK, flush=True)
