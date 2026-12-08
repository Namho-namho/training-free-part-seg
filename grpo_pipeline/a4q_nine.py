"""사용자 2026-11-26 지시 2): A4-Agent (Qwen3.5) 가 이긴 9 장 (새 확인용 200, 물체 전체 층, 기본 유지 < 0.1 · A4 ≥ 0.5 — a4q_strata.py 와 같은 고르기) — CPU 1, env ipeval, cwd $P/ipe. 기존 기록만 읽음.
사진마다: 기본 후보가 0 에 가까운 까닭 (마스크로: 빈 마스크 / 물체 놓침 = 이름으로 찾은 물체 마스크가 정답의 절반도 못 덮음 (photo.json obj_miss) / 부위만 = 기본의 ≥ 50 % 가 정답 안 · 정답의 < 30 % /
다른 물체 = 기본의 < 10 % 만 정답 안 / 그 밖), L4 풀 · 판단 표에 IoU ≥ 0.5 후보가 있는지 · 어느 생성 층 (tfz_prep LAYER: 0 기본 계열, 1 S, 2 P · O, 3 R · RP, 4 K) 에서 나왔는지, J2 고름,
새 확인용 R3 검문 (vcval_R3.json 이 있으면) 이 무엇을 골랐는지, 풀에도 없으면 A4 의 물체 이름 · 부위 문구 · 검출 상자 (정답 상자와의 IoU).
python grpo_pipeline/a4q_nine.py → out/a4/nine.json, figures/tfz2/a4q_nine.png, A4Q_NINE 줄"""
import json, os, sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "grpo_pipeline"); import viz as V
P = os.environ["AFF_ROOT"]; O = f"{P}/out/tfz2"; A4D = f"{P}/ext/A4-Agent/output/3DOI/gpt-qwen3.5-27b"
ST = json.load(open(f"{P}/out/a4/strata.json"))["rows"]; PH = json.load(open(f"{O}/photo.json")); G = {g["id"]: g for g in json.load(open(f"{O}/groups_val_J2k5.json"))}; R = json.load(open(f"{O}/run_J2k5/val_3.json"))
BV = {s["id"]: s for s in json.load(open(f"{P}/out/tfx/bundles/ragnet2_val.json"))}; VC = json.load(open(f"{O}/vcheck2/vcval_R3.json")) if os.path.exists(f"{O}/vcheck2/vcval_R3.json") else {}
LN = {0: "L0 기본 계열 (3 · 13 · E± · Gsub · Z2 · SSpt)", 1: "L1 S (뽑기 이름 SAM3)", 2: "L2 P · O (부위 · 물체 이름)", 3: "L3 R · RP (Rex)", 4: "L4 K (조각)"}
ids = sorted(i for i, r in ST.items() if r["st"] == "물체 전체" and r["keep"] < .1 and r["a4"] >= .5); assert len(ids) == 9, len(ids)
def gtm(s, W, H): g = np.array(Image.open(s["gt"])); g = (g[..., 0] if g.ndim == 3 else g) > 0; return np.array(Image.fromarray(g.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
def box_iou(b, g):
    if not g.any() or b is None: return None
    ys, xs = np.nonzero(g); gb = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]; ix = max(0, min(b[2], gb[2]) - max(b[0], gb[0])); iy = max(0, min(b[3], gb[3]) - max(b[1], gb[1])); I = ix * iy
    return round(I / ((b[2] - b[0]) * (b[3] - b[1]) + (gb[2] - gb[0]) * (gb[3] - gb[1]) - I), 3)
OUT = []; ROWS = []
for i in ids:
    ph = PH[i]; g = G[i]; s = BV[i]; z = np.load(f"{O}/pool/{i}.npz"); H, W = [int(v) for v in z["shape"]]; npool = int(z["masks"].shape[0]); gt = gtm(s, W, H)
    dc = next((c for c in g["cands"] if "3" in c["srcs"]), None); D = V.unp(z["masks"][[dc["pool_idx"]]], H, W)[0] if dc else np.zeros((H, W), bool)
    it = int((D & gt).sum()); prec = it / D.sum() if D.any() else 0.0; rec = it / gt.sum() if gt.any() else 0.0
    why = "빈 마스크" if not D.any() else "물체 놓침" if ph["obj_miss"] else "부위만" if prec >= .5 and rec < .3 else "다른 물체 (또는 다른 곳)" if prec < .1 else "그 밖 (일부 겹침)"
    pool = ph["pool"]; good = [dict(idx=k, srcs=q["srcs"], layer=q["layer"], iou=round(q["iou"], 3), names=list(q["names"].values())[0] if q["names"] else None) for k, q in enumerate(pool) if q["iou"] >= .5]
    first = next((l for l, b in enumerate(ph["best"]) if b >= .5), None); bp = max(range(len(pool)), key=lambda k: pool[k]["iou"]) if pool else None
    tb = max(g["cands"], key=lambda c: c["iou"]) if g["cands"] else None; j2 = R[i]; jc = next((c for c in g["cands"] if c["cid"] == j2["pick"]), None)
    v = VC.get(f"iii|{i}"); chk = None
    if v: chk = dict(dir=v["dir"], skipped=v["skipped"], allow=v["allow"], d_iou=round(v["d_iou"], 3), s_iou=round(v["s_iou"], 3), final=round(v["s_iou"] if v["allow"] else v["d_iou"], 3), o1=(v["o1"] or {}).get("pick"), o2=(v["o2"] or {}).get("pick"))
    ga = json.load(open(f"{A4D}/{i}/grounding_agent_output.json")) if os.path.exists(f"{A4D}/{i}/grounding_agent_output.json") else {}
    bb = ga.get("part_bbox"); bpx = [bb[0] * W, bb[1] * H, bb[2] * W, bb[3] * H] if bb and len(bb) == 4 else None
    rec = dict(id=i, trps=s["trps"], object=s.get("object"), v1_text=ph.get("text"), str_wrong=ph.get("str_wrong"), om_found=ph.get("om_found"), a4_iou=round(ST[i]["a4"], 3), keep_iou=round(ST[i]["keep"], 3), v1=round(ph["v1"], 3),
               default=dict(name=dc["name"] if dc else None, srcs=dc["srcs"] if dc else None, iou=round(dc["iou"], 3) if dc else None, prec_in_gt=round(prec, 3), gt_covered=round(rec, 3)), why=why,
               pool_n=len(pool), pool_masks=npool, pool_best=round(max(q["iou"] for q in pool), 3) if pool else 0, pool_ge50=len(good), pool_good=good[:5], first_layer_ge50=LN.get(first),
               table_n=len(g["cands"]), table_best=dict(name=tb["name"], srcs=tb["srcs"], iou=round(tb["iou"], 3)) if tb else None, table_ge50=sum(c["iou"] >= .5 for c in g["cands"]),
               j2=dict(pick=j2["pick"], name=jc["name"] if jc else None, iou=round(j2["iou"], 3), is_default=j2.get("is_default")), check_R3=chk,
               a4=dict(object_name=ga.get("object_name"), object_part=ga.get("object_part"), bbox_norm=bb, bbox_vs_gt_box_iou=box_iou(bpx, gt)))
    OUT.append(rec); ROWS.append((i, z, H, W, gt, D, bp, bpx)); print("A4Q_NINE", json.dumps(rec, ensure_ascii=False), flush=True)
json.dump(OUT, open(f"{P}/out/a4/nine.json", "w"), ensure_ascii=False, indent=1)
try: FT = ImageFont.truetype(os.environ.get("VIZ_FONT", ""), 14)
except Exception: FT = ImageFont.load_default()
def ov(a, m, col):
    x = a.astype(np.float32).copy(); x[m] = x[m] * .45 + np.array(col) * .55; return Image.fromarray(x.astype(np.uint8))
sheet = Image.new("RGB", (1640, 300 * len(ROWS)), "white"); dr = ImageDraw.Draw(sheet)
for n, ((i, z, H, W, gt, D, bp, bpx), rec) in enumerate(zip(ROWS, OUT)):
    a = np.array(Image.open(BV[i]["image"]).convert("RGB").resize((W, H))); Bm = V.unp(z["masks"][[bp]], H, W)[0] if bp is not None else np.zeros((H, W), bool)
    am = f"{A4D}/{i}/mask.png"; Am = (np.array(Image.open(am).convert("L").resize((W, H), Image.NEAREST)) > 0) if os.path.exists(am) else np.zeros((H, W), bool)
    a4 = ov(a, Am, (60, 120, 255)); da = ImageDraw.Draw(a4)
    if bpx: da.rectangle(bpx, outline=(255, 0, 0), width=4)
    pans = [(ov(a, gt, (0, 200, 0)), "정답"), (ov(a, D, (255, 60, 60)), f"기본 {rec['default']['iou']} ({rec['why']})"), (ov(a, Bm, (255, 160, 0)), f"풀 최고 {rec['pool_best']} {'+'.join(PH[i]['pool'][bp]['srcs']) if bp is not None else ''}"), (a4, f"A4 {rec['a4_iou']} 상자 빨강")]
    for j, (im_, tt) in enumerate(pans):
        im_.thumbnail((400, 250)); sheet.paste(im_, (410 * j, 300 * n + 40)); dr.text((410 * j + 4, 300 * n + 22), tt, fill="black", font=FT)
    dr.text((4, 300 * n + 2), f"{rec['trps'][:70]} | 물체 {rec['object']} · v1 글 {str(rec['v1_text'])[:40]} · A4 이름 {rec['a4']['object_name']} | 풀 ≥0.5 {rec['pool_ge50']} · 표 ≥0.5 {rec['table_ge50']}", fill="black", font=FT)
sheet.save("figures/tfz2/a4q_nine.png"); print("A4Q_NINE 그림 figures/tfz2/a4q_nine.png", flush=True)
