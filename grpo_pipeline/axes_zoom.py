"""why2.md §8.39 축 ③ 확대 (로컬 3070, 정답 미사용, test 미사용). --model sam3 (env sam3l) | sam (env ipeval).
대상: out/axes/sets.json 고정 254장 ∪ IP dev+풀 1,315. 창 = Qwen 점 중심 정사각, 크기 B·B/2·B/4 (B = 물체 상자 여백 15% 긴 변).
SAM3: 창에 "(3) 글" → 점수 ≥ 0.2 마스크 전부(점수와 함께). SAM: 창에 Qwen 점 → multimask 3개. 원 좌표로 되돌려 저장.
출력: out/axes/zoom/<model>/<key>.npz"""
import json, os, sys, time, argparse, numpy as np, torch
from PIL import Image
sys.path.insert(0, "grpo_pipeline"); import comb_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=["sam3", "sam"]); a = ap.parse_args()
import axes_xe; O = f"{axes_xe.OUT}/zoom/{a.model}"; os.makedirs(O, exist_ok=True)
if axes_xe.XE: IT, R = {}, {}  # 저장소 판: XE 실행에서는 옛 InstructPart 목록을 읽지 않음 (바로 아래 줄에서 IT · R 을 XE 목록으로 바꾸므로 결과 같음)
else: S = json.load(open("out/axes/sets.json")); IT = dict(S["items"]); R = {f"{r['ds']}__{r['id']}": r for r in json.load(open("out/ns/rows.json"))}
for x in ([] if axes_xe.XE else json.load(open("out/sel/items.json"))):  # 저장소 판: XE 실행에서는 안 읽음
    if x["ds"] == "InstructPart" and x["key"] not in IT: IT[x["key"]] = dict(key=x["key"], ds="InstructPart", id=x["id"], img=R[x["key"]]["img"], npz=f"out/masks_dump/{x['id']}.npz")
if axes_xe.XE: IT = axes_xe.items(); R.update(axes_xe.rows())
IT = axes_xe.subset(IT)
XG = {} if axes_xe.XE else {"AED": json.load(open("out/exp_x/aed/gen.json")), "EgoAfford": json.load(open("out/exp_x/ego/gen.json"))}  # 저장소 판: XE 실행의 덤프에는 concept_text 가 있어 안 씀
if a.model == "sam3":
    from transformers import Sam3Model, Sam3Processor
    m3 = Sam3Model.from_pretrained("models/sam3", dtype=torch.bfloat16).to("cuda").eval(); p3 = Sam3Processor.from_pretrained("models/sam3")
else:
    from segment_anything import sam_model_registry, SamPredictor
    pr = SamPredictor(sam_model_registry["vit_h"](checkpoint=axes_xe.SAM_CKPT).to("cuda").eval())
def windows(H, W, ua, Om, pt):
    if Om.any(): x0, x1, y0, y1 = L.bbox(Om); B = max(x1 - x0, y1 - y0)
    else: B = max(H, W) / 2
    if pt is not None: cx, cy = pt
    elif ua.any(): ys, xs = np.nonzero(ua); cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    elif Om.any(): cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    else: cx, cy = W / 2, H / 2
    out = []
    for nm, f in (("Z1", 1), ("Z2", .5), ("Z4", .25)):
        s = max(64, B * f); out.append((nm, int(max(0, cx - s / 2)), int(min(W, cx + s / 2)), int(max(0, cy - s / 2)), int(min(H, cy + s / 2))))
    return out
keys = sorted(IT); t0 = time.time(); done = 0
for i, k in enumerate(keys):
    f = f"{O}/{k}.npz"
    if os.path.exists(f): continue
    x = IT[k]; z = np.load(x["npz"]); H, W, cm, cs, ua, Om, n7 = L.base(z); pt = R[k]["point"]
    text = str(z["concept_text"]) if "concept_text" in z.files else XG[x["ds"]][x["id"]]["text"]
    img = Image.open(x["img"]).convert("RGB").resize((W, H)); d = dict(shape=np.array([H, W]))
    if a.model == "sam" and pt is None: np.savez_compressed(f, **d); continue
    for nm, x0, x1, y0, y1 in windows(H, W, ua, Om, pt):
        if x1 - x0 < 8 or y1 - y0 < 8 or (axes_xe.XE and nm != "Z2"): continue
        cr = img.crop((x0, y0, x1, y1)); d[f"{nm}_win"] = np.array([x0, x1, y0, y1]); d[f"{nm}_mag"] = np.float32(max(H, W) / max(x1 - x0, y1 - y0))
        if a.model == "sam3":
            q = p3(images=cr, text=text, return_tensors="pt").to("cuda", dtype=torch.bfloat16)
            with torch.no_grad(): o = m3(**q)
            r = p3.post_process_instance_segmentation(o, threshold=0.2, mask_threshold=0.5, target_sizes=[cr.size[::-1]])[0]; sc = np.array([float(v) for v in r["scores"]], np.float32)
            ms = [r["masks"][j].cpu().numpy().astype(bool) for j in range(len(sc))]
        else:
            pr.set_image(np.array(cr)); ms, sc, _ = pr.predict(point_coords=np.array([[pt[0] - x0, pt[1] - y0]], np.float32), point_labels=np.array([1]), multimask_output=True); sc = sc.astype(np.float32)
        full = np.zeros((len(sc), H, W), bool)
        for j, m in enumerate(ms): full[j, y0:y1, x0:x1] = m
        d[nm], d[f"{nm}_s"] = np.packbits(full, axis=-1), sc
    np.savez_compressed(f, **d); done += 1
    if done % 50 == 1: print(f"{i + 1}/{len(keys)} {(time.time() - t0) / done:.2f}s/장 {k} mag={[round(float(d[n + '_mag']), 1) for n in ('Z1', 'Z2', 'Z4') if n + '_mag' in d]}", flush=True)
print("AXES_ZOOM_DONE", a.model, len(keys), round(time.time() - t0))
