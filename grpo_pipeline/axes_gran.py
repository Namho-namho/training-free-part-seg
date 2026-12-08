"""why2.md §8.38 축 ④ 크기 단위 (로컬 3070, env ipeval, 정답 미사용, test 미사용). Semantic-SAM 설치가 막혀 대안(SAM 프롬프트 조합)으로 단계를 늘린다.
대상: out/axes/sets.json 고정 254장 ∪ IP dev+풀 1,315. 점 = Qwen 점(out/ns/rows.json), 상자 = (3) 합치기 마스크의 외접 사각형.
G3  = 점 → multimask 3개 (지금)
Gpb = 점 + 상자 배율 1.0 / 0.5 / 0.25 (점 중심) → 각 multimask 3개 (최대 9)
Gsub = (3) 상자를 잘라 자동 분할(점 16×16) → (3) 마스크 안 70% 이상·(3) 면적의 2% 이상 조각
출력: out/axes/gran/<key>.npz"""
import json, os, sys, time, numpy as np, torch
from PIL import Image
from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator
sys.path.insert(0, "grpo_pipeline"); import comb_lib as L
import axes_xe; O = f"{axes_xe.OUT}/gran"; os.makedirs(O, exist_ok=True)
if axes_xe.XE: IT, R = {}, {}  # 저장소 판: XE 실행에서는 옛 InstructPart 목록을 읽지 않음 (바로 아래 줄에서 IT · R 을 XE 목록으로 바꾸므로 결과 같음)
else: S = json.load(open("out/axes/sets.json")); IT = dict(S["items"]); R = {f"{r['ds']}__{r['id']}": r for r in json.load(open("out/ns/rows.json"))}
for x in ([] if axes_xe.XE else json.load(open("out/sel/items.json"))):  # 저장소 판: XE 실행에서는 안 읽음
    if x["ds"] == "InstructPart" and x["key"] not in IT: IT[x["key"]] = dict(key=x["key"], ds="InstructPart", id=x["id"], img=R[x["key"]]["img"], npz=f"out/masks_dump/{x['id']}.npz")
if axes_xe.XE: IT = axes_xe.items(); R.update(axes_xe.rows())
IT = axes_xe.subset(IT)
sam = sam_model_registry["vit_h"](checkpoint=axes_xe.SAM_CKPT).to("cuda").eval()
pr = SamPredictor(sam); amg = SamAutomaticMaskGenerator(sam, points_per_side=16, pred_iou_thresh=.8, stability_score_thresh=.9, min_mask_region_area=50, points_per_batch=16)
if axes_xe.LOWMEM:  # 로컬 3070 전용: fp16 자동 혼합 (기본 꺼짐 = dev 와 같은 fp32)
    ac = lambda f: torch.autocast("cuda", dtype=torch.float16)(f); pr.set_image, pr.predict, amg.generate = ac(pr.set_image), ac(pr.predict), ac(amg.generate)
pk = lambda ms: np.packbits(np.asarray(ms, bool).reshape(-1, *np.asarray(ms).shape[-2:]), axis=-1)
NOOM = 0
def amg_safe(cr):
    """AXES_LOWMEM(로컬 전용)일 때만 조각 긴 변 > 1500 을 1024 로 줄여 생성. 기본은 원래와 같음"""
    global NOOM
    h, w = cr.shape[:2]
    if not (axes_xe.LOWMEM and max(h, w) > 1500): return amg.generate(cr)
    if True:  # AED·Ego 의 큰 조각: 긴 변 1024 로 줄여 생성 (원 크기 시도의 메모리 부족 예외가 GPU 메모리를 붙잡아 다음 사진까지 실패시킴)
        NOOM += 1; s = 1024 / max(h, w); import cv2
        out = amg.generate(cv2.resize(cr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA))
        for m in out: m["segmentation"] = cv2.resize(m["segmentation"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        return out
keys = sorted(IT); t0 = time.time(); done = 0
for i, k in enumerate(keys):
    f = f"{O}/{k}.npz"
    if os.path.exists(f): continue
    x = IT[k]; z = np.load(x["npz"]); H, W, cm, cs, ua, Om, n7 = L.base(z); pt = R[k]["point"]
    img = np.array(Image.open(x["img"]).convert("RGB").resize((W, H))); d = dict(shape=np.array([H, W]))
    pr.set_image(img)
    if pt is not None:
        p = np.array([pt], np.float32); ms, sc, _ = pr.predict(point_coords=p, point_labels=np.array([1]), multimask_output=True); d["G3"], d["G3_s"] = pk(ms), sc
    if ua.any():
        ys, xs = np.nonzero(ua); bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        cx, cy = (pt if pt is not None else ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)); gm, gs, gl = [], [], []
        for s in (() if axes_xe.XE else (1.0, .5, .25)):
            b = np.array([max(0, cx - bw * s / 2), max(0, cy - bh * s / 2), min(W, cx + bw * s / 2), min(H, cy + bh * s / 2)], np.float32) if s < 1 else np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
            kw = dict(box=b, multimask_output=True)
            if pt is not None: kw.update(point_coords=np.array([pt], np.float32), point_labels=np.array([1]))
            ms, sc, _ = pr.predict(**kw); gm += list(ms); gs += list(sc); gl += [s] * 3
        if gm: d["Gpb"], d["Gpb_s"], d["Gpb_scale"] = pk(gm), np.array(gs, np.float32), np.array(gl, np.float32)
        b = L.bbox(ua); x0, x1, y0, y1 = b; sub = []
        for m in amg_safe(img[y0:y1, x0:x1]):
            full = np.zeros((H, W), bool); full[y0:y1, x0:x1] = m["segmentation"]; a = full.sum()
            if a >= .02 * ua.sum() and np.logical_and(full, ua).sum() >= .7 * a: sub.append(full)
        d["Gsub"] = pk(sub) if sub else np.zeros((0,), np.uint8)
    np.savez_compressed(f, **d); done += 1; torch.cuda.empty_cache()
    if done % 50 == 1: print(f"{i + 1}/{len(keys)} {(time.time() - t0) / done:.2f}s/장 {k} sub={len(d.get('Gsub', [])) if 'Gsub' in d and d['Gsub'].size else 0}", flush=True)
print("AXES_GRAN_DONE", len(keys), round(time.time() - t0), "oom_fallback", NOOM)
