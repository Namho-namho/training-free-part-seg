"""why2.md §8.37 축 ② 예시 프롬프트 (로컬 3070, env sam3l, 정답 미사용, test 미사용).
대상: out/axes/sets.json 고정 254장 ∪ IP dev+풀 1,315. 입력 = (3) 덤프(개념 마스크·점수·물체 마스크) + 그 글.
E+ = 글 + (3) 최고 점수 마스크 상자(양성). E0 = 같은 상자, 글 없음. E± = E+ + 물체 밖 80% 넘는 점수≥0.5 마스크 상자(음성).
출력: out/axes/ex/<key>.npz — 방식별 마스크(점수 ≥ 0.2 전부, packbits)와 점수, 상자."""
import json, os, sys, time, numpy as np, torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor
sys.path.insert(0, "grpo_pipeline"); import comb_lib as L
import axes_xe; O = f"{axes_xe.OUT}/ex"; os.makedirs(O, exist_ok=True)
if axes_xe.XE: IT, R = {}, {}  # 저장소 판: XE 실행에서는 옛 InstructPart 목록을 읽지 않음 (아래 줄에서 IT · R 을 XE 목록으로 바꾸므로 결과 같음)
else: S = json.load(open("out/axes/sets.json")); IT = dict(S["items"]); R = {f"{r['ds']}__{r['id']}": r for r in json.load(open("out/ns/rows.json"))}
for x in ([] if axes_xe.XE else json.load(open("out/sel/items.json"))):  # 저장소 판: XE 실행에서는 안 읽음
    if x["ds"] == "InstructPart" and x["key"] not in IT: r = R[x["key"]]; IT[x["key"]] = dict(key=x["key"], ds="InstructPart", id=x["id"], img=r["img"], npz=f"out/masks_dump/{x['id']}.npz")
if axes_xe.XE: IT = axes_xe.items(); R.update(axes_xe.rows())
IT = axes_xe.subset(IT)
XG = {} if axes_xe.XE else {"AED": json.load(open("out/exp_x/aed/gen.json")), "EgoAfford": json.load(open("out/exp_x/ego/gen.json"))}  # 저장소 판: XE 실행의 덤프에는 concept_text 가 있어 안 씀
m3 = Sam3Model.from_pretrained("models/sam3", dtype=torch.bfloat16).to("cuda").eval(); p3 = Sam3Processor.from_pretrained("models/sam3")
def run(img, text, boxes, labels):
    kw = dict(images=img, return_tensors="pt")
    if text is not None: kw["text"] = text
    if boxes: kw.update(input_boxes=[boxes], input_boxes_labels=[labels])
    x = p3(**kw).to("cuda", dtype=torch.bfloat16)
    with torch.no_grad(): o = m3(**x)
    r = p3.post_process_instance_segmentation(o, threshold=0.2, mask_threshold=0.5, target_sizes=[img.size[::-1]])[0]
    sc = np.array([float(v) for v in r["scores"]], np.float32); ms = np.stack([r["masks"][i].cpu().numpy().astype(bool) for i in range(len(sc))]) if len(sc) else np.zeros((0, img.size[1], img.size[0]), bool)
    return np.packbits(ms, axis=-1), sc
def box(m): ys, xs = np.nonzero(m); return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
keys = sorted(IT); t0 = time.time(); done = 0
for i, k in enumerate(keys):
    f = f"{O}/{k}.npz"
    if os.path.exists(f): continue
    x = IT[k]; z = np.load(x["npz"]); H, W, cm, cs, ua, Om, n7 = L.base(z)
    text = str(z["concept_text"]) if "concept_text" in z.files else XG[x["ds"]][x["id"]]["text"]
    img = Image.open(x["img"]).convert("RGB")
    if img.size != (W, H): img = img.resize((W, H))
    d = dict(shape=np.array([H, W]), text=np.array(text))
    if len(cs):
        top = int(np.argmax(cs)); pb = box(cm[top]); neg = [box(cm[j]) for j in range(len(cs)) if cs[j] >= .5 and Om.any() and np.logical_and(cm[j], Om).sum() < .2 * max(1, cm[j].sum())]
        d["pos"] = np.array(pb); d["neg"] = np.array(neg).reshape(-1, 4)
        d["Ep"], d["Ep_s"] = run(img, text, [pb], [1]); (0 if axes_xe.XE else d.update(zip(("E0", "E0_s"), run(img, None, [pb], [1]))))
        if neg: d["Epm"], d["Epm_s"] = run(img, text, [pb] + neg, [1] + [0] * len(neg))
    np.savez_compressed(f, **d); done += 1
    if done % 50 == 1: print(f"{i + 1}/{len(keys)} {(time.time() - t0) / done:.2f}s/장 {k} neg={len(d.get('neg', []))}", flush=True)
print("AXES_EX_DONE", len(keys), round(time.time() - t0))
