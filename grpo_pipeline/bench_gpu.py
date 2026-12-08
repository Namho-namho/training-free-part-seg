"""기준선 v1 (why2 §8.34 고정 "(3) + 빈 출력 대신") 을 분야 표준 벤치마크에 그대로 — GPU 부분. 정답 미사용, 설정 조정 없음.
프롬프트·임계값은 comb_gpu.py 의 tgen(P0, PP)·tdump·tsam 과 같다. 다른 점: 물체 인스턴스용 물체 이름은 데이터셋 이름이 없으므로 Qwen 물체 이름(AED·Ego 와 같은 방식).
python bench_gpu.py --stage gen|dump|m13 --samples <samples.json> [--part i/n]
samples.json = [{"id", "image", "trps", ...}]  출력: out/bench/<ds>/{gen_<i>.json, dump/<id>.npz, m13/<id>.npz}"""
import json, os, re, sys, glob, argparse, time, numpy as np, torch
from PIL import Image
P = os.environ["AFF_ROOT"]
ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["gen", "dump", "m13"]); ap.add_argument("--samples", required=True); ap.add_argument("--part", default="0/1"); a = ap.parse_args()
S = json.load(open(a.samples)); DS = os.path.basename(a.samples).replace("_samples.json", ""); O = f"{P}/out/bench/{DS}"; [os.makedirs(f"{O}/{d}", exist_ok=True) for d in ("dump", "m13")]
I, N = map(int, a.part.split("/")); S = S[I::N]
def jload(t):
    m = re.search(r"\{.*\}", t, re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None
def fit(im): sc = 1024 / max(im.size); return im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc)))) if sc < 1 else im
def gens():
    G = {}; [G.update(json.load(open(f))) for f in sorted(glob.glob(f"{O}/gen_*.json"))]; return G
if a.stage == "gen":
    from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig
    m = AutoModelForMultimodalLM.from_pretrained(f"{P}/models/Qwen3.5-27B", dtype=torch.bfloat16, device_map={"": 0}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval(); proc = AutoProcessor.from_pretrained(f"{P}/models/Qwen3.5-27B")
    def gen(im, text, mx=100):
        c = ([{"type": "image", "image": im}] if im is not None else []) + [{"type": "text", "text": text}]
        x = proc.apply_chat_template([{"role": "user", "content": c}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda")
        with torch.no_grad(): o = m.generate(**x, max_new_tokens=mx, do_sample=False)
        return proc.batch_decode(o[:, x["input_ids"].shape[-1]:], skip_special_tokens=True)[0]
    P0 = '{instr}\nWhich object part answers this (not the whole object)? Give the part name and the name of the object it belongs to, each as a plain noun of 1-2 words, with no adjectives and no location words. Answer in JSON format {{"part": "<part>", "object": "<object>"}}.'
    PP = '{instr}\nOutput one point strictly inside the answer region and its bounding box, in JSON format {{"point_2d": [x, y], "bbox_2d": [x1, y1, x2, y2]}}.'
    F = f"{O}/gen_{I}.json"; OUT = json.load(open(F)) if os.path.exists(F) else {}; t0 = time.time(); n = 0
    for s in S:
        if s["id"] in OUT: continue
        im0 = Image.open(s["image"]).convert("RGB"); W, H = im0.size; im = fit(im0)
        j = jload(gen(im, P0.format(instr=s["trps"]), 60)) or {}; part = (j.get("part") or "part").strip().strip('"').lower(); obj = (j.get("object") or "object").strip().strip('"').lower()
        r = dict(part=part, object=obj, text=f"the {part} of the {obj}", fallback=not (j.get("part") and j.get("object")))
        t = gen(im, PP.format(instr=s["trps"]), 80); mm = re.search(r'"point_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]', t); r["point"] = [float(mm.group(1)) / 1000 * W, float(mm.group(2)) / 1000 * H] if mm else None
        OUT[s["id"]] = r; n += 1
        if n % 25 == 1: json.dump(OUT, open(F, "w"), indent=1, ensure_ascii=False); print(f"gen {len(OUT)}/{len(S)} {(time.time()-t0)/n:.1f}s {r}", flush=True)
    json.dump(OUT, open(F, "w"), indent=1, ensure_ascii=False); print("BENCH_GEN_DONE", DS, len(OUT), round(time.time() - t0))
elif a.stage == "dump":
    from transformers import Sam3Model, Sam3Processor
    m3 = Sam3Model.from_pretrained(f"{P}/models/sam3", dtype=torch.bfloat16).to("cuda").eval(); p3 = Sam3Processor.from_pretrained(f"{P}/models/sam3")
    def run(img, t):
        x = p3(images=img, text=t, return_tensors="pt").to("cuda", dtype=torch.bfloat16)
        with torch.no_grad(): o = m3(**x)
        r = p3.post_process_instance_segmentation(o, threshold=0.2, mask_threshold=0.5, target_sizes=[img.size[::-1]])[0]; order = np.argsort([-float(v) for v in r["scores"]])[:20]
        ms = np.stack([r["masks"][i].cpu().numpy().astype(bool) for i in order]) if len(order) else np.zeros((0, img.size[1], img.size[0]), bool)
        return ms, np.array([float(r["scores"][i]) for i in order], np.float32)
    G = gens(); t0 = time.time(); n = 0
    for s in S:
        f = f"{O}/dump/{s['id']}.npz"
        if os.path.exists(f) or s["id"] not in G: continue
        img = Image.open(s["image"]).convert("RGB"); g = G[s["id"]]; cm, cs = run(img, g["text"]); om, os_ = run(img, g["object"])
        np.savez_compressed(f, concept=np.packbits(cm, axis=-1), concept_scores=cs, obj=np.packbits(om, axis=-1), obj_scores=os_, shape=np.array([img.size[1], img.size[0]]), concept_text=g["text"], obj_text=g["object"]); n += 1
        if n % 200 == 1: print(f"dump {n} {(time.time()-t0)/n:.2f}s", flush=True)
    print("BENCH_DUMP_DONE", DS, n, round(time.time() - t0))
else:
    sys.path.insert(0, f"{P}/code"); from segment_anything import sam_model_registry, SamPredictor
    pr = SamPredictor(sam_model_registry["vit_h"](checkpoint=f"{P}/models/sam/sam_vit_h_4b8939.pth").to("cuda").eval()); G = gens(); t0 = time.time(); n = 0
    for s in S:
        f = f"{O}/m13/{s['id']}.npz"; d = f"{O}/dump/{s['id']}.npz"
        if os.path.exists(f) or s["id"] not in G or G[s["id"]]["point"] is None or not os.path.exists(d): continue
        if len(np.load(d)["concept_scores"]): continue  # 빈 출력 대신하기는 (3) 이 빈 사진에서만 쓰임 — 그 사진만 계산
        img = np.array(Image.open(s["image"]).convert("RGB")); pr.set_image(img); ms, sc, _ = pr.predict(point_coords=np.array([G[s["id"]]["point"]], np.float32), point_labels=np.array([1]), multimask_output=True)
        np.savez_compressed(f, m13=np.packbits(ms, axis=-1), m13_scores=sc, shape=np.array(img.shape[:2])); n += 1
    print("BENCH_M13_DONE", DS, n, round(time.time() - t0))
