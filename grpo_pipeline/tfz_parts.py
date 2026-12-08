"""design_tfgrpo.md §28.A L2 · L4 — RAGNet 설계용 묶음 300 장 (cwd $P/ipe). 정답 미사용. 3DOI 미사용.
python grpo_pipeline/tfz_parts.py list    (env qwen35) : 부위 나열 (§18.29 tfp_parts.py 프롬프트 그대로, 사진 + v1 물체 이름, 지시문 없음, 탐욕) → out/tfz/parts.json
                                                        + §28.A L1 이름 5 번 뽑기 (v1 프롬프트 P0, 사진 5 장 정상 배치, 온도 0.7, top_p · top_k 모델 기본값, seed 20000 + 순번, 60 토큰) → out/tfz/names5.json
python grpo_pipeline/tfz_parts.py sam3    (env sam3)   : 뽑기 이름마다 SAM3 v1 규칙 (임계 0.2, 상위 20, 점수 ≥ 0.5 합집합, 없으면 1 등, 후보 없으면 빈 마스크; tfy_sam.run 그대로) → out/tfz/samp/<id>.npz
                                                        + 부위 이름 목록 ((i) 공통 8 → (ii) Qwen → (iii) PACO, 최대 24, tfp_sam.names_for 그대로) 마다 SAM3 "the {part} of the {object}",
                                                        점수 ≥ 0.5 합집합, 없으면 빈 마스크 (tfp_sam.seg 그대로) → out/tfz/parts/<id>.npz
python grpo_pipeline/tfz_parts.py pieces  (env ipeval) : 물체 상자 (덤프 물체 인스턴스 합의 외접 상자) 안 SAM ViT-H 자동 분할 (axes_gran Gsub 설정) → out/tfz/pieces/<id>.npz (전부 저장, 거르기는 tfz_prep)"""
import json, os, re, sys, glob, time, numpy as np, torch
from PIL import Image
sys.path.insert(0, "grpo_pipeline")
TAG = os.environ.get("TFZ_TAG", "tfz"); BN = {"tfz": "ragnet", "tfz3umd": "umd", "tfz3ra": "ra", "tfz4umd": "umd4"}.get(TAG, "ragnet2")  # §30.19-5: tfz3umd · tfz3ra = UMD · ReasonAff 설계 묶음 (tfz_ds.DSET 와 같음); tfz · tfz2 는 예전 그대로  # §30.9: TFZ_TAG=tfz2 → 새 묶음 (ragnet2_*), 기본 = 어제 묶음
P = os.environ["AFF_ROOT"]; O = f"{P}/out/{TAG}"; BO = f"{P}/out/bench/{TAG}ragnet"; M = sys.argv[1]
B = json.load(open(f"{P}/test_pools/bundles/{TAG}.json")) if TAG.startswith("test") else json.load(open(f"{P}/out/tfx/bundles/{BN}_exp.json")) + json.load(open(f"{P}/out/tfx/bundles/{BN}_val.json"))  # 2026-11-26 §32: test 풀 = 정답 없는 묶음 (그 밖의 태그는 예전과 같음)
G = {}; [G.update(json.load(open(f))) for f in sorted(glob.glob(f"{BO}/gen_*.json"))]
PROMPT = 'List the main parts of the {object} shown in this image. Answer only JSON: {{"parts": ["...", ...]}} with at most 8 short part names (one or two words each).'
GEN = ["handle", "body", "blade", "lid", "button", "rim", "base", "mouth"]  # PACO 공통 부위 어휘 (tfp_sam.py 와 같음)
def fit(im): sc = 1024 / max(im.size); return im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc)))) if sc < 1 else im
t0 = time.time()
if M == "list":
    from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig
    m = AutoModelForMultimodalLM.from_pretrained(f"{P}/models/Qwen3.5-27B", dtype=torch.bfloat16, device_map={"": 0}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval(); proc = AutoProcessor.from_pretrained(f"{P}/models/Qwen3.5-27B")
    def gen(text, im):
        x = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda")
        with torch.no_grad(): o = m.generate(**x, max_new_tokens=120, do_sample=False)
        return proc.batch_decode(o[:, x["input_ids"].shape[-1]:], skip_special_tokens=True)[0]
    P0 = '{instr}\nWhich object part answers this (not the whole object)? Give the part name and the name of the object it belongs to, each as a plain noun of 1-2 words, with no adjectives and no location words. Answer in JSON format {{"part": "<part>", "object": "<object>"}}.'  # bench_gpu.py P0 그대로
    def jload(t):
        mm = re.search(r"\{.*\}", t, re.S)
        try: return json.loads(mm.group(0)) if mm else None
        except Exception: return None
    def parse(t):  # bench_gpu.py gen 과 같은 이름 문구
        j = jload(t) or {}; part = (j.get("part") or "part").strip().strip('"').lower(); obj = (j.get("object") or "object").strip().strip('"').lower()
        return dict(part=part, object=obj, text=f"the {part} of the {obj}", fallback=not (j.get("part") and j.get("object")))
    def gen5(text, im, seed):  # 정상 배치: 같은 사진 · 같은 글 5 개 (num_return_sequences 쓰지 않음, results_tfx.md 버그 점검)
        t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        x = proc(text=[t] * 5, images=[im] * 5, return_tensors="pt", padding=True).to("cuda"); assert x["input_ids"].shape[0] == 5; torch.manual_seed(seed)
        with torch.no_grad(): o = m.generate(**x, max_new_tokens=60, do_sample=True, temperature=0.7)
        return proc.batch_decode(o[:, x["input_ids"].shape[-1]:], skip_special_tokens=True)
    F5 = f"{O}/names5.json"; N5 = json.load(open(F5)) if os.path.exists(F5) else {}
    F_ = f"{O}/parts.json"; OUT = json.load(open(F_)) if os.path.exists(F_) else {}
    for n, s in enumerate(B):
        if s["id"] not in N5:
            N5[s["id"]] = [parse(t) for t in gen5(P0.format(instr=s["trps"]), fit(Image.open(s["image"]).convert("RGB")), 20000 + n + int(os.environ.get("TFZ_SEED_INDEX", "0")))]  # 저장소 판: 데모 --seed-index (평가 때 원래 순번, 기본 0 = 원래와 같음)
            if n % 25 == 0: json.dump(N5, open(F5, "w"), ensure_ascii=False, indent=1); print(f"names5 {n + 1}/{len(B)} {time.time() - t0:.0f}s {[q['text'] for q in N5[s['id']]]}", flush=True)
        if s["id"] in OUT or s["id"] not in G: continue
        ob = G[s["id"]]["object"]; t = gen(PROMPT.format(object=ob), fit(Image.open(s["image"]).convert("RGB"))); mm = re.search(r"\{.*\}", t, re.S); parts = []
        try: parts = [str(p).strip().lower() for p in json.loads(mm.group(0)).get("parts", [])][:8] if mm else []
        except Exception: parts = re.findall(r'"([^"]{1,30})"', t)[1:9]
        OUT[s["id"]] = dict(object=ob, raw=t, parts=parts)
        if n % 25 == 0: json.dump(OUT, open(F_, "w"), ensure_ascii=False, indent=1); print(f"parts {n + 1}/{len(B)} {time.time() - t0:.0f}s {ob}: {parts}", flush=True)
    json.dump(N5, open(F5, "w"), ensure_ascii=False, indent=1); print("TFZ_NAMES5_DONE", len(N5), "5 번 모두 같은 이름", sum(len({q["text"] for q in v}) == 1 for v in N5.values()), flush=True)
    json.dump(OUT, open(F_, "w"), ensure_ascii=False, indent=1); print("TFZ_PARTS_LIST_DONE", len(OUT), "빈 목록", sum(not v["parts"] for v in OUT.values()), f"{time.time() - t0:.0f}s")
elif M == "sam3":
    from transformers import Sam3Model, Sam3Processor
    PACO = json.load(open("configs/paco_parts.json")); PQ = json.load(open(f"{O}/parts.json")); os.makedirs(f"{O}/parts", exist_ok=True)
    def paco(ob):  # tfp_sam.paco 그대로
        ob = ob.lower().strip(); keys = {k.lower(): k for k in PACO}
        for c in (ob, ob.replace(" ", ""), ob.split()[-1] if ob.split() else ob, ob.rstrip("s")):
            if c in keys: return keys[c], PACO[keys[c]]
        return None, []
    def names_for(q):  # tfp_sam.names_for 그대로
        out = []
        for nm in GEN + q["parts"] + paco(q["object"])[1]:
            nm = re.sub(r"[^a-z ]", "", str(nm).lower().replace("_", " ")).strip()
            if nm and nm not in out: out.append(nm)
        return out[:24]
    m3 = Sam3Model.from_pretrained(f"{P}/models/sam3", dtype=torch.bfloat16).to("cuda").eval(); p3 = Sam3Processor.from_pretrained(f"{P}/models/sam3")
    def seg(img, text):  # tfp_sam.seg 그대로
        x = p3(images=img, text=text, return_tensors="pt").to("cuda", dtype=torch.bfloat16)
        with torch.no_grad(): o = m3(**x)
        r = p3.post_process_instance_segmentation(o, threshold=0.2, mask_threshold=0.5, target_sizes=[img.size[::-1]])[0]
        sc = [float(v) for v in r["scores"]]; keep = [j for j, s in enumerate(sc) if s >= .5]
        m = np.logical_or.reduce([r["masks"][j].cpu().numpy().astype(bool) for j in keep]) if keep else np.zeros(img.size[::-1], bool)
        return m, (max(sc) if sc else 0.0)
    def run3(img, t):  # tfy_sam.run 그대로 (v1 규칙)
        x = p3(images=img, text=t, return_tensors="pt").to("cuda", dtype=torch.bfloat16)
        with torch.no_grad(): o = m3(**x)
        r = p3.post_process_instance_segmentation(o, threshold=0.2, mask_threshold=0.5, target_sizes=[img.size[::-1]])[0]; sc = [float(v) for v in r["scores"]]; order = np.argsort([-v for v in sc])[:20]
        if not len(order): return np.zeros((img.size[1], img.size[0]), bool), 0
        hi = [i for i in order if sc[i] >= .5] or [order[0]]; return np.logical_or.reduce([r["masks"][i].cpu().numpy().astype(bool) for i in hi]), len(order)
    N5 = json.load(open(f"{O}/names5.json")); os.makedirs(f"{O}/samp", exist_ok=True); n = nt = 0
    for s in B:
        f = f"{O}/samp/{s['id']}.npz"
        if os.path.exists(f) or s["id"] not in N5: continue
        img = Image.open(s["image"]).convert("RGB"); T = sorted({q["text"] for q in N5[s["id"]]}); ms, ncs = [], []
        for t in T: mk, c = run3(img, t); ms.append(mk); ncs.append(c); nt += 1
        np.savez_compressed(f, texts=np.array(T), masks=np.packbits(np.stack(ms), axis=-1), n_cand=np.array(ncs), shape=np.array([img.size[1], img.size[0]])); n += 1
    print("TFZ_SAMP_SAM3_DONE", n, f"문구 {nt}", f"{time.time() - t0:.0f}s", flush=True)
    n = nc = 0
    for s in B:
        f = f"{O}/parts/{s['id']}.npz"
        if os.path.exists(f) or s["id"] not in PQ: continue
        q = PQ[s["id"]]; img = Image.open(s["image"]).convert("RGB"); nms = names_for(q); PM, SC = [], []
        for nm in nms: mk, sc = seg(img, f"the {nm} of the {q['object']}"); PM.append(mk); SC.append(sc); nc += 1
        np.savez_compressed(f, masks=np.packbits(np.asarray(PM, bool), axis=-1), shape=np.array([img.size[1], img.size[0]]), names=np.array(nms), score=np.array(SC, np.float32), qwen=np.array([nm in q["parts"] for nm in nms])); n += 1
        if n % 50 == 1: print(f"parts sam3 {n} {(time.time() - t0) / n:.2f}s/장 문구 {nc / n:.1f}/장", flush=True)
    print("TFZ_PARTS_SAM3_DONE", n, f"문구 {nc}", f"{time.time() - t0:.0f}s")
elif M == "pieces":
    import comb_lib as L
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    os.makedirs(f"{O}/pieces", exist_ok=True)
    sam = sam_model_registry["vit_h"](checkpoint=os.environ["SAM_CKPT"]).to("cuda").eval()
    amg = SamAutomaticMaskGenerator(sam, points_per_side=16, pred_iou_thresh=.8, stability_score_thresh=.9, min_mask_region_area=50, points_per_batch=16)  # axes_gran 과 같은 설정
    n = nobj = 0
    for s in B:
        f = f"{O}/pieces/{s['id']}.npz"; d = f"{BO}/dump/{s['id']}.npz"
        if os.path.exists(f) or not os.path.exists(d): continue
        z = np.load(d); H, W, cm, cs, ua, Om, n7 = L.base(z)
        if not Om.any(): np.savez_compressed(f, masks=np.zeros((0,), np.uint8), pred_iou=np.zeros(0, np.float32), shape=np.array([H, W]), box=np.zeros(4, int)); nobj += 1; continue
        x0, x1, y0, y1 = L.bbox(Om, pad=0); img = np.array(Image.open(s["image"]).convert("RGB").resize((W, H))); out = amg.generate(img[y0:y1, x0:x1]); ms, pi = [], []
        for r in sorted(out, key=lambda r: -r["predicted_iou"]):
            full = np.zeros((H, W), bool); full[y0:y1, x0:x1] = r["segmentation"]; ms.append(full); pi.append(r["predicted_iou"])
        np.savez_compressed(f, masks=np.packbits(np.asarray(ms, bool), axis=-1) if ms else np.zeros((0,), np.uint8), pred_iou=np.array(pi, np.float32), shape=np.array([H, W]), box=np.array([x0, x1, y0, y1])); n += 1; torch.cuda.empty_cache()
        if n % 50 == 1: print(f"pieces {n} {(time.time() - t0) / n:.2f}s/장 조각 {len(ms)}", flush=True)
    print("TFZ_PIECES_DONE", n, "물체 없음", nobj, f"{time.time() - t0:.0f}s")
