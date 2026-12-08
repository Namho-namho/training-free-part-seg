"""design_tfgrpo.md §28.1 후보 풀 — RAGNet 설계용 묶음 (경험용 100 + 확인용 200). cwd $P/ipe. 정답 미사용. 3DOI 미사용.
python grpo_pipeline/tfz_pool.py samples  (env ipeval) → out/tfz/tfzragnet_samples.json (bench_gpu.py 입력; 출력은 out/bench/tfzragnet/)
python grpo_pipeline/tfz_pool.py items    (env ipeval) → out/tfz/items.json, keys.json (axes_* 입력, AXES_XE=1)
python grpo_pipeline/tfz_pool.py rex      (env rexsam) → out/tfz/rex/<id>.npz (같은 v1 이름 → Rex-Omni detection · pointing → SAM2.1-L, A4 코드 규칙 = tfy_rex.py · tfs_gpu.seg), out/tfz/rex/stats.json
                                            + §28.A L3 RP: Qwen 이 나열한 부위 이름 (out/tfz/parts.json, 최대 8) "the {part} of the {object}" 마다 같은 방법 → out/tfz/rexp/<id>.npz"""
import json, os, sys, time, glob
import numpy as np
TAG = os.environ.get("TFZ_TAG", "tfz"); BN = {"tfz": "ragnet", "tfz3umd": "umd", "tfz3ra": "ra", "tfz4umd": "umd4"}.get(TAG, "ragnet2")  # §30.19-5: tfz3umd · tfz3ra = UMD · ReasonAff 설계 묶음 (tfz_ds.DSET 와 같음); tfz · tfz2 는 예전 그대로  # §30.9: TFZ_TAG=tfz2 → 새 묶음 (ragnet2_*), 기본 = 어제 묶음
P = os.environ["AFF_ROOT"]; O = f"{P}/out/{TAG}"; os.makedirs(O, exist_ok=True); DS = f"{TAG}ragnet"; BO = f"{P}/out/bench/{DS}"
B = json.load(open(f"{P}/test_pools/bundles/{TAG}.json")) if TAG.startswith("test") else json.load(open(f"{P}/out/tfx/bundles/{BN}_exp.json")) + json.load(open(f"{P}/out/tfx/bundles/{BN}_val.json"))  # 2026-11-26 §32: test 풀 = 정답 없는 묶음 (그 밖의 태그는 예전과 같음)
M = sys.argv[1]
def gens():
    G = {}; [G.update(json.load(open(f))) for f in sorted(glob.glob(f"{BO}/gen_*.json"))]; return G
if M == "samples":
    assert len({s["id"] for s in B}) == len(B) and (TAG.startswith("test") or len(B) == 300), len(B)
    json.dump([dict(id=s["id"], image=s["image"], trps=s["trps"]) for s in B], open(f"{O}/{DS}_samples.json", "w"), ensure_ascii=False)
    print("TFZ_SAMPLES", len(B))
elif M == "items":
    G = gens(); it = []
    for s in B:
        if s["id"] in G and os.path.exists(f"{BO}/dump/{s['id']}.npz"):
            it.append(dict(key=f"{DS}__{s['id']}", split=DS, img=s["image"], npz=f"{BO}/dump/{s['id']}.npz", gt=s.get("gt"), trps=s["trps"], point=G[s["id"]]["point"]))
    json.dump(it, open(f"{O}/items.json", "w")); json.dump([x["key"] for x in it], open(f"{O}/keys.json", "w"))
    print("TFZ_ITEMS", len(it), "/", len(B), "점 없음", sum(x["point"] is None for x in it))
elif M == "rex":
    import torch
    from PIL import Image
    from rex_omni import RexOmniWrapper
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    RO = f"{O}/rex"; os.makedirs(RO, exist_ok=True); SF = f"{RO}/stats.json"; ST = json.load(open(SF)) if os.path.exists(SF) else {}; G = gens()
    RK = dict(model_path="IDEA-Research/Rex-Omni", backend="transformers", max_tokens=4096, temperature=0.0, top_p=0.05, top_k=1, repetition_penalty=1.05)
    try: rex = RexOmniWrapper(**RK); ATTN = "flash_attention_2"
    except Exception as e: print("flash-attn 실패 → sdpa:", repr(e)[:300], flush=True); rex = RexOmniWrapper(**RK, attn_implementation="sdpa"); ATTN = "sdpa"
    dev = torch.device("cuda"); sam = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large")
    def parse(r):
        try: pr = r["extracted_predictions"]; kl = list(pr); return [p["coords"] for p in pr[kl[0]]]
        except Exception: return None
    def seg(H, W, boxes, points):  # tfy_rex.seg 그대로
        if boxes is None or points is None: return None, "none"
        cp, cb = points or [], boxes or []
        if len(cp) > 0 and len(cb) != len(cp): it, mode = list(zip([None] * len(cp), cp)), "points"
        elif len(cp) > 0: it, mode = list(zip(cb, cp)), "pairs"
        else: it, mode = [], "empty"
        m = np.zeros((H, W), bool)
        for b, p in it:
            ms, sc, _ = sam.predict(point_coords=[p], point_labels=[1], box=b, multimask_output=True)
            m = np.logical_or(m, np.asarray(ms[int(torch.argmax(torch.tensor(sc)))]).squeeze().astype(bool))
        return m, mode
    def one(img, text, H, W):
        boxes = points = None; err = ""
        try:
            rd = rex.inference(images=img, task="detection", categories=[text])[0]; rp = rex.inference(images=img, task="pointing", categories=[text])[0]; boxes, points = parse(rd), parse(rp)
        except Exception as e: err = "rex " + repr(e)[:200]
        try:
            with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16): m, mode = seg(H, W, boxes, points)
        except Exception as e: m, mode, err = None, "sam_error", err + " sam " + repr(e)[:200]
        return (m if m is not None else np.zeros((H, W), bool)), m is not None, mode, err
    PQ = json.load(open(f"{O}/parts.json")); RP = f"{O}/rexp"; os.makedirs(RP, exist_ok=True)
    t0 = time.time(); n = npart = 0
    for s in B:
        sid = s["id"]
        if sid not in G or (sid in ST and os.path.exists(f"{RP}/{sid}.npz")): continue
        text = G[sid]["text"]; img = Image.open(s["image"]).convert("RGB"); W, H = img.size
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16): sam.set_image(np.array(img))
        mk, has, mode, err = one(img, text, H, W)
        np.savez_compressed(f"{RO}/{sid}.npz", mask=np.packbits(mk, axis=-1), shape=np.array([H, W]))
        ST[sid] = dict(text=text, has=has, mode=mode, px=int(mk.sum()), err=err)
        q = PQ.get(sid, {}); nms = []; ms = []; md = []
        for p_ in (q.get("parts") or [])[:8]:
            t_ = f"the {p_} of the {q['object']}"
            if t_ in nms: continue
            m_, h_, mo_, e_ = one(img, t_, H, W); nms.append(t_); ms.append(m_); md.append(mo_); npart += 1
        np.savez_compressed(f"{RP}/{sid}.npz", masks=np.packbits(np.asarray(ms, bool), axis=-1) if ms else np.zeros((0,), np.uint8), shape=np.array([H, W]), names=np.array(nms), modes=np.array(md)); n += 1
        if n < 3 or n % 25 == 0: print(f"rex {n} {sid[:30]} \"{text}\" {mode} px {int(mk.sum())} 부위 {len(nms)} {(time.time() - t0) / n:.2f}s/장", flush=True); json.dump(ST, open(SF, "w"), ensure_ascii=False)
    json.dump(ST, open(SF, "w"), ensure_ascii=False)
    print("TFZ_REX_DONE", n, len(ST), ATTN, "빈", sum(v["px"] == 0 for v in ST.values()), "부위 문구", npart, f"{time.time() - t0:.0f}s")
