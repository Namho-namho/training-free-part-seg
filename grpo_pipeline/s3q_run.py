"""s3q_run.py = sam3_agent_run.py 와 같고 시간 재기만 더함 (design_tfgrpo.md §36.9, 사용자 2026-11-26 "SAM3 Agent 스모크도 사진당 시간 나누기"): LLM 호출 (send) · SAM3 호출 (call_sam) 을 감싸 표본마다 횟수 · 초, 시작 시각, 모델 올리기 초 (load_sec.json). 방법 · 설정 · 호출은 그대로.
안 B: Meta 공식 SAM3 Agent (sam3/agent, 기본 설정: Qwen3-VL-8B-Thinking via vLLM, 도구·프롬프트·상한 100 그대로) 를 InstructPart 지시문(TRPS) 그대로 질의로 실행.
출력: 샘플별 pred/history json(공식 포맷) + 우리 요약(IoU, 호출 수, 시간, 실패 유형)."""
import time; T_PROC = time.time()
import json, os, sys, time, argparse, traceback, numpy as np, cv2, torch
from functools import partial
P = os.environ["AFF_ROOT"]; ap = argparse.ArgumentParser(); ap.add_argument("--samples", default=f"{P}/data/clean232_samples.json"); ap.add_argument("--out", default=f"{P}/out/sam3_agent"); ap.add_argument("--n", type=int, default=100000); ap.add_argument("--server", default="http://127.0.0.1:8001/v1"); ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Thinking"); a = ap.parse_args()
os.makedirs(f"{a.out}/agent_output", exist_ok=True); S = json.load(open(a.samples))[:a.n]
for s in S:  # 파일럿 샘플 파일은 로컬 경로 → 서버 경로로
    if not (os.path.isabs(s["image"]) and os.path.exists(s["image"])): s["image"] = os.path.join(f"{P}/data/instructpart_test", "images", os.path.basename(s["image"])); s["mask"] = os.path.join(f"{P}/data/instructpart_test", "masks", os.path.basename(s["mask"]))
# 공식 노트북 examples/sam3_agent.ipynb 5번 셀 그대로: TF32, 전역 bfloat16 autocast, 전역 inference_mode
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
torch.inference_mode().__enter__()
import sam3; from sam3 import build_sam3_image_model; from sam3.model.sam3_image_processor import Sam3Processor
from sam3.agent.client_llm import send_generate_request as sgr; from sam3.agent.client_sam3 import call_sam_service as css; from sam3.agent.inference import run_single_image_inference
bpe = f"{os.path.dirname(sam3.__file__)}/assets/bpe_simple_vocab_16e6.txt.gz"; model = build_sam3_image_model(bpe_path=bpe, checkpoint_path=f"{P}/models/sam3/sam3.pt", load_from_HF=False); processor = Sam3Processor(model, confidence_threshold=0.5)
llm_config = dict(provider="vllm", model=a.model, api_key="DUMMY_API_KEY", name="qwen3_vl_8b_thinking"); send = partial(sgr, server_url=a.server, model=a.model, api_key="DUMMY_API_KEY"); call_sam = partial(css, sam3_processor=processor)
TM = {}  # 시간 재기 (s3q_run.py 에만): 감싼 함수는 받은 인자 그대로 넘기고 결과 그대로 돌려줌
def timed(fn, k):
    def w(*args, **kw):
        t = time.time()
        try: return fn(*args, **kw)
        finally: TM[f"{k}_sec"] = TM.get(f"{k}_sec", 0.0) + time.time() - t; TM[f"{k}_n"] = TM.get(f"{k}_n", 0) + 1
    return w
send = timed(send, "llm"); call_sam = timed(call_sam, "sam")
json.dump(dict(import_and_sam3_build_sec=round(time.time() - T_PROC, 1)), open(f"{a.out}/load_sec.json", "w"))
def rle_decode_any(m, H, W):
    try:
        from pycocotools import mask as mu; r = dict(m); 
        if isinstance(r.get("counts"), str): r["counts"] = r["counts"].encode()
        return mu.decode(r).astype(bool)
    except Exception: pass
    try: from sam3.train.masks_ops import rle_decode; return np.asarray(rle_decode(m)).astype(bool).reshape(H, W)
    except Exception as e: raise RuntimeError(f"rle decode failed: {e}")
SUM = f"{a.out}/summary.json"; OUT = json.load(open(SUM)) if os.path.exists(SUM) else {}
for i, s in enumerate(S):
    sid = s["id"]
    if sid in OUT: continue
    gt = cv2.imread(s["mask"], 0); gt = (gt > 127) if gt.max() > 1 else (gt > 0); H, W = gt.shape; TM.clear(); t0 = time.time(); rec = dict(id=sid, prompt=s["trps"], iou=0.0, inter=0, pred_area=0, gt_area=int(gt.sum()), n_masks=0, status="ok", llm_calls=None, sec=None)
    base = f"{os.path.splitext(os.path.basename(s['image']))[0]}_{s['trps'].replace('/', '_').replace(' ', '_')}_agent_qwen3_vl_8b_thinking"
    try:
        run_single_image_inference(s["image"], s["trps"], llm_config, send, call_sam, output_dir=f"{a.out}/agent_output", debug=(i < 2))
        pj = f"{a.out}/agent_output/{base}_pred.json"; hj = f"{a.out}/agent_output/{base}_history.json"
        pred = json.load(open(pj)) if os.path.exists(pj) else {}; hist = json.load(open(hj)) if os.path.exists(hj) else []
        rec["llm_calls"] = sum(1 for m in hist if isinstance(m, dict) and m.get("role") == "assistant"); rec["history_file"] = os.path.basename(hj); rec["pred_keys"] = list(pred.keys())[:8]
        masks = pred.get("pred_masks") or []; rec["n_masks"] = len(masks)
        if masks:
            un = np.zeros((H, W), bool)
            for m in masks:
                if isinstance(m, str): mk = rle_decode_any({"size": [pred["orig_img_h"], pred["orig_img_w"]], "counts": m}, H, W)  # 공식 출력: COCO 압축 RLE counts 문자열 (viz.py 와 같은 디코드)
                else: mk = rle_decode_any(m, H, W) if isinstance(m, dict) else np.asarray(m).astype(bool)
                if mk.shape != (H, W): mk = cv2.resize(mk.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                un |= mk
            inter = int(np.logical_and(un, gt).sum()); u = int(np.logical_or(un, gt).sum()); rec.update(iou=inter / u if u else 0.0, inter=inter, pred_area=int(un.sum()))
        else: rec["status"] = "no_mask"
    except Exception as e: rec["status"] = "error"; rec["error"] = repr(e)[:300]; rec["traceback"] = traceback.format_exc()[-1500:]; print(rec["traceback"], flush=True)
    rec["sec"] = time.time() - t0; rec.update(t_start=t0, llm_sec=round(TM.get("llm_sec", 0.0), 2), llm_n=TM.get("llm_n", 0), sam_sec=round(TM.get("sam_sec", 0.0), 2), sam_n=TM.get("sam_n", 0)); OUT[sid] = rec; json.dump(OUT, open(SUM, "w"), indent=1, ensure_ascii=False)
    print(f"{i+1}/{len(S)} {sid[:28]} {rec['status']} iou={rec['iou']:.2f} masks={rec['n_masks']} calls={rec['llm_calls']} {rec['sec']:.0f}s {rec.get('error','')[:80]}", flush=True)
v = [r["iou"] for r in OUT.values()]; print("SAM3_AGENT_DONE n", len(v), "gIoU %.3f P50 %.2f fail %d calls mean %.1f max %s sec/img %.0f" % (np.mean(v), np.mean(np.array(v) >= .5), sum(r["status"] != "ok" for r in OUT.values()), np.mean([r["llm_calls"] or 0 for r in OUT.values()]), max([r["llm_calls"] or 0 for r in OUT.values()]), np.mean([r["sec"] for r in OUT.values()])))
