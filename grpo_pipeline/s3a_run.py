"""design_tfgrpo.md §49-A 본 실행 (사용자 2026-11-30 밤 미리 승인: 스모크 통과 시 바로): SAM3 Agent (공식 sam3/agent, s3q_run.py 와 같은 부르기) + Qwen3.5-27B — test 예측. **정답을 읽지 않음** (묶음 = id · image · trps · group 만).
순서 (결과 보기 전 고정): 벤치마크마다 id 정렬 → random.Random(0).shuffle. 2026-12-01 00:4x 사용자 (§55-2, 본 실행 시간이 약 2.5 h 로 줄어서): 번갈아 돌리지 않고
ReasonAff 600 장을 Random(0) 순서로 끝까지 먼저 → UMD → 3DOI (마감까지 된 것 = 벤치마크마다 Random(0) 순서의 앞부분, 채점 그대로). 예전 25 개씩 번갈아 = --interleave.
여러 잡 (A5000 ×2 · A6000) 이 같은 순서를 나눠 맡음: 항목 폴더 mkdir = 맡음, meta.json = 끝. 마감 시각 (--deadline, epoch) 이 지나면 새 항목을 맡지 않음.
출력 $P/a4test/s3a/<벤치>/<id>/{mask.png (pred_masks 합집합, 0/255; 마스크 없음 → 만들지 않음), meta.json}, 실패 = FAILED.txt (채점 때 빈 마스크)."""
import time; T_PROC = time.time()
import json, os, sys, random, argparse, traceback, numpy as np, cv2, torch
from functools import partial
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); ap = argparse.ArgumentParser(); ap.add_argument("--root", default=f"{P}/a4test/s3a"); ap.add_argument("--server", required=True); ap.add_argument("--model", default="gpt-qwen3.5-27b")
ap.add_argument("--deadline", type=float, required=True); ap.add_argument("--worker", default="w"); ap.add_argument("--chunk", type=int, default=25); ap.add_argument("--dry", action="store_true"); ap.add_argument("--interleave", action="store_true")
ap.add_argument("--cap", type=int, default=0); ap.add_argument("--reclaim", action="store_true"); a = ap.parse_args()  # §58-B3 (2026-12-02): --cap N = 벤치마크마다 Random(0) 순서 앞 N 장만 · --reclaim = 끊긴 항목 (폴더만 있고 meta.json 없음) 을 옮겨 두고 다시 맡음 (한 잡만 돌 때만)
BUN = {"tfz3ra": "testra", "tfz4umd": "testumd", "tfz2": "test3doi"}; ORDER_B = ["tfz3ra", "tfz4umd", "tfz2"]
def order():
    L = {}
    for B in ORDER_B:
        S = json.load(open(f"{P}/test_pools/bundles/{BUN[B]}.json")); assert all(set(s) <= {"id", "image", "trps", "group"} for s in S), "정답 칸이 있는 묶음"
        ids = sorted(s["id"] for s in S); random.Random(0).shuffle(ids); M = {s["id"]: s for s in S}; L[B] = [M[i] for i in (ids[:a.cap] if a.cap > 0 else ids)]
    if not a.interleave: return [(B, s) for B in ORDER_B for s in L[B]]  # §55-2: ReasonAff 전부 → UMD → 3DOI
    out = []; k = 0
    while any(k < len(L[B]) for B in ORDER_B):
        for B in ORDER_B: out += [(B, s) for s in L[B][k:k + a.chunk]]
        k += a.chunk
    return out
OD = order()
if a.reclaim:  # §58-B3: 앞 잡이 항목 도중 끊겼으면 폴더만 남음 → 옮겨 두고 (지우지 않음) 다시 맡음
    for B, s in OD:
        d = f"{a.root}/{B}/{s['id']}"
        if os.path.isdir(d) and not os.path.exists(f"{d}/meta.json"): os.rename(d, f"{d}.orphan_{int(time.time())}"); print("S3A_RECLAIM", B, s["id"], flush=True)
print("S3A 순서", len(OD), {B: sum(b == B for b, _ in OD) for B in ORDER_B}, "앞 6", [(b, s["id"]) for b, s in OD[:6]], flush=True)
if a.dry: sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
torch.autocast("cuda", dtype=torch.bfloat16).__enter__(); torch.inference_mode().__enter__()  # 공식 노트북 5 번 셀 (s3q_run.py 와 같음)
import sam3; from sam3 import build_sam3_image_model; from sam3.model.sam3_image_processor import Sam3Processor
from sam3.agent.client_llm import send_generate_request as sgr; from sam3.agent.client_sam3 import call_sam_service as css; from sam3.agent.inference import run_single_image_inference
bpe = f"{os.path.dirname(sam3.__file__)}/assets/bpe_simple_vocab_16e6.txt.gz"; model = build_sam3_image_model(bpe_path=bpe, checkpoint_path=f"{P}/models/sam3/sam3.pt", load_from_HF=False); processor = Sam3Processor(model, confidence_threshold=0.5)
llm_config = dict(provider="vllm", model=a.model, api_key="DUMMY_API_KEY", name="qwen3_vl_8b_thinking"); send = partial(sgr, server_url=a.server, model=a.model, api_key="DUMMY_API_KEY"); call_sam = partial(css, sam3_processor=processor)
TM = {}
def timed(fn, k):
    def w(*args, **kw):
        t = time.time()
        try: return fn(*args, **kw)
        finally: TM[f"{k}_sec"] = TM.get(f"{k}_sec", 0.0) + time.time() - t; TM[f"{k}_n"] = TM.get(f"{k}_n", 0) + 1
    return w
send = timed(send, "llm"); call_sam = timed(call_sam, "sam")
print("S3A 적재", round(time.time() - T_PROC, 1), "s", flush=True)
def rle_decode_any(m, H, W):  # s3q_run.py 와 같음
    try:
        from pycocotools import mask as mu; r = dict(m)
        if isinstance(r.get("counts"), str): r["counts"] = r["counts"].encode()
        return mu.decode(r).astype(bool)
    except Exception: pass
    from sam3.train.masks_ops import rle_decode; return np.asarray(rle_decode(m)).astype(bool).reshape(H, W)
n = 0
for B, s in OD:
    if time.time() > a.deadline: print("S3A_DEADLINE", a.worker, n, flush=True); break
    d = f"{a.root}/{B}/{s['id']}"; os.makedirs(f"{a.root}/{B}", exist_ok=True)
    try: os.mkdir(d)
    except FileExistsError: continue
    TM.clear(); t0 = time.time(); rec = dict(id=s["id"], bench=B, worker=a.worker, status="ok", n_masks=0, llm_calls=None); od = f"{d}/agent"
    try:
        img = cv2.imread(s["image"]); H, W = img.shape[:2]
        run_single_image_inference(s["image"], s["trps"], llm_config, send, call_sam, output_dir=od, debug=False)
        base = f"{os.path.splitext(os.path.basename(s['image']))[0]}_{s['trps'].replace('/', '_').replace(' ', '_')}_agent_qwen3_vl_8b_thinking"
        pj, hj = f"{od}/{base}_pred.json", f"{od}/{base}_history.json"
        pred = json.load(open(pj)) if os.path.exists(pj) else {}; hist = json.load(open(hj)) if os.path.exists(hj) else []
        rec["llm_calls"] = sum(1 for m in hist if isinstance(m, dict) and m.get("role") == "assistant"); masks = pred.get("pred_masks") or []; rec["n_masks"] = len(masks)
        if masks:
            un = np.zeros((H, W), bool)
            for m in masks:
                mk = rle_decode_any({"size": [pred["orig_img_h"], pred["orig_img_w"]], "counts": m}, H, W) if isinstance(m, str) else (rle_decode_any(m, H, W) if isinstance(m, dict) else np.asarray(m).astype(bool))
                if mk.shape != (H, W): mk = cv2.resize(mk.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                un |= mk
            cv2.imwrite(f"{d}/mask.png", un.astype(np.uint8) * 255)
        else: rec["status"] = "no_mask"
    except Exception as e:
        rec["status"] = "error"; rec["error"] = repr(e)[:300]; open(f"{d}/FAILED.txt", "w").write(traceback.format_exc()[-2000:])
    rec.update(sec=round(time.time() - t0, 1), llm_sec=round(TM.get("llm_sec", 0.0), 1), sam_sec=round(TM.get("sam_sec", 0.0), 1), sam_n=TM.get("sam_n", 0), t_end=time.time())
    json.dump(rec, open(f"{d}/meta.json", "w"), ensure_ascii=False); n += 1
    print(f"S3A {a.worker} {n} {B} {s['id'][:30]} {rec['status']} masks={rec['n_masks']} calls={rec['llm_calls']} {rec['sec']:.0f}s", flush=True)
print("S3A_WORKER_END", a.worker, n, time.strftime("%T"), flush=True)
