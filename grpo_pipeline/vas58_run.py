"""design_tfgrpo.md §58-B2 (사용자 2026-12-02 "B" · 같은 날 밤 일정 조정 2): VASA (Wayne2Wang/VASA 커밋 7310a0b, MIT; 고정 SAM3 커밋 2345a4ad = 우리 sam3_repo 와 같음) + Qwen3.5-27B NF4 — test 예측.
**정답을 읽지 않음** (묶음 = id · image · trps · group 만).
부르기 = 저장소 src/inference.py segment() 와 같은 순서: EXIF 바로 세운 RGB 를 input.png 로 저장 → engine/agent_core.agent_inference (max_generations 20 · max_tokens 10,000 · 그림 축소 2 = demo.py 기본값)
  → 결과 pred_masks 합집합 = mask.png (0/255). 저장소 파일은 한 줄도 안 바꿈 ($P/vasa_repo = 저장소 사본, sys.path 로 불러옴).
segment() 와 다른 것 (예측에 안 닿는 것만, baseline_changes.md):
  SAM3 · VLM 연결을 사진마다 새로 만들지 않고 한 번만 · trace html 안 만듦 · 사진이 끝나면 그림 파일 (png · jpg) 지움 (history.json · sam_out/*.json 은 남김) ·
  VLM 요청 시간 한도 120 s → --timeout (기본 1,200 s; 로컬 vLLM 이라 10,000 토큰 출력이 120 s 를 넘을 수 있음 — 120 s 면 시간 초과가 오류로 끝남).
순서 = s3a_run.py 와 같음 (벤치마크마다 id 정렬 → random.Random(0).shuffle → 앞 --cap 장, ReasonAff → UMD → 3DOI). 여러 프로세스가 같은 순서를 나눠 맡음 (항목 폴더 mkdir = 맡음, meta.json = 끝).
--smoke N = 전체 순서의 앞 N 장 (= ReasonAff 앞 N 장) 만. --reclaim = s3a_run.py 와 같음 (끊긴 항목 폴더 → .orphan_<시각>; 한 잡에서 한 번, --dry 와 함께 부름).
--count = 끝난 수만 찍고 끝 (모델 안 불러옴). --smoke 와 함께면 스모크 판정 (결과 전 고정: N 장 모두 끝 · 실패 (status ≠ ok) ≤ 10 %) 을 찍고 통과면 --go_file 에 씀. IoU 는 안 봄.
출력 $P/a4test/vas/<벤치>/<id>/{mask.png (빈 마스크면 안 만듦), meta.json, work/trace/history.json, work/trace/sam_out/*.json}, 실패 = FAILED.txt (채점 때 빈 마스크).
--mock = 가짜 SAM3 (상자 마스크 2 개) — 로컬 가짜 시험 전용 (VLM 은 가짜 서버를 --server 로)."""
import time; T_PROC = time.time()
import json, os, sys, random, argparse, traceback, glob, collections
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); ap = argparse.ArgumentParser()
ap.add_argument("--root", default=f"{P}/a4test/vas"); ap.add_argument("--vasa", default=f"{P}/vasa_repo"); ap.add_argument("--server", default=""); ap.add_argument("--model", default="gpt-qwen3.5-27b")
ap.add_argument("--deadline", type=float, default=0); ap.add_argument("--worker", default="w"); ap.add_argument("--cap", type=int, default=0); ap.add_argument("--smoke", type=int, default=0)
ap.add_argument("--reclaim", action="store_true"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--count", action="store_true"); ap.add_argument("--go_file", default=""); ap.add_argument("--mock", action="store_true")
ap.add_argument("--max_rounds", type=int, default=20); ap.add_argument("--max_tokens", type=int, default=10000); ap.add_argument("--downscale", type=int, default=2); ap.add_argument("--timeout", type=float, default=1200.0)
ap.add_argument("--keep_images", action="store_true"); a = ap.parse_args()
BUN = {"tfz3ra": "testra", "tfz4umd": "testumd", "tfz2": "test3doi"}; ORDER_B = ["tfz3ra", "tfz4umd", "tfz2"]
def order():  # s3a_run.py order() 와 같음 (번갈아 없음)
    L = {}
    for B in ORDER_B:
        S = json.load(open(f"{P}/test_pools/bundles/{BUN[B]}.json")); assert all(set(s) <= {"id", "image", "trps", "group"} for s in S), "정답 칸이 있는 묶음"
        ids = sorted(s["id"] for s in S); random.Random(0).shuffle(ids); M = {s["id"]: s for s in S}; L[B] = [M[i] for i in (ids[:a.cap] if a.cap > 0 else ids)]
    return [(B, s) for B in ORDER_B for s in L[B]]
OD = order()
if a.smoke > 0: OD = OD[:a.smoke]
if a.count:
    for B in ORDER_B:
        ids = [s["id"] for b, s in OD if b == B]; print("VAS_COUNT", B, sum(os.path.exists(f"{a.root}/{B}/{i}/meta.json") for i in ids), len(ids), flush=True)
    if a.smoke > 0:
        MT = [json.load(open(f"{a.root}/{B}/{s['id']}/meta.json")) for B, s in OD if os.path.exists(f"{a.root}/{B}/{s['id']}/meta.json")]; n = len(MT); fail = sum(m["status"] != "ok" for m in MT)
        sec = sorted(m["sec"] for m in MT); mean = lambda k: round(sum(m.get(k) or 0 for m in MT) / max(1, n), 1)
        G = dict(n=n, want=a.smoke, fail=fail, fail_rate=round(fail / max(1, n), 3), status=dict(collections.Counter(m["status"] for m in MT)), termination=dict(collections.Counter(str(m.get("termination")) for m in MT)),
                 sec_mean=mean("sec"), sec_median=sec[n // 2] if n else None, sec_max=sec[-1] if n else None, llm_calls_mean=mean("llm_calls"), llm_sec_mean=mean("llm_sec"), sam_sec_mean=mean("sam_sec"),
                 completion_tokens_mean=mean("completion_tokens"), max_completion=max([m.get("max_completion") or 0 for m in MT] or [0]))
        G["go"] = n == a.smoke and G["fail_rate"] <= .10
        print("VAS58_SMOKE_" + ("GO" if G["go"] else "NOGO"), json.dumps(G, ensure_ascii=False), flush=True)
        if G["go"] and a.go_file: open(a.go_file, "w").write(json.dumps(G))
    sys.exit(0)
if a.reclaim:  # s3a_run.py 와 같음: 앞 잡이 항목 도중 끊겼으면 폴더만 남음 → 옮겨 두고 (지우지 않음) 다시 맡음
    for B, s in OD:
        d = f"{a.root}/{B}/{s['id']}"
        if os.path.isdir(d) and not os.path.exists(f"{d}/meta.json"): os.rename(d, f"{d}.orphan_{int(time.time())}"); print("VAS_RECLAIM", B, s["id"], flush=True)
print("VAS 순서", len(OD), {B: sum(b == B for b, _ in OD) for B in ORDER_B}, "앞 4", [(b, s["id"]) for b, s in OD[:4]], flush=True)
if a.dry: sys.exit(0)
assert a.server and a.deadline > 0, "--server · --deadline 필요"
sys.path.insert(0, a.vasa)
import numpy as np, torch
from PIL import Image, ImageOps
from pycocotools import mask as mask_utils
from openai import OpenAI
from src.engine.agent_core import agent_inference
from src.segmenter import SAM3Segmenter
from src.vlm import VLMClient
if a.mock:  # 로컬 가짜 시험: SAM3Segmenter.__call__ (저장소 코드) 는 그대로 돌고 processor 만 가짜
    class _FakeProc:
        def set_image(self, image): return dict(W=image.size[0], H=image.size[1])
        def set_text_prompt(self, state, prompt):
            H, W = state["H"], state["W"]
            if "nothing" in prompt: return dict(masks=torch.zeros(0, 1, H, W), boxes=torch.zeros(0, 4), scores=torch.zeros(0))
            m = torch.zeros(2, 1, H, W); m[0, 0, H // 4:H // 2, W // 4:W // 2] = 1; m[1, 0, H // 2:, W // 2:] = 1
            return dict(masks=m, boxes=torch.tensor([[W / 4, H / 4, W / 2, H / 2], [W / 2, H / 2, W - 1.0, H - 1.0]]), scores=torch.tensor([.9, .8]))
    class _MockSeg(SAM3Segmenter):
        def __init__(self): self.processor = _FakeProc(); self.device = "cpu"; self.model = None
    sam = _MockSeg()
else:
    sam = SAM3Segmenter(checkpoint=f"{P}/models/sam3/sam3.pt", device="cuda")  # segment() 와 같은 부르기 (load_from_HF=False, bpe = sam3 패키지 기본)
client = VLMClient(base_url=a.server, model=a.model, api_key="EMPTY", downscale=a.downscale)  # reasoning_effort = None (모델 이름에 glm 없음, 저장소 규칙)
client.client = OpenAI(base_url=a.server, api_key="EMPTY", max_retries=2, timeout=a.timeout)  # 저장소: timeout=120 — 여기만 바꿈
TM = {}
def timed(fn, k):
    def w(*args, **kw):
        t = time.time()
        try: return fn(*args, **kw)
        finally: TM[f"{k}_sec"] = TM.get(f"{k}_sec", 0.0) + time.time() - t; TM[f"{k}_n"] = TM.get(f"{k}_n", 0) + 1
    return w
send = timed(client, "llm"); call_sam = timed(sam, "sam"); quiet = lambda *x, **k: None
print("VAS 적재", round(time.time() - T_PROC, 1), "s", flush=True)
n = 0
for B, s in OD:
    if time.time() > a.deadline: print("VAS_DEADLINE", a.worker, n, flush=True); break
    d = f"{a.root}/{B}/{s['id']}"; os.makedirs(f"{a.root}/{B}", exist_ok=True)
    try: os.mkdir(d)
    except FileExistsError: continue
    TM.clear(); c0, u0, t0 = client.calls, len(client.usage), time.time(); work = f"{d}/work"
    rec = dict(id=s["id"], bench=B, worker=a.worker, status="ok", n_masks=0, termination=None)
    try:
        os.makedirs(work)
        with Image.open(s["image"]) as im: rec["raw_wh"] = list(im.size); normalized = ImageOps.exif_transpose(im).convert("RGB")
        npth = f"{work}/input.png"; normalized.save(npth)
        _, history, result, _ = agent_inference(npth, s["trps"], send, call_sam, max_generations=a.max_rounds, max_tokens=a.max_tokens, output_dir=f"{work}/trace", print_func=quiet)
        h, w = result["orig_img_h"], result["orig_img_w"]; merged = np.zeros((h, w), dtype=np.uint8)
        for counts in result["pred_masks"]: merged |= mask_utils.decode({"size": [h, w], "counts": counts}).reshape(h, w).astype(np.uint8)
        rec.update(termination=result["termination"], n_masks=len(result["pred_masks"]), wh=[w, h], pred_area=int(merged.sum()))
        json.dump(history, open(f"{work}/trace/history.json", "w"), ensure_ascii=False)
        if merged.any(): Image.fromarray(merged * 255).save(f"{d}/mask.png")
        else: rec["status"] = "no_mask"
    except Exception as e:
        rec["status"] = "error"; rec["error"] = repr(e)[:300]; open(f"{d}/FAILED.txt", "w").write(traceback.format_exc()[-3000:])
    U = client.usage[u0:]
    rec.update(llm_calls=client.calls - c0, prompt_tokens=sum(u.get("prompt_tokens") or 0 for u in U), completion_tokens=sum(u.get("completion_tokens") or 0 for u in U),
               max_completion=max([u.get("completion_tokens") or 0 for u in U] or [0]), sec=round(time.time() - t0, 1), llm_sec=round(TM.get("llm_sec", 0.0), 1), sam_sec=round(TM.get("sam_sec", 0.0), 1), sam_n=TM.get("sam_n", 0), t_end=time.time())
    if not a.keep_images:
        for f in glob.glob(f"{work}/**/*.png", recursive=True) + glob.glob(f"{work}/**/*.jpg", recursive=True): os.remove(f)
    json.dump(rec, open(f"{d}/meta.json", "w"), ensure_ascii=False); n += 1
    print(f"VAS {a.worker} {n} {B} {s['id'][:30]} {rec['status']} {rec['termination']} masks={rec['n_masks']} calls={rec['llm_calls']} {rec['sec']:.0f}s", flush=True)
print("VAS_WORKER_END", a.worker, n, time.strftime("%T"), flush=True)
