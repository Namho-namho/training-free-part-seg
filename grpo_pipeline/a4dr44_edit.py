"""design_tfgrpo.md §44.1 (사용자 2026-11-30 "최종 보고서용 보강" 1): A4 Dreamer 편집 단계만 따로 — 편집 모델만 GPU 에 (컴포넌트 단위 오프로드).
공식 agent.py dreamer() 와 같은 입력: image=[원본 RGB], prompt=dreamer.txt 글, generator=torch.manual_seed(0), true_cfg_scale=4.0, negative_prompt=" ",
  num_inference_steps=30, guidance_scale=1.0, num_images_per_prompt=1 (해상도 = 파이프라인 기본). 모델 = Qwen/Qwen-Image-Edit-2509 bf16 (공식 from_pretrained 와 같음,
  바꾼 것은 device_map="balanced" 대신 enable_model_cpu_offload() 하나 — 컴포넌트 (글 인코더 · 변환기 · VAE) 를 차례로 GPU 로).
입력 목록 (--items JSON: [{name, image, text}]) 차례로, 장마다 시간 · 최대 GPU 메모리 (torch allocated · reserved) · 저장 (--out/<name>/edited_image.png).
--ref <폴더> 가 있고 <ref>/<name>/edited_image.png 가 있으면 화소 차 (같은 화소 비율 · 절댓값 차 평균 · 최대 · PSNR).
GPU 메모리가 모자라면 (torch.cuda.OutOfMemoryError) 그 메시지 · 컴포넌트별 무게 크기를 적고 멈춤 (DREAM44_OOM). 마감 --deadline (epoch 초) 넘으면 다음 장 안 함.
출력 = DREAM44_* 줄 + --json 파일."""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--items", required=True); ap.add_argument("--out", required=True); ap.add_argument("--json", required=True)
ap.add_argument("--ref", default=""); ap.add_argument("--deadline", type=float, default=0); ap.add_argument("--stub", action="store_true")
a = ap.parse_args()
import numpy as np
from PIL import Image
R = dict(items=[], gpu=None, load_sec=None, comp_gb={}, oom=None, mode="model_cpu_offload")
def dump(): json.dump(R, open(a.json, "w"), ensure_ascii=False, indent=1)
def pixdiff(p, q):
    x = np.asarray(Image.open(p).convert("RGB")).astype(np.int16); y = np.asarray(Image.open(q).convert("RGB")).astype(np.int16)
    if x.shape != y.shape: return dict(same_shape=False, shape_new=list(x.shape), shape_ref=list(y.shape))
    d = np.abs(x - y); mse = float((d.astype(np.float64) ** 2).mean())
    return dict(same_shape=True, shape=list(x.shape), same_pixel_frac=round(float((d.max(axis=2) == 0).mean()), 6), mean_abs=round(float(d.mean()), 4),
                max_abs=int(d.max()), psnr=(round(10 * np.log10(255 ** 2 / mse), 2) if mse > 0 else None))
items = json.load(open(a.items))
if a.stub:  # 로컬 가짜 시험: 모델 대신 원본을 그대로 저장
    import types
    torch = None
    class _P:
        def __call__(self, **k): return types.SimpleNamespace(images=[k["image"][0]])
    T0 = time.time(); pipe = _P(); R["load_sec"] = round(time.time() - T0, 1); R["gpu"] = "stub"
else:
    import torch
    from diffusers import QwenImageEditPlusPipeline
    R["gpu"] = torch.cuda.get_device_name(0); R["gpu_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    T0 = time.time(); pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2509", torch_dtype=torch.bfloat16); R["load_sec"] = round(time.time() - T0, 1)
    for nm in ("transformer", "text_encoder", "vae"):
        m = getattr(pipe, nm, None)
        if m is not None: R["comp_gb"][nm] = round(sum(p.numel() * p.element_size() for p in m.parameters()) / 1e9, 2)
    T1 = time.time(); pipe.enable_model_cpu_offload(); R["offload_setup_sec"] = round(time.time() - T1, 1)
    pipe.set_progress_bar_config(disable=True)
print("DREAM44_LOAD", json.dumps(dict(gpu=R["gpu"], load_sec=R["load_sec"], comp_gb=R["comp_gb"]), ensure_ascii=False), flush=True); dump()
for it in items:
    if a.deadline and time.time() > a.deadline: print(f"DREAM44_DEADLINE {it['name']} 앞에서 멈춤", flush=True); break
    od = os.path.join(a.out, it["name"]); os.makedirs(od, exist_ok=True); op = os.path.join(od, "edited_image.png")
    img = Image.open(it["image"]).convert("RGB")  # threedoi_reader.__getitem__ 와 같음
    if torch is not None: torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t = time.time()
    try:
        out = pipe(image=[img], prompt=it["text"], generator=(torch.manual_seed(0) if torch is not None else None), true_cfg_scale=4.0,
                   negative_prompt=" ", num_inference_steps=30, guidance_scale=1.0, num_images_per_prompt=1)
    except Exception as e:  # OOM 이면 적고 멈춤
        oom = torch is not None and isinstance(e, torch.cuda.OutOfMemoryError)
        R["oom" if oom else "error"] = dict(name=it["name"], type=type(e).__name__, msg=str(e)[:800],
                                            peak_alloc_gb=(round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch is not None else None)); dump()
        print(("DREAM44_OOM " if oom else "DREAM44_ERROR ") + json.dumps(R.get("oom") or R.get("error"), ensure_ascii=False), flush=True); sys.exit(3 if oom else 4)
    if torch is not None: torch.cuda.synchronize()
    sec = time.time() - t; out.images[0].save(op)
    row = dict(name=it["name"], sec=round(sec, 1), size=list(out.images[0].size), text_chars=len(it["text"]))
    if torch is not None: row.update(peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2))
    rp = os.path.join(a.ref, it["name"], "edited_image.png") if a.ref else ""
    if rp and os.path.exists(rp): row["vs_ref"] = pixdiff(op, rp)
    R["items"].append(row); dump(); print("DREAM44_ITEM " + json.dumps(row, ensure_ascii=False), flush=True)
S = [r["sec"] for r in R["items"]]
R["summary"] = dict(n=len(S), sec_mean=round(float(np.mean(S)), 1) if S else None, sec_median=round(float(np.median(S)), 1) if S else None,
                    peak_alloc_gb_max=max([r.get("peak_alloc_gb", 0) for r in R["items"]], default=None))
dump(); print("DREAM44_SUMMARY " + json.dumps(R["summary"], ensure_ascii=False), flush=True)
