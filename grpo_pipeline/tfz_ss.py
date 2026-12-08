"""design_tfgrpo.md §28.A L4 K2 — 물체 상자 → Semantic-SAM 6 수준 (env semsam, cwd $P/ipe). 정답 미사용. 3DOI 미사용.
모델 · run() · 후처리는 axes_ss.py 그대로 (SSbox 와 같은 방식, 상자만 v1 이름 마스크 대신 덤프 물체 인스턴스 합의 외접 상자).
python grpo_pipeline/tfz_ss.py → out/tfz/pieces_ss/<id>.npz"""
import json, os, sys, glob, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
EV = os.path.abspath("."); sys.path.insert(0, f"{EV}/grpo_pipeline"); import comb_lib as L, axes_xe; REPO, CK = axes_xe.SEMSAM_REPO, axes_xe.SEMSAM_CKPT
TAG = os.environ.get("TFZ_TAG", "tfz"); BN = {"tfz": "ragnet", "tfz3umd": "umd", "tfz3ra": "ra", "tfz4umd": "umd4"}.get(TAG, "ragnet2")  # §30.19-5: tfz3umd · tfz3ra = UMD · ReasonAff 설계 묶음 (tfz_ds.DSET 와 같음); tfz · tfz2 는 예전 그대로  # §30.9: TFZ_TAG=tfz2 → 새 묶음 (ragnet2_*), 기본 = 어제 묶음
P = os.environ["AFF_ROOT"]; O = f"{P}/out/{TAG}/pieces_ss"; BO = f"{P}/out/bench/{TAG}ragnet"; os.makedirs(O, exist_ok=True)
B = json.load(open(f"{P}/test_pools/bundles/{TAG}.json")) if TAG.startswith("test") else json.load(open(f"{P}/out/tfx/bundles/{BN}_exp.json")) + json.load(open(f"{P}/out/tfx/bundles/{BN}_val.json"))  # 2026-11-26 §32: test 풀 = 정답 없는 묶음 (그 밖의 태그는 예전과 같음)
os.chdir(REPO); sys.path.insert(0, REPO)
from semantic_sam import build_semantic_sam
model = build_semantic_sam("L", CK)
pk = lambda ms: np.packbits(np.asarray(ms, bool).reshape(-1, *np.asarray(ms).shape[-2:]), axis=-1)
def iou(a, b): u = np.logical_or(a, b).sum(); return np.logical_and(a, b).sum() / u if u else 0.
@torch.no_grad()
def run(t, prompt, pb, H, W):  # axes_ss.run 그대로
    h, w = t.shape[1:]; d = {"image": t, "height": h, "width": w, "targets": [dict(points=torch.tensor([prompt], dtype=torch.float).cuda(), pb=torch.tensor([float(pb)]).cuda())]}
    ms, io = model.model.evaluate_demo([d]); io = io[0, 0].float()
    ms = F.interpolate(ms[None, :, :h, :w].float(), size=(H, W), mode="bilinear", align_corners=False)[0] > 0
    ms = ms.cpu().numpy(); io = io.cpu().numpy(); keep = []
    for i in np.argsort(-io):
        if io[i] < .5 and keep: continue
        if any(iou(ms[i], ms[j]) > .95 for j in keep): continue
        keep.append(i)
    return ms[keep], io[keep]
t0 = time.time(); n = 0
for s in B:
    f = f"{O}/{s['id']}.npz"; dp = f"{BO}/dump/{s['id']}.npz"
    if os.path.exists(f) or not os.path.exists(dp): continue
    z = np.load(dp); H, W, cm, cs, ua, Om, n7 = L.base(z); d = dict(shape=np.array([H, W]))
    if Om.any():
        im = Image.open(s["image"]).convert("RGB").resize((W, H)); sc = 640 / min(H, W); im6 = im.resize((round(W * sc), round(H * sc)), Image.BICUBIC)
        t = torch.from_numpy(np.asarray(im6).copy()).permute(2, 0, 1).cuda()
        ys, xs = np.nonzero(Om); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        ms, io = run(t, [(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H], 1, H, W); d["SSobj"], d["SSobj_s"] = pk(ms), io
    np.savez_compressed(f, **d); n += 1; torch.cuda.empty_cache()
    if n % 50 == 1: print(f"ss {n} {(time.time() - t0) / n:.2f}s/장 {len(d.get('SSobj_s', []))}", flush=True)
print("TFZ_SS_DONE", n, f"{time.time() - t0:.0f}s")
