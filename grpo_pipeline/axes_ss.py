"""why2.md §8.43 축 ④ 재비교: Semantic-SAM (로컬 3070, env semsam, 정답 미사용, test 미사용).
대상: out/axes/sets.json 고정 254장 ∪ IP dev+풀 1,315. 점 = Qwen 점(out/ns/rows.json), 상자 = (3) 합치기 마스크의 외접 사각형.
SS-pt  = 점 → 6 수준
SS-box = (3) 상자 → 6 수준
후처리 = 공식 데모와 같음: 예측 IoU < 0.5 버림(전부면 1등만), 서로 IoU > 0.95 는 하나로.
출력: out/axes/ss/<key>.npz (SSpt, SSpt_s, SSbox, SSbox_s, shape)"""
import json, os, sys, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
EV = os.path.abspath(".")
sys.path.insert(0, f"{EV}/grpo_pipeline"); import comb_lib as L, axes_xe; REPO, CK = axes_xe.SEMSAM_REPO, axes_xe.SEMSAM_CKPT
O = os.path.abspath(f"{axes_xe.OUT}/ss"); os.makedirs(O, exist_ok=True)
if axes_xe.XE: IT, R = {}, {}  # 저장소 판: XE 실행에서는 옛 InstructPart 목록을 읽지 않음 (바로 아래 줄에서 IT · R 을 XE 목록으로 바꾸므로 결과 같음)
else: S = json.load(open("out/axes/sets.json")); IT = dict(S["items"]); R = {f"{r['ds']}__{r['id']}": r for r in json.load(open("out/ns/rows.json"))}
for x in ([] if axes_xe.XE else json.load(open("out/sel/items.json"))):  # 저장소 판: XE 실행에서는 안 읽음
    if x["ds"] == "InstructPart" and x["key"] not in IT: IT[x["key"]] = dict(key=x["key"], ds="InstructPart", id=x["id"], img=R[x["key"]]["img"], npz=f"out/masks_dump/{x['id']}.npz")
if axes_xe.XE: IT = axes_xe.items(); R.update(axes_xe.rows())
IT = axes_xe.subset(IT)
IT = {k: dict(v, img=os.path.abspath(v["img"]), npz=os.path.abspath(v["npz"])) for k, v in IT.items()}
os.chdir(REPO); sys.path.insert(0, REPO)
from semantic_sam import build_semantic_sam
model = build_semantic_sam("L", CK)
pk = lambda ms: np.packbits(np.asarray(ms, bool).reshape(-1, *np.asarray(ms).shape[-2:]), axis=-1)
def iou(a, b): u = np.logical_or(a, b).sum(); return np.logical_and(a, b).sum() / u if u else 0.
@torch.no_grad()
def run(t, prompt, pb, H, W):
    """prompt = 정규화 [cx, cy, w, h]. 반환: 데모 후처리를 거친 마스크(원 크기)·예측 IoU"""
    h, w = t.shape[1:]; d = {"image": t, "height": h, "width": w, "targets": [dict(points=torch.tensor([prompt], dtype=torch.float).cuda(), pb=torch.tensor([float(pb)]).cuda())]}
    ms, io = model.model.evaluate_demo([d]); io = io[0, 0].float()
    ms = F.interpolate(ms[None, :, :h, :w].float(), size=(H, W), mode="bilinear", align_corners=False)[0] > 0
    ms = ms.cpu().numpy(); io = io.cpu().numpy(); keep = []
    for i in np.argsort(-io):
        if io[i] < .5 and keep: continue
        if any(iou(ms[i], ms[j]) > .95 for j in keep): continue
        keep.append(i)
    return ms[keep], io[keep]
keys = sorted(IT); t0 = time.time(); done = 0
for i, k in enumerate(keys):
    f = f"{O}/{k}.npz"
    if os.path.exists(f): continue
    x = IT[k]; z = np.load(x["npz"]); H, W, cm, cs, ua, Om, n7 = L.base(z); pt = R[k]["point"]
    im = Image.open(x["img"]).convert("RGB").resize((W, H)); s = 640 / min(H, W); im6 = im.resize((round(W * s), round(H * s)), Image.BICUBIC)
    t = torch.from_numpy(np.asarray(im6).copy()).permute(2, 0, 1).cuda(); d = dict(shape=np.array([H, W]))
    if pt is not None:
        ms, io = run(t, [pt[0] / W, pt[1] / H, .005, .005], 0, H, W); d["SSpt"], d["SSpt_s"] = pk(ms), io
    if ua.any() and not axes_xe.XE:
        ys, xs = np.nonzero(ua); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        ms, io = run(t, [(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H], 1, H, W); d["SSbox"], d["SSbox_s"] = pk(ms), io
    np.savez_compressed(f, **d); done += 1; torch.cuda.empty_cache()
    if done % 50 == 1: print(f"{i + 1}/{len(keys)} {(time.time() - t0) / done:.2f}s/장 {k} pt={len(d.get('SSpt_s', []))} box={len(d.get('SSbox_s', []))}", flush=True)
print("AXES_SS_DONE", len(keys), round(time.time() - t0))
