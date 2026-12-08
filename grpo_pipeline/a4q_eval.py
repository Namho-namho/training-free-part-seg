"""design_tfgrpo.md §30.18-5 A4-Agent (Thinker = Qwen3.5-27B, 장면 생성 없음) 평가 — 새 RAGNet 확인용 200 (설계 묶음이라 사진을 봐도 됨). CPU, env ipeval, cwd $P/ipe.
a4_eval.py 와 같은 계산: 사진별 IoU = I / (U + 1e-5), 둘 다 비면 1. gIoU = 평균, cIoU = ΣI / ΣU. 정답 > 0 (주), > 127 (참고). 예측 > 0, 정답 크기로 맞춤.
없는 마스크 · FAILED.txt = 출력 실패 (빈 마스크 = IoU 0 으로 셈; 실패를 뺀 값도 같이). 층 = photo.json tool (handle = 부위 층).
v1 = 같은 사진의 우리 기본 후보 IoU (photo.json, 풀 해상도). 좋아짐 / 나빠짐 = A4 − v1 > +0.05 / < −0.05, 손실 = v1 ≥ 0.5 → A4 < 0.5, 고침 = 반대.
--fig: figures/tfz2/a4q_{better,worse}.png — 좋아짐 / 나빠짐 사진에서 층마다 3 장 (seed 0), 칸 = 정답 / v1 / A4.
python grpo_pipeline/a4q_eval.py <model> <tag> [--only-present] [--fig] → out/a4/evalq_<tag>.json, A4Q_EVAL 줄"""
import json, os, sys, random, collections, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "grpo_pipeline"); import viz as V
P = os.environ["AFF_ROOT"]; model, tag = sys.argv[1:3]; only = "--only-present" in sys.argv; root = f"{P}/ext/A4-Agent/output/3DOI/{model}"
VAL = json.load(open(f"{P}/out/tfx/bundles/ragnet2_val.json")); PH = json.load(open(f"{P}/out/tfz2/photo.json")); rows = []
def rd(p, th): a = np.array(Image.open(p)); a = a[..., 0] if a.ndim == 3 else a; return a > th
def iou(m, g): I, U = int((m & g).sum()), int((m | g).sum()); return I, U, (1.0 if U == 0 else I / (U + 1e-5))
for s in VAL:
    d = f"{root}/{s['id']}"
    if only and not os.path.exists(f"{d}/mask.png"): continue
    g0, g127 = rd(s["gt"], 0), rd(s["gt"], 127)
    if os.path.exists(f"{d}/mask.png"):
        m = rd(f"{d}/mask.png", 0)
        if m.shape != g0.shape: m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(g0.shape[::-1], Image.NEAREST)) > 0
        st_ = "failed" if os.path.exists(f"{d}/FAILED.txt") else ("empty" if not m.any() else "ok")
    else: m = np.zeros_like(g0); st_ = "missing"
    I, U, v = iou(m, g0); I2, U2, v2 = iou(m, g127)
    rows.append(dict(id=s["id"], st="part" if PH[s["id"]]["tool"] == "handle" else "whole", I=I, U=U, iou=v, I127=I2, U127=U2, iou127=v2, v1=PH[s["id"]]["v1"], v1_127=PH[s["id"]].get("v1_127"), status=st_, trps=s["trps"]))
def met(rs):
    if not rs: return None
    return dict(n=len(rs), gIoU=round(100 * float(np.mean([r["iou"] for r in rs])), 2), cIoU=round(100 * sum(r["I"] for r in rs) / max(1, sum(r["U"] for r in rs)), 2),
                gIoU127=round(100 * float(np.mean([r["iou127"] for r in rs])), 2), cIoU127=round(100 * sum(r["I127"] for r in rs) / max(1, sum(r["U127"] for r in rs)), 2),
                v1_gIoU=round(100 * float(np.mean([r["v1"] for r in rs])), 2), diff_v1=round(float(np.mean([r["iou"] - r["v1"] for r in rs])), 3),
                better=sum(r["iou"] - r["v1"] > .05 for r in rs), worse=sum(r["iou"] - r["v1"] < -.05 for r in rs), loss=sum(r["v1"] >= .5 > r["iou"] for r in rs), fix=sum(r["v1"] < .5 <= r["iou"] for r in rs),
                failed=sum(r["status"] in ("failed", "missing") for r in rs), empty=sum(r["status"] == "empty" for r in rs))
OK = [r for r in rows if r["status"] not in ("failed", "missing")]
OUT = dict(tag=tag, model=model, all=met(rows), part=met([r for r in rows if r["st"] == "part"]), whole=met([r for r in rows if r["st"] == "whole"]), excl_failed=met(OK), status=dict(collections.Counter(r["status"] for r in rows)))
os.makedirs(f"{P}/out/a4", exist_ok=True); json.dump(dict(OUT, rows=rows), open(f"{P}/out/a4/evalq_{tag}.json", "w"), ensure_ascii=False)
print("A4Q_EVAL", json.dumps(OUT, ensure_ascii=False), flush=True)
if "--fig" in sys.argv:
    try: FT = ImageFont.truetype(os.environ.get("VIZ_FONT", ""), 14)
    except Exception: FT = ImageFont.load_default()
    BI = {s["id"]: s for s in VAL}; os.makedirs("figures/tfz2", exist_ok=True)
    def ov(img, m, col, a=.45):
        x = img.copy(); x[m] = (x[m] * (1 - a) + np.array(col) * a).astype(np.uint8); return x
    def v1mask(sid, H, W):
        z = np.load(f"{P}/out/tfz2/pool/{sid}.npz"); h, w = [int(v) for v in z["shape"]]; k = next((j for j, q in enumerate(PH[sid]["pool"]) if "3" in q["srcs"]), None)
        if k is None or not z["masks"].size: return np.zeros((H, W), bool)
        m = V.unp(z["masks"], h, w)[k]; return m if m.shape == (H, W) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
    for nm, cond in (("better", lambda r: r["iou"] - r["v1"] > .05), ("worse", lambda r: r["iou"] - r["v1"] < -.05)):
        pick = []
        for s_ in ("part", "whole"):
            xs = sorted(r["id"] for r in rows if r["st"] == s_ and cond(r)); random.Random(0).shuffle(xs); pick += xs[:3]
        R_ = {r["id"]: r for r in rows}; sheet = Image.new("RGB", (900, 360 * max(1, len(pick))), "white")
        for n, sid in enumerate(pick):
            s = BI[sid]; img = np.array(Image.open(s["image"]).convert("RGB")); H, W = img.shape[:2]; g = rd(s["gt"], 0); g = g if g.shape == (H, W) else np.array(Image.fromarray(g.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
            a4p = f"{root}/{sid}/mask.png"; a4 = rd(a4p, 0) if os.path.exists(a4p) else np.zeros((H, W), bool); a4 = a4 if a4.shape == (H, W) else np.array(Image.fromarray(a4.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
            r = R_[sid]; pans = [(ov(img, g, (0, 200, 0)), "정답"), (ov(img, v1mask(sid, H, W), (220, 0, 0)), f"v1 {r['v1']:.2f}"), (ov(img, a4, (0, 90, 255)), f"A4 {r['iou']:.2f}")]
            for j, (im_, t) in enumerate(pans):
                im_ = Image.fromarray(im_); sc = 296 / max(im_.size); im_ = im_.resize((max(1, int(im_.width * sc)), max(1, int(im_.height * sc)))); sheet.paste(im_, (300 * j, 360 * n + 44)); ImageDraw.Draw(sheet).text((300 * j + 4, 360 * n + 24), t, fill="black", font=FT)
            ImageDraw.Draw(sheet).text((4, 360 * n + 4), f"{'부위' if r['st'] == 'part' else '물체 전체'} 층 | {s['trps'][:90]}", fill="black", font=FT)
        sheet.save(f"figures/tfz2/a4q_{nm}.png"); print("A4Q_FIG", nm, pick, flush=True)
