"""design_tfgrpo.md §40.1-d Dreamer 스모크 정리 (CPU, env ipeval, cwd $P/ipe). 개발용 (ragnet2_val) 이라 정답을 봐도 됨.
장당 시간 = 출력 폴더 파일 시각 (original_image.png 복사 → mask.png), Dreamer 편집 = dreamer.txt → edited_image.png.
메모리 = $P/logs/a4dream_mem_<잡>.csv (10 s) 의 단계별 최대 (단계 = a4dream_phase_<잡>.txt).
IoU = a4q_eval.py 와 같은 셈 (정답 > 0, 예측 > 0, 정답 크기로 맞춤, 둘 다 비면 1). 비교 = 같은 사진의 Dreamer 없는 A4 (out/a4/evalq_full.json).
그림 figures/tfz2/dream10.png: 칸 = 원본 · Dreamer 그림 · A4+Dreamer 마스크 · A4 (Dreamer 없음) 마스크 · 정답.
python grpo_pipeline/a4dream_sum.py <잡> <모델 이름> <방식> <시작 epoch> → out/a4/dream10_summary.json, DREAM_SUMMARY 줄"""
import json, os, sys, glob, numpy as np
from PIL import Image, ImageDraw
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); J, M, MODE, T00 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
OD = os.environ.get("A4D_OUT", f"{P}/ext/A4-Agent/output/3DOI/{M}"); OD0 = os.environ.get("A4D_OUT0", f"{P}/ext/A4-Agent/output/3DOI/gpt-qwen3.5-27b")
VAL = {s["id"]: s for s in json.load(open(f"{P}/out/tfx/bundles/ragnet2_val.json"))}
try: E0 = {r["id"]: r for r in json.load(open(f"{P}/out/a4/evalq_full.json"))["rows"]}
except Exception: E0 = {}
def rd(p, th=0): a = np.array(Image.open(p)); a = a[..., 0] if a.ndim == 3 else a; return a > th
def iou(m, g):
    if m.shape != g.shape: m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(g.shape[::-1], Image.NEAREST)) > 0
    I, U = int((m & g).sum()), int((m | g).sum()); return 1.0 if U == 0 else I / (U + 1e-5)
mt = lambda p: os.path.getmtime(p) if os.path.exists(p) else None
rows = []
for d in sorted(glob.glob(f"{OD}/*/")):
    i = os.path.basename(d.rstrip("/")); f = lambda n: os.path.join(d, n)
    t0, td, te, tm = mt(f("original_image.png")), mt(f("dreamer.txt")), mt(f("edited_image.png")), mt(f("mask.png"))
    r = dict(id=i, failed=os.path.exists(f("FAILED.txt")), has_edit=te is not None, has_mask=tm is not None,
             sec_total=round(tm - t0, 1) if (t0 and tm) else None, sec_edit=round(te - td, 1) if (td and te) else None, sec_dreamer_prompt=round(td - t0, 1) if (t0 and td) else None)
    if os.path.exists(f("dreamer.txt")): r["dreamer_prompt"] = open(f("dreamer.txt"), errors="ignore").read()[:400]
    g = f("grounding_agent_output.json")
    if os.path.exists(g):
        try: o = json.load(open(g)); r["object_part"] = o.get("object_part"); r["object_name"] = o.get("object_name")
        except Exception as e: r["out_json_error"] = str(e)[:100]
    if te: r["edit_size"] = Image.open(f("edited_image.png")).size
    if tm and i in VAL:
        G = rd(VAL[i]["gt"]); r["iou_dream"] = round(iou(rd(f("mask.png")), G), 4)
        r["iou_nodream"] = round(E0[i]["iou"], 4) if i in E0 else None; r["trps"] = VAL[i]["trps"]
    rows.append(r)
ph = []
try: ph = [(l.split()[0], int(l.split()[1])) for l in open(f"{P}/logs/a4dream_phase_{J}.txt") if l.strip()]
except Exception: pass
mem = []
try:
    for l in open(f"{P}/logs/a4dream_mem_{J}.csv"):
        x = l.strip().split(",")
        if len(x) >= 4 and all(v.strip().lstrip("-").isdigit() for v in x[:4]): mem.append([int(v) for v in x[:4]])
except Exception: pass
peak = {}
for k, (name, t) in enumerate(ph):
    t1 = ph[k + 1][1] if k + 1 < len(ph) else 10 ** 12; ms = [m for m in mem if t <= m[0] < t1]
    if ms: peak[name] = dict(sec=(t1 - t) if t1 < 10 ** 12 else None, gpu_mib_max=max(m[1] for m in ms), gpu_util_max=max(m[2] for m in ms), rss_mib_max=max(m[3] for m in ms))
done = [r for r in rows if r["has_mask"] and not r["failed"]]
pair = [r for r in done if r.get("iou_dream") is not None and r.get("iou_nodream") is not None]
S = dict(job=J, mode=MODE, total_sec=int(max(m[0] for m in mem) - T00) if mem else None, n_dirs=len(rows), n_mask_ok=len(done), n_failed=sum(r["failed"] for r in rows), n_edit=sum(r["has_edit"] for r in rows),
         sec_total_mean=round(float(np.mean([r["sec_total"] for r in done if r["sec_total"]])), 1) if any(r["sec_total"] for r in done) else None,
         sec_edit_mean=round(float(np.mean([r["sec_edit"] for r in rows if r["sec_edit"]])), 1) if any(r["sec_edit"] for r in rows) else None,
         phases=peak, n_pair=len(pair), iou_dream_mean=round(float(np.mean([r["iou_dream"] for r in pair])), 4) if pair else None,
         iou_nodream_mean=round(float(np.mean([r["iou_nodream"] for r in pair])), 4) if pair else None,
         object_part_empty=sum(not (r.get("object_part") or "").strip() for r in done))
os.makedirs(f"{P}/out/a4", exist_ok=True); json.dump(dict(S, rows=rows), open(f"{P}/out/a4/dream10_summary.json", "w"), ensure_ascii=False, indent=1)
print("DREAM_SUMMARY", json.dumps(S, ensure_ascii=False), flush=True)
# ---------- 그림 ----------
try:
    W = 220; C = ["original", "Dreamer image", "A4+Dreamer mask", "A4 (no Dreamer) mask", "GT"]
    def th(im): im = im.convert("RGB"); return im.resize((W, max(1, int(im.size[1] * W / im.size[0]))))
    def ov(img, m, col):
        a = np.array(img.convert("RGB")).astype(float)
        if m.shape != a.shape[:2]: m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((a.shape[1], a.shape[0]), Image.NEAREST)) > 0
        a[m] = a[m] * .45 + np.array(col) * .55; return Image.fromarray(a.astype(np.uint8))
    rs = [r for r in rows if r["has_edit"] or r["has_mask"]][:10]
    if rs:
        cells = []
        for r in rs:
            d = f"{OD}/{r['id']}"; im = Image.open(f"{d}/original_image.png")
            ed = Image.open(f"{d}/edited_image.png") if r["has_edit"] else Image.new("RGB", im.size, (60, 60, 60))
            m1 = ov(im, rd(f"{d}/mask.png"), (255, 0, 0)) if r["has_mask"] else Image.new("RGB", im.size, (60, 60, 60))
            m0 = ov(im, rd(f"{OD0}/{r['id']}/mask.png"), (0, 120, 255)) if os.path.exists(f"{OD0}/{r['id']}/mask.png") else Image.new("RGB", im.size, (60, 60, 60))
            gt = ov(im, rd(VAL[r["id"]]["gt"]), (0, 200, 0)) if r["id"] in VAL else Image.new("RGB", im.size, (60, 60, 60))
            cells.append([th(x) for x in (im, ed, m1, m0, gt)])
        H = [max(c.size[1] for c in row) + 34 for row in cells]; canvas = Image.new("RGB", (W * 5, 22 + sum(H)), "white"); dr = ImageDraw.Draw(canvas)
        for k, c in enumerate(C): dr.text((k * W + 4, 4), c, fill="black")
        y = 22
        for r, row in zip(rs, cells):
            for k, c in enumerate(row): canvas.paste(c, (k * W, y))
            dr.text((4, y + max(c.size[1] for c in row) + 2), f"{r['id']} | dream {r.get('iou_dream')} | no-dream {r.get('iou_nodream')} | {r.get('trps', '')[:60]}", fill="black"); y += H[rs.index(r)]
        os.makedirs("figures/tfz2", exist_ok=True); canvas.save("figures/tfz2/dream10.png"); print("DREAM_FIG figures/tfz2/dream10.png", len(rs), flush=True)
except Exception as e: print("DREAM_FIG 실패", repr(e)[:300], flush=True)
