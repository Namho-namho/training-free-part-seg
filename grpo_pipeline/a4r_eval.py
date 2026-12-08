"""design_tfgrpo.md §37-3: A4-Agent (Qwen3.5) ReasonAff 개발용 200 셈 — CPU, env ipeval, cwd $P/ipe. 개발용 (설계 묶음 ra_val).
우리 표와 같은 규칙: 정답 = png > 0 (tfz_ds.gt_raw, ReasonAff), IoU = I / (U + 1e-5), 둘 다 비면 1. 예측 > 0, 정답 크기로 맞춤 (최근접). gIoU = 평균, cIoU = ΣI / ΣU.
층 = 우리 표와 같은 tfz3ra photo.json stratum_coarse (hold-type = 잡기 / use-type = 쓰기). 없는 마스크 · FAILED.txt = 출력 실패 (빈 마스크 = IoU 0 으로 셈; 실패를 뺀 값도 같이).
v1 = 같은 행의 우리 v1 IoU (tfz3ra photo.json, 풀 해상도). 우리 방식 (기본 유지 · R1+L 등) 과의 나란히 표는 보고 때 dev_table.json 으로.
출력 폴더 = output/3DOI/<model>/<id> (A4 3DOI 길 규칙, id = ra_<n>).
python grpo_pipeline/a4r_eval.py <model> <tag> [--only-present] → out/a4/evalr_<tag>.json, A4R_EVAL 줄"""
import json, os, sys, collections, numpy as np
from PIL import Image
P = os.environ["AFF_ROOT"]; model, tag = sys.argv[1:3]; only = "--only-present" in sys.argv; root = f"{P}/ext/A4-Agent/output/3DOI/{model}"
VAL = json.load(open(f"{P}/out/tfx/bundles/ra_val.json")); PH = json.load(open(f"{P}/out/tfz3ra/photo.json")); rows = []
def rd(p): a = np.array(Image.open(p)); a = a[..., 0] if a.ndim == 3 else a; return a > 0
for s in VAL:
    d = f"{root}/{s['id']}"
    if only and not os.path.exists(f"{d}/mask.png"): continue
    g = rd(s["gt"])
    if os.path.exists(f"{d}/mask.png"):
        m = rd(f"{d}/mask.png")
        if m.shape != g.shape: m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(g.shape[::-1], Image.NEAREST)) > 0
        st_ = "failed" if os.path.exists(f"{d}/FAILED.txt") else ("empty" if not m.any() else "ok")
    else: m = np.zeros_like(g); st_ = "missing"
    I, U = int((m & g).sum()), int((m | g).sum()); v = 1.0 if U == 0 else I / (U + 1e-5); ph = PH[s["id"]]
    rows.append(dict(id=s["id"], st=ph.get("stratum_coarse"), I=I, U=U, iou=v, v1=ph["v1"], status=st_, gt_empty=not g.any(), trps=s["trps"], part_name=s.get("part_name")))
def met(rs):
    if not rs: return None
    return dict(n=len(rs), gIoU=round(100 * float(np.mean([r["iou"] for r in rs])), 2), cIoU=round(100 * sum(r["I"] for r in rs) / max(1, sum(r["U"] for r in rs)), 2),
                v1_gIoU=round(100 * float(np.mean([r["v1"] for r in rs])), 2), diff_v1=round(float(np.mean([r["iou"] - r["v1"] for r in rs])), 3),
                ge50=sum(r["iou"] >= .5 for r in rs), loss_vs_v1=sum(r["v1"] >= .5 > r["iou"] for r in rs), fix_vs_v1=sum(r["v1"] < .5 <= r["iou"] for r in rs),
                failed=sum(r["status"] in ("failed", "missing") for r in rs), empty_pred=sum(r["status"] == "empty" for r in rs), gt_empty=sum(r["gt_empty"] for r in rs))
OK = [r for r in rows if r["status"] not in ("failed", "missing")]
OUT = dict(tag=tag, model=model, all=met(rows), **{k: met([r for r in rows if r["st"] == k]) for k in ("hold-type", "use-type")}, excl_failed=met(OK), status=dict(collections.Counter(r["status"] for r in rows)))
os.makedirs(f"{P}/out/a4", exist_ok=True); json.dump(dict(OUT, rows=rows), open(f"{P}/out/a4/evalr_{tag}.json", "w"), ensure_ascii=False)
print("A4R_EVAL", json.dumps(OUT, ensure_ascii=False), flush=True)
