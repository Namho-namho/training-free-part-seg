"""A4-Agent 재현 (§30.4-1) 평가 — 용도는 원문 숫자와의 비교 (평가 코드 검증) 뿐. 3DOI test 실패 사례를 방법 설계 · 수정에 쓰지 않는다 (사용자 2026-11-24). 차이 원인 확인도 사진 수 · 빈 정답 · IoU 계산 같은 평가 규약 쪽에서만.
 우리 RAGNet 평가 규칙 (gIoU = I / (U + 1e-5) 평균, 둘 다 비면 1, cIoU = ΣI / ΣU). 정답 = 우리 3doi_samples.json (1,012, jpg > 0).
출력 폴더 = output/3DOI/<model>/<사진 이름> (A4 규칙). 없는 마스크 = 빈 예측. FAILED.txt 가 있으면 실패 표본 (빈 마스크).
python a4_eval.py <A4 저장소> <model> <tag> [--only-present]"""
import json, os, sys, collections, numpy as np
from PIL import Image
sys.path.insert(0, os.environ["AFF_ROOT"] + f"/ipe/grpo_pipeline"); import tfy_fmt as F
R, model, tag = sys.argv[1:4]; only = "--only-present" in sys.argv; root = f"{R}/output/3DOI/{model}"
T = json.load(open(os.environ["DATA_ROOT"] + f"/3doi/3doi_samples.json")); rows = []; bn = collections.Counter(os.path.basename(s["image"]).rsplit(".", 1)[0] for s in T)
for s in T:
    d = f"{root}/{os.path.basename(s['image']).rsplit('.', 1)[0]}"
    if only and not os.path.exists(f"{d}/mask.png"): continue
    g = np.array(Image.open(s["gt"])); g = (g[..., 0] if g.ndim == 3 else g) > 0
    if os.path.exists(f"{d}/mask.png"):
        m = np.array(Image.open(f"{d}/mask.png")); m = (m[..., 0] if m.ndim == 3 else m) > 0
        if m.shape != g.shape: m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(g.shape[::-1], Image.NEAREST)) > 0
        st = "failed" if os.path.exists(f"{d}/FAILED.txt") else ("empty" if not m.any() else "ok")
    else: m = np.zeros_like(g); st = "missing"
    I, U = int((m & g).sum()), int((m | g).sum()); rows.append(dict(id=s["id"], tool=F.tool(s["object"]), I=I, U=U, iou=I / (U + 1e-5) + (1.0 if U == 0 else 0), st=st, dup=bn[os.path.basename(s["image"]).rsplit(".", 1)[0]] > 1))
def met(rs): return dict(n=len(rs), gIoU=round(100 * float(np.mean([r["iou"] for r in rs])), 2) if rs else None, cIoU=round(100 * sum(r["I"] for r in rs) / max(1, sum(r["U"] for r in rs)), 2) if rs else None)
OK = [r for r in rows if r["st"] not in ("failed", "missing")]  # 사용자 규칙 (2026-11-24): 실패 = IoU 0 으로 세고, 실패 수와 실패를 뺀 값도 같이
OUT = dict(tag=tag, model=model, all=met(rows), n_failed=sum(r["st"] in ("failed", "missing") for r in rows), excl_failed=met(OK), status=dict(collections.Counter(r["st"] for r in rows)), dup_rows=sum(r["dup"] for r in rows),  # 종류별 나눔은 내지 않음 (사용자 2026-11-24: 재현 결과는 원문 숫자 비교 = 평가 코드 검증에만)
           paper=dict(gIoU=58.48, cIoU=49.26, src="A4-Agent arXiv 2512.14442v1 Table 4, Qwen-2.5-VL-7B w/o T-w-I"))
os.makedirs(os.environ["AFF_ROOT"] + f"/out/a4", exist_ok=True); json.dump(dict(OUT, rows=rows), open(os.environ["AFF_ROOT"] + f"/out/a4/eval_{tag}.json", "w"), ensure_ascii=False)
print("A4_EVAL", json.dumps(OUT, ensure_ascii=False), flush=True)
