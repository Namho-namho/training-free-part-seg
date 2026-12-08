"""design_tfgrpo.md §33: A4-Agent (Qwen3.5) UMD 확인용 200 쌍 셈 — CPU, env ipeval, cwd $P/ipe. 확인용 (설계 묶음).
IoU = UMD 규칙 (tfz_prep.rag · Affordance-R1 zero_shot): 합집합 0 (정답 · 예측 둘 다 빔) 이면 1, 아니면 I / (U + 1e-5). 정답 = label_rank rank 1. 예측 > 0, 정답 크기로 맞춤.
출력 폴더 = output/UMD/<model>/<프레임>_rgb_<행동> (A4 이름 규칙). 없는 마스크 · FAILED.txt = 출력 실패 (IoU 는 빈 마스크로 셈; 실패를 뺀 값도 같이).
비교 줄: 같은 쌍의 우리 기본 후보 v1 (tfz3umd photo.json, 풀 해상도). 층 = function (행동) / grasp, 행동별.
python grpo_pipeline/a4u_eval.py <model> <tag> [--only-present] → out/a4/evalu_<tag>.json, A4U_EVAL 줄"""
import json, os, sys, collections, numpy as np, scipy.io
from PIL import Image
P = os.environ["AFF_ROOT"]; model, tag = sys.argv[1:3]; only = "--only-present" in sys.argv; ROOTS = [f"{P}/ext/A4-Agent/output/UMD/{m}" for m in model.split(",")]  # 갈래로 돌리면 모델 이름 여럿 (쉼표)
VAL = json.load(open(f"{P}/out/tfx/bundles/umd_val.json")); PH = json.load(open(f"{P}/out/tfz3umd/photo.json")); rows = []
for s in VAL:
    fr = os.path.basename(s["image"]); d = next((f"{r_}/{fr[:-4]}_{s['action']}" for r_ in ROOTS if os.path.exists(f"{r_}/{fr[:-4]}_{s['action']}/mask.png")), f"{ROOTS[0]}/{fr[:-4]}_{s['action']}")
    if only and not os.path.exists(f"{d}/mask.png"): continue
    g = scipy.io.loadmat(s["gt"])["gt_label"][:, :, int(s["action_index"])] == 1
    if os.path.exists(f"{d}/mask.png"):
        a = np.array(Image.open(f"{d}/mask.png")); a = (a[..., 0] if a.ndim == 3 else a) > 0
        m = a if a.shape == g.shape else np.array(Image.fromarray(a.astype(np.uint8) * 255).resize(g.shape[::-1], Image.NEAREST)) > 0
        st_ = "failed" if os.path.exists(f"{d}/FAILED.txt") else ("empty" if not m.any() else "ok")
    else: m = np.zeros_like(g); st_ = "missing"
    I, U = int((m & g).sum()), int((m | g).sum()); v = 1.0 if U == 0 else I / (U + 1e-5)
    rows.append(dict(id=s["id"], act=s["action"], st="grasp" if s["action"] == "grasp" else "function", gt_empty=not g.any(), I=I, U=U, iou=v, v1=PH[s["id"]]["v1"], status=st_))
def met(rs):
    if not rs: return None
    return dict(n=len(rs), gIoU=round(100 * float(np.mean([r["iou"] for r in rs])), 2), cIoU=round(100 * sum(r["I"] for r in rs) / max(1, sum(r["U"] for r in rs)), 2), v1_gIoU=round(100 * float(np.mean([r["v1"] for r in rs])), 2),
                diff_v1=round(float(np.mean([r["iou"] - r["v1"] for r in rs])), 3), loss=sum(r["v1"] >= .5 > r["iou"] for r in rs), fix=sum(r["v1"] < .5 <= r["iou"] for r in rs),
                failed=sum(r["status"] in ("failed", "missing") for r in rs), empty_pred=sum(r["status"] == "empty" for r in rs), gt_empty=sum(r["gt_empty"] for r in rs), gt_empty_hit=sum(r["gt_empty"] and r["iou"] == 1.0 for r in rs))
OUT = dict(tag=tag, model=model, all=met(rows), function=met([r for r in rows if r["st"] == "function"]), grasp=met([r for r in rows if r["st"] == "grasp"]),
           by_act={k: met([r for r in rows if r["act"] == k]) for k in sorted({r["act"] for r in rows})}, excl_failed=met([r for r in rows if r["status"] not in ("failed", "missing")]), status=dict(collections.Counter(r["status"] for r in rows)))
os.makedirs(f"{P}/out/a4", exist_ok=True); json.dump(dict(OUT, rows=rows), open(f"{P}/out/a4/evalu_{tag}.json", "w"), ensure_ascii=False)
print("A4U_EVAL", json.dumps(OUT, ensure_ascii=False), flush=True)
