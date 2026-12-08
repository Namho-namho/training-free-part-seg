"""A4-Agent 재현 (잡 500413) 과 원문 (58.48 / 49.26) 차가 2 점 넘음 → 평가 규약 쪽 원인만 확인 (사용자 규칙 2026-11-24). CPU 1, env ipeval.
전체 숫자만 낸다 (사진별 · 종류별 결과 · 그림 없음). 3DOI test 실패 사례는 보지 않는다.
- 사진 수: pkl 행 수, 깨진 사진, 우리 정답 목록 1,012, 출력 폴더 수 (원문: 3DOI easy 1k, 깨진 사진 1 장 제외 — references W3).
- 빈 정답: 정답 빈 표본 수, 규칙 세 가지 — (가) RAGNet: 둘 다 비면 1 (지금) · (나) Affordance-R1: 둘 다 비면 집계에서 뺌 · (다) 빈 정답 표본 모두 뺌.
- IoU 계산: 정답 이진화 (> 0 / > 127), 예측 이진화 (> 0 / > 127), 크기 맞춤 방향 (예측 → 정답 크기 / 정답 → 예측 크기), 실패 13 장 (IoU 0 / 뺌), +1e-5 유무.
python grpo_pipeline/a4_proto.py → out/a4/proto_full.json, A4_PROTO 줄"""
import json, os, re, pickle, zipfile, itertools, collections, numpy as np
from PIL import Image
P = os.environ["AFF_ROOT"]; R = f"{P}/ext/A4-Agent"; root = f"{R}/output/3DOI/qwen2.5-vl-7b"; B = os.environ["DATA_ROOT"]
T = json.load(open(f"{B}/3doi/3doi_samples.json"))
Z = zipfile.ZipFile(f"{B}/ragnet/data.zip"); pk = pickle.loads(Z.read("data/3doi_easy_reasoning_val.pkl"))
CNT = dict(pkl_rows=len(pk), ours=len(T), out_dirs=len([d for d in os.listdir(root) if os.path.isdir(f"{root}/{d}")]), gt_ext=dict(collections.Counter(os.path.splitext(s["gt"])[1] for s in T)),
           pkl_frames_unique=len({os.path.basename(x["frame_path"]) for x in pk}), ours_frames_unique=len({os.path.basename(s["image"]) for s in T}))
CNT["pkl_not_in_ours"] = sorted({os.path.basename(x["frame_path"]) for x in pk} - {os.path.basename(s["image"]) for s in T})[:5]
def rd(p, th): a = np.array(Image.open(p)); a = a[..., 0] if a.ndim == 3 else a; return a > th
def rz(m, shp): return m if m.shape == shp else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(shp[::-1], Image.NEAREST)) > 0
REC = []; mism = 0; gvals = collections.Counter(); pvals = collections.Counter()
for s in T:
    d = f"{root}/{os.path.basename(s['image']).rsplit('.', 1)[0]}"; ga = np.array(Image.open(s["gt"])); ga = ga[..., 0] if ga.ndim == 3 else ga; gvals["mid"] += int(((ga > 0) & (ga < 128)).sum()); gvals["pos"] += int((ga > 0).sum())
    fail = os.path.exists(f"{d}/FAILED.txt"); have = os.path.exists(f"{d}/mask.png")
    pa = np.array(Image.open(f"{d}/mask.png")) if have else None
    if pa is not None: pa = pa[..., 0] if pa.ndim == 3 else pa; pvals["mid"] += int(((pa > 0) & (pa < 128)).sum()); pvals["pos"] += int((pa > 0).sum()); mism += pa.shape != ga.shape
    r = dict(fail=fail or not have)
    for gt_th, pr_th, dirn in itertools.product((0, 127), (0, 127), ("pred2gt", "gt2pred")):
        g = ga > gt_th; m = (pa > pr_th) if pa is not None else np.zeros_like(g)
        if dirn == "pred2gt": m = rz(m, g.shape)
        else: g = rz(g, m.shape) if pa is not None else g
        r[(gt_th, pr_th, dirn)] = (int((m & g).sum()), int((m | g).sum()), bool(g.any()))
    REC.append(r)
def agg(key, empty_rule, fail_rule, eps=1e-5):
    xs = []
    for r in REC:
        I, U, gne = r[key]
        if fail_rule == "drop" and r["fail"]: continue
        if empty_rule == "drop_both_empty" and U == 0: continue
        if empty_rule == "drop_gt_empty" and not gne: continue
        xs.append((I, U, (1.0 if U == 0 else I / (U + eps)) if empty_rule == "ragnet" or U else 0.0))
    return dict(n=len(xs), gIoU=round(100 * float(np.mean([x[2] for x in xs])), 2), cIoU=round(100 * sum(x[0] for x in xs) / max(1, sum(x[1] for x in xs)), 2))
base = (0, 0, "pred2gt"); V_ = {}
V_["지금 (RAGNet 규칙)"] = agg(base, "ragnet", "zero")
V_["실패 13 장 뺌"] = agg(base, "ragnet", "drop")
V_["둘 다 빔 → 뺌 (Affordance-R1)"] = agg(base, "drop_both_empty", "zero")
V_["빈 정답 표본 모두 뺌"] = agg(base, "drop_gt_empty", "zero")
for k in itertools.product((0, 127), (0, 127), ("pred2gt", "gt2pred")):
    if k != base: V_[f"정답 > {k[0]} · 예측 > {k[1]} · {k[2]}"] = agg(k, "ragnet", "zero")
V_["+1e-5 없음"] = agg(base, "ragnet", "zero", eps=0.0)
gne = [r[base][2] for r in REC]; both = sum(r[base][1] == 0 for r in REC)
OUT = dict(counts=CNT, gt_empty=len(gne) - sum(gne), both_empty=both, size_mismatch=mism, gt_mid_value_frac=round(gvals["mid"] / max(1, gvals["pos"]), 5), pred_mid_value_frac=round(pvals["mid"] / max(1, pvals["pos"]), 5),
           n_fail=sum(r["fail"] for r in REC), variants=V_, paper=dict(gIoU=58.48, cIoU=49.26), spread=dict(gIoU=[min(v["gIoU"] for v in V_.values()), max(v["gIoU"] for v in V_.values())], cIoU=[min(v["cIoU"] for v in V_.values()), max(v["cIoU"] for v in V_.values())]))
json.dump(OUT, open(f"{P}/out/a4/proto_full.json", "w"), ensure_ascii=False, indent=1); print("A4_PROTO", json.dumps(OUT, ensure_ascii=False), flush=True)
