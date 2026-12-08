"""사용자 2026-11-26 (0 번 후속 3): A4 를 나란히 돌려도 결과가 같은지 — 3DOI 확인용 앞 10 장. CPU, env ipeval, cwd $P/ipe. 확인용 (설계 묶음).
기존 출력 (output/3DOI/gpt-qwen3.5-27b, 잡 502468) vs 하나씩 다시 (…-s1) vs K 갈래 (…-b<k>). 마스크 화소가 모두 같은지, 다르면 둘 사이 IoU, Thinker 응답 글 (grounding_agent_output.json raw_response) 이 같은지.
판정 (사용자 2026-11-26 미리 정함): 갈래 쪽에서 기존과 화소가 다른 사진이 2 장 이하이면 적용 (APPLY, 다른 사진마다 두 마스크 IoU 기록), 3 장 이상이면 하나씩 (SERIAL, 차이 보고).
하나씩 다시 돌린 것도 기존과 다르면 그 수치는 "A4 실행 간 흔들림" 으로 baseline_changes.md 에 남김 (기록은 사람이 결과를 보고 적음).
python grpo_pipeline/a4par_check.py <model> <K> → out/a4/par_check.json, A4PAR 줄 (마지막 낱말 APPLY / SERIAL)"""
import json, os, sys, numpy as np
from PIL import Image
P = os.environ["AFF_ROOT"]; M, K = sys.argv[1], int(sys.argv[2]); R = f"{P}/ext/A4-Agent/output/3DOI"; ids = [s["id"] for s in json.load(open(f"{P}/out/tfx/bundles/ragnet2_val.json"))[:10]]
def rd(d):
    m = f"{d}/mask.png"; g = f"{d}/grounding_agent_output.json"
    a = (np.array(Image.open(m).convert("L")) > 0) if os.path.exists(m) else None
    t = json.load(open(g)).get("raw_response") if os.path.exists(g) else None
    return a, t, os.path.exists(f"{d}/FAILED.txt")
def cmp(a, b):
    if a[0] is None or b[0] is None: return dict(mask_same=False, iou=None, text_same=a[1] == b[1] and a[1] is not None, failed=(a[2], b[2]))
    same = a[0].shape == b[0].shape and np.array_equal(a[0], b[0]); u = (a[0] | b[0]).sum() if a[0].shape == b[0].shape else 0
    return dict(mask_same=bool(same), iou=round(float((a[0] & b[0]).sum() / u), 4) if u else (1.0 if same else None), text_same=a[1] == b[1], failed=(a[2], b[2]))
rows = []
for n, i in enumerate(ids):
    o = rd(f"{R}/{M}/{i}"); s = rd(f"{R}/{M}-s1/{i}"); b = rd(f"{R}/{M}-b{n % K + 1}/{i}")
    rows.append(dict(id=i, serial_vs_orig=cmp(s, o), par_vs_orig=cmp(b, o), par_vs_serial=cmp(b, s)))
S = {k: dict(mask_same=sum(r[k]["mask_same"] for r in rows), text_same=sum(r[k]["text_same"] for r in rows), min_iou=min([r[k]["iou"] for r in rows if r[k]["iou"] is not None] or [None]) if any(r[k]["iou"] is not None for r in rows) else None)
     for k in ("serial_vs_orig", "par_vs_orig", "par_vs_serial")}
S["par_diff_ious"] = [dict(id=r["id"], iou=r["par_vs_orig"]["iou"]) for r in rows if not r["par_vs_orig"]["mask_same"]]; S["serial_diff_ious"] = [dict(id=r["id"], iou=r["serial_vs_orig"]["iou"]) for r in rows if not r["serial_vs_orig"]["mask_same"]]
verdict = "APPLY" if len(ids) - S["par_vs_orig"]["mask_same"] <= 2 else "SERIAL"
json.dump(dict(summary=S, rows=rows, verdict=verdict), open(f"{P}/out/a4/par_check.json", "w"), ensure_ascii=False, indent=1)
print("A4PAR", json.dumps(S, ensure_ascii=False), verdict, flush=True)
