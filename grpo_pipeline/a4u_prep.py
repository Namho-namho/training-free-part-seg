"""design_tfgrpo.md §33 (+ 사용자 2026-11-26 0 번 후속 3): A4-Agent 입력 준비 — CPU, env ipeval, cwd $P/ipe. 확인용 (설계 묶음) 이라 정답 png 를 만들어도 됨.
UMD 확인용 200 쌍: A4 dataset/umd_reader.py 꼴 <root>/<도구>/<프레임>_rgb.jpg (원본 링크) + <프레임>_<행동>_gt_mask.png (rank 1 = 255). 지시문은 A4 코드가 행동 이름으로 만듦.
  umdval (전체) · umdval_smoke (id 정렬 앞 20) + 갈래 K: umdval_b<k> · umdval_smoke_b<k> (갈래 = 정렬 순번 % K, 스모크와 전체에서 같은 쌍은 같은 갈래).
3DOI 확인용 앞 10 장 (a4q 스모크와 같은 순서): chk10_s (하나씩 다시) · chk10_b<k> (갈래) — a4q_prep 와 같은 pkl 꼴. 기존 출력 (output/3DOI/gpt-qwen3.5-27b) 과 마스크 대조용.
python grpo_pipeline/a4u_prep.py K → $P/a4/..., A4U_PREP 줄"""
import json, os, sys, pickle, numpy as np, scipy.io
from PIL import Image
P = os.environ["AFF_ROOT"]; D = f"{P}/a4"; K = int(sys.argv[1]); VAL = sorted(json.load(open(f"{P}/out/tfx/bundles/umd_val.json")), key=lambda s: s["id"])
def put(name, s):
    fr = os.path.basename(s["image"]); assert fr.endswith("_rgb.jpg") and s["id"] == f"{fr[:-8]}_{s['action']}"; od = f"{D}/{name}/{s['group']}"; os.makedirs(od, exist_ok=True)
    if not os.path.lexists(f"{od}/{fr}"): os.symlink(s["image"], f"{od}/{fr}")
    mp = f"{od}/{fr[:-8]}_{s['action']}_gt_mask.png"
    if not os.path.exists(mp): Image.fromarray(((scipy.io.loadmat(s["gt"])["gt_label"][:, :, int(s["action_index"])] == 1) * 255).astype(np.uint8)).save(mp)
for n, s in enumerate(VAL):
    put("umdval", s); put(f"umdval_b{n % K + 1}", s)
    if n < 20: put("umdval_smoke", s); put(f"umdval_smoke_b{n % K + 1}", s)
R3 = json.load(open(f"{P}/out/tfx/bundles/ragnet2_val.json"))[:10]
rows = [dict(frame_path=s["image"], mask_path=s["gt"], task_object_class=s["object"], question=s["trps"], answer=s.get("answer", "")) for s in R3]
for name, rs in [("chk10_s", rows)] + [(f"chk10_b{k + 1}", rows[k::K]) for k in range(K)]:
    os.makedirs(f"{D}/{name}", exist_ok=True); pickle.dump(rs, open(f"{D}/{name}/3doi_easy_reasoning_val.pkl", "wb"))
print("A4U_PREP K", K, "UMD 쌍", len(VAL), "갈래", [sum(1 for n in range(len(VAL)) if n % K == k) for k in range(K)], "3DOI 대조", len(rows), flush=True)
