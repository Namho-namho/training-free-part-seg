"""design_tfgrpo.md §58-C2: 바퀴 r 의 한 단계에서 공식 agent 사본 · 편집이 한 장에서 예외로 멈추면 그 장만 실패로 (a4_mark_fail.py 와 같은 규칙: 빈 mask.png + FAILED.txt = IoU 0, A4 test 와 같음).
a4_mark_fail.py 는 "mask.png 없는 폴더 모두" 를 표시해 글 · 편집 단계에는 못 씀 (앞서 끝난 장도 mask.png 가 없음) → 이 바퀴 항목 중 그 단계 산출물 (--need) 이 없는 장만.
--need dreamer.txt (글 단계) · mask.png (Thinker 단계): 이번 실행 (--since 이후) 에 original_image.png 가 새로 복사된 (공식 코드 shutil.copy = 새 시각) 장 중 그 단계 산출물이 없는 장
  (Thinker 단계에서는 아직 안 간 장도 글 단계의 original_image.png 가 있어서 시각으로 가름) · edited_image.png (편집 단계: --name 한 장).
python grpo_pipeline/dr58_markfail.py --round r --no <A4 출력 뿌리> --need X (--since <epoch> --ds <3DOI|UMD> | --name N) --log <로그> → MARK_FAIL · MARKED 줄"""
import argparse, json, os, numpy as np
from PIL import Image
P = os.environ.get("T36_P", os.environ["AFF_ROOT"])
ap = argparse.ArgumentParser(); ap.add_argument("--round", type=int, required=True); ap.add_argument("--no", required=True)
ap.add_argument("--need", required=True, choices=["dreamer.txt", "edited_image.png", "mask.png"]); ap.add_argument("--name", default=""); ap.add_argument("--since", type=float, default=0); ap.add_argument("--ds", default=""); ap.add_argument("--log", default=""); a = ap.parse_args()
assert (a.need == "edited_image.png") == bool(a.name) and (a.need != "edited_image.png") == (a.since > 0), "편집 단계는 --name 한 장, 글 · Thinker 단계는 --since"
tail = open(a.log, errors="ignore").read()[-1500:] if a.log and os.path.exists(a.log) else ""; n = 0
for it in json.load(open(f"{P}/a4test/dr58in/r{a.round:02d}/items.json")):
    p = f"{a.no}/{it['ds']}/{it['name']}"
    if a.name and it["name"] != a.name: continue
    if a.ds and it["ds"] != a.ds: continue  # 이번 실행의 데이터 꼴 (3DOI = ReasonAff + 3DOI 줄 · UMD) 만
    if not os.path.exists(f"{p}/original_image.png") or os.path.exists(f"{p}/{a.need}") or os.path.exists(f"{p}/FAILED.txt") or os.path.exists(f"{p}/mask.png"): continue
    if a.since and os.path.getmtime(f"{p}/original_image.png") < a.since: continue  # 이번 실행에서 아직 안 간 장
    w, h = Image.open(f"{p}/original_image.png").size; Image.fromarray(np.zeros((h, w), np.uint8)).save(f"{p}/mask.png")
    open(f"{p}/FAILED.txt", "w").write(f"stage={a.need}\n" + tail); n += 1; print("MARK_FAIL", a.need, it["name"], flush=True)
print("MARKED", n, flush=True)
