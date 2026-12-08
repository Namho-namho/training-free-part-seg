"""A4-Agent 재현 (§30.4-1) 보조: 공식 agent.py 가 한 표본에서 예외로 멈추면 (코드는 고치지 않음), mask.png 가 없는 출력 폴더에 빈 mask.png 와 FAILED.txt 를 남겨 --resume 이 다음 표본으로 가게 한다.
빈 마스크 = 실패 표본을 IoU 0 으로 세는 것과 같다 (Affordance-R1 평가 코드의 파싱 실패 규칙과 같음). 바꾼 곳 목록 (baseline_changes.md) 에 적음.
python a4_mark_fail.py <출력 폴더> <에이전트 로그>"""
import os, sys, numpy as np
from PIL import Image
root, log = sys.argv[1], sys.argv[2]; tail = open(log, errors="ignore").read()[-1500:] if os.path.exists(log) else ""; n = 0
for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
    p = os.path.join(root, d)
    if not os.path.isdir(p) or os.path.exists(os.path.join(p, "mask.png")) or not os.path.exists(os.path.join(p, "original_image.png")): continue
    w, h = Image.open(os.path.join(p, "original_image.png")).size; Image.fromarray(np.zeros((h, w), np.uint8)).save(os.path.join(p, "mask.png"))
    open(os.path.join(p, "FAILED.txt"), "w").write(tail); n += 1; print("MARK_FAIL", d, flush=True)
print("MARKED", n, flush=True)
