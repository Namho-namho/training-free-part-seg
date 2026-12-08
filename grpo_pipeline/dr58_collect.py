"""design_tfgrpo.md §58-C2: 바퀴 r 의 A4 (Dreamer 있음) 출력 → tfz58_t2 읽기 꼴 $P/a4test/a4d/<B>/<id>/{mask.png, meta.json}. CPU, env ipeval, cwd $P/ipe. 정답 안 엶.
A4 출력 폴더 = <NO>/<ds>/<name>/ (mask.png · FAILED.txt · dreamer.txt · edited_image.png). status: ok = mask.png 있고 FAILED.txt 없음 · failed = FAILED.txt 있음 (빈 마스크, A4 test 와 같음)
  · --final (Thinker 단계가 rc 0 으로 끝난 뒤) 이면 원본 복사는 있는데 마스크가 없는 장 (공식 코드가 Rex-Omni 상자 · 점 없음으로 마스크 없이 넘김) = no_mask (빈 마스크, A4 test 의 missing 과 같음)
  · 그 밖 = 덜 끝남 (멈춤, rc 3).
meta.json = {status, round, dreamer_chars, edited (편집 그림 있음), src}. 이미 있는 meta.json 은 같은 값이면 그대로 (다르면 멈춤).
python grpo_pipeline/dr58_collect.py --round r --no <A4 출력 뿌리> [--final] → DR58_COLLECT 줄"""
import argparse, json, os, shutil, sys
P = os.environ.get("T36_P", os.environ["AFF_ROOT"])
ap = argparse.ArgumentParser(); ap.add_argument("--round", type=int, required=True); ap.add_argument("--no", required=True); ap.add_argument("--final", action="store_true"); a = ap.parse_args()
items = json.load(open(f"{P}/a4test/dr58in/r{a.round:02d}/items.json")); st = {}; todo = []
for it in items:
    s = f"{a.no}/{it['ds']}/{it['name']}"
    if os.path.exists(f"{s}/FAILED.txt"): status = "failed"
    elif os.path.exists(f"{s}/mask.png"): status = "ok"
    elif a.final and os.path.exists(f"{s}/original_image.png") and os.path.exists(f"{s}/edited_image.png"): status = "no_mask"
    else: todo.append(it["name"]); continue
    meta = dict(status=status, round=a.round, dreamer_chars=(len(open(f"{s}/dreamer.txt").read()) if os.path.exists(f"{s}/dreamer.txt") else None),
                edited=os.path.exists(f"{s}/edited_image.png"), src=s)
    d = f"{P}/a4test/a4d/{it['bench']}/{it['id']}"; os.makedirs(d, exist_ok=True); mp = f"{d}/meta.json"
    if os.path.exists(mp):
        old = json.load(open(mp)); assert old == meta, ("meta 다름", mp, old, meta)
    else:
        if os.path.exists(f"{s}/mask.png"): shutil.copyfile(f"{s}/mask.png", f"{d}/mask.png.tmp"); os.replace(f"{d}/mask.png.tmp", f"{d}/mask.png")
        json.dump(meta, open(f"{mp}.tmp", "w"), ensure_ascii=False); os.replace(f"{mp}.tmp", mp)
    st[status] = st.get(status, 0) + 1
print("DR58_COLLECT", json.dumps(dict(round=a.round, status=st, not_done=len(todo), not_done_names=todo[:5]), ensure_ascii=False), flush=True)
sys.exit(3 if todo else 0)
