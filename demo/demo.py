"""사진 한 장 데모 — 사진과 지시문 한 줄을 받아 후보 생성 → 후보 정리 → 1단계 → 2단계 → 최종 마스크까지 돌리고 단계별 그림을 만듭니다.

    python demo/demo.py --image photo.jpg --instruction "Which part of the bag would you hold to carry it?" \
        [--exp reasonaff|umd|3doi] [--name demo1] [--gt mask.png] [--out demo_out] [--fresh] [--seed-index N]

- 각 단계는 저장소의 단계 코드를 벤치마크 평가 (scripts/tp_pool.sh · tfz_p1.sh · tfz41_test.sh) 와 같은 순서 · 같은 conda 환경으로 부릅니다.
- --exp: 어느 벤치마크의 경험 파일을 쓸지 (기본 reasonaff). 경험 파일은 README "경험 파일 놓기" 대로 $AFF_ROOT/out/<태그>/ 에 있어야 합니다.
- 필요한 환경 변수 (.env): AFF_ROOT, AFF_CODE, CONDA_SH, SAM_CKPT, SEMSAM_REPO, SEMSAM_CKPT, VIZ_FONT (+ 승인 필요한 HF 모델이면 HF_TOKEN).
- 출력 (--out): 01_input.jpg · 02_pool.jpg (후보 전체) · 03_options.jpg (보기 5개) · 04_stage1.jpg · 05_stage2.jpg · 06_final.jpg · final_mask.png · summary.json · logs/
- 정답 마스크 (--gt) 를 주면 최종 마스크의 IoU 를 적습니다 (IoU = I / (U + 1e-5), 둘 다 비면 1).
- 시드: 이름 5개 뽑기의 시드는 20000 + 묶음 안 순번입니다. 데모는 한 장 묶음이라 순번이 0이므로, 같은 사진이라도 벤치마크 평가 때 (여러 장 묶음) 와 후보가 조금 다를 수 있습니다.
  --seed-index N 에 평가 때의 원래 순번 (그 묶음 파일 안에서 0부터 센 위치) 을 주면 같은 시드로 뽑습니다. GPU 종류 · 라이브러리 판이 다르면 그래도 다를 수 있습니다.
"""
import argparse, json, os, shutil, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True); ap.add_argument("--instruction", required=True)
ap.add_argument("--exp", default="reasonaff", choices=["reasonaff", "umd", "3doi"]); ap.add_argument("--name", default="demo1")
ap.add_argument("--gt", default=""); ap.add_argument("--out", default="demo_out"); ap.add_argument("--fresh", action="store_true")
ap.add_argument("--render-only", action="store_true", help="단계는 돌리지 않고 있는 출력으로 그림만 다시 만듦")
ap.add_argument("--from-step", type=int, default=1, help="이 번호의 단계부터 돌림 (앞 단계 출력이 이미 있을 때)")
ap.add_argument("--seed-index", type=int, default=0, help="이름 5개 뽑기 시드의 순번 (시드 = 20000 + 순번). 벤치마크 평가 때의 원래 순번을 주면 그때와 같은 시드 (기본 0)")
a = ap.parse_args()

P = os.environ["AFF_ROOT"]; CODE = os.environ["AFF_CODE"]; CONDA_SH = os.environ["CONDA_SH"]
PRE, BENCH = {"reasonaff": ("testra", "tfz3ra"), "umd": ("testumd", "tfz4umd"), "3doi": ("test3doi", "tfz2")}[a.exp]
L_JSON = f"{P}/out/tfz2/vcheck31/L.json" if BENCH == "tfz2" else f"{P}/out/{BENCH}/vcheck36/aprime/L.json"
assert a.name.replace("_", "").isalnum() and not a.name.endswith("hold"), "--name 은 영문 · 숫자 · _ 만"
TAG = f"{PRE}_{a.name}"; SID = "0"; FT = f"t41_{TAG}"  # 사진 id 는 늘 "0" (묶음에 한 장)
OUT = os.path.abspath(a.out); LOG = f"{OUT}/logs"; os.makedirs(LOG, exist_ok=True)
IMG = os.path.abspath(a.image)

ENV = dict(os.environ, TFZ_TAG=TAG, TFZ_SEED_INDEX=str(a.seed_index))
for k, v in (("TMPDIR", f"{P}/tmp"), ("HF_HOME", f"{P}/hf_cache"), ("TRITON_CACHE_DIR", f"{P}/tmp/triton_cache"), ("XDG_CACHE_HOME", f"{P}/tmp/xdg_cache")):
    ENV.setdefault(k, v); os.makedirs(ENV[k], exist_ok=True)
AXES = dict(AXES_XE="1", AXES_ITEMS=f"{P}/out/{TAG}/items.json", AXES_KEYS=f"{P}/out/{TAG}/keys.json", AXES_OUT=f"{P}/out/{TAG}/axes")
S = f"{P}/out/{TAG}/{TAG}ragnet_samples.json"

# 단계 표 = (이름, conda 환경, 명령, 추가 환경 변수). tp_pool.sh · tfz_p1.sh · tfz41_test.sh 와 같은 순서.
STEPS = [
    ("1 후보 생성: 표본 목록", "ipeval", "grpo_pipeline/tfz_pool.py samples", {}),
    ("1 후보 생성: 이름 · 점 (Qwen3.5)", "qwen35", f"grpo_pipeline/bench_gpu.py --stage gen --samples {S}", {}),
    ("1 후보 생성: 이름 5개 · 부위 나열 (Qwen3.5)", "qwen35", "grpo_pipeline/tfz_parts.py list", {}),
    ("1 후보 생성: 이름 → SAM 3", "sam3", f"grpo_pipeline/bench_gpu.py --stage dump --samples {S}", {}),
    ("1 후보 생성: 뽑은 이름 · 부위 → SAM 3", "sam3", "grpo_pipeline/tfz_parts.py sam3", {}),
    ("1 후보 생성: 항목 모으기", "ipeval", "grpo_pipeline/tfz_pool.py items", {}),
    ("1 후보 생성: SAM 3 예시 상자", "sam3", "grpo_pipeline/axes_ex.py", AXES),
    ("1 후보 생성: 확대 창 → SAM 3", "sam3", "grpo_pipeline/axes_zoom.py --model sam3", AXES),
    ("1 후보 생성: 점 → SAM · Semantic-SAM", "semsam", "grpo_pipeline/axes_ss.py", AXES),
    ("1 후보 생성: 물체 조각 (Semantic-SAM)", "semsam", "grpo_pipeline/tfz_ss.py", AXES),
    ("1 후보 생성: 기본 후보 안 자동 분할", "ipeval", "grpo_pipeline/axes_gran.py", AXES),
    ("1 후보 생성: 조각", "ipeval", "grpo_pipeline/tfz_parts.py pieces", AXES),
    ("1 후보 생성: 상자 → Rex-Omni + SAM 2.1", "rexsam", "grpo_pipeline/tfz_pool.py rex", {}),
    ("2 후보 정리: 중복 합치기 · 보기 5개", "ipeval", "grpo_pipeline/tfz_testprep.py", {}),
    ("3 1단계 준비: 경험 파일 연결", "ipeval", f"grpo_pipeline/tfz40_hprep.py --bench {BENCH} --src test --pool {TAG}", {}),
    ("3 1단계: 후보 이름으로 선택 5번", "qwen35", f"grpo_pipeline/tfz_gpu.py val --it 3 --cond J2 --tag {FT} --tbv k5", {}),
    ("4 2단계 준비: 그림", "ipeval", f"grpo_pipeline/tfz36_prep.py --tag {FT} --set dev", {}),
    ("4 2단계: 그림 비교 (순서 바꿔 두 번)", "qwen35", f"grpo_pipeline/tfz36_gpu.py --tag {FT} --set dev --L {L_JSON} --need", {}),
    ("5 최종 고름", "ipeval", f"grpo_pipeline/tfz40_hpick.py --bench {BENCH} --mode test --pool {TAG}", {}),
]

def run_steps():
    if a.fresh:
        for d in (f"{P}/out/{TAG}", f"{P}/out/bench/{TAG}ragnet", f"{P}/test_pools/{TAG}", f"{P}/out/{FT}"):
            if os.path.islink(d): os.remove(d)
            elif os.path.isdir(d): shutil.rmtree(d)
    os.makedirs(f"{P}/test_pools/bundles", exist_ok=True); os.makedirs(f"{P}/test_pools/{TAG}", exist_ok=True)
    json.dump([dict(id=SID, image=IMG, trps=a.instruction, group=SID)], open(f"{P}/test_pools/bundles/{TAG}.json", "w"), ensure_ascii=False)
    for n, (title, env, cmd, extra) in enumerate(STEPS, 1):
        if n < a.from_step: continue
        t0 = time.time(); lf = f"{LOG}/{n:02d}_{cmd.split()[0].split('/')[-1][:-3]}.log"
        sh = f'source "{CONDA_SH}" && conda activate {env} && cd "{CODE}" && python {cmd}'
        with open(lf, "w") as fo: rc = subprocess.run(["bash", "-c", sh], env=dict(ENV, **extra), stdout=fo, stderr=subprocess.STDOUT).returncode
        txt = open(lf, errors="replace").read()
        print(f"DEMO_STEP {n:02d} {title} | {env} | rc={rc} | {time.time() - t0:.0f}s", flush=True)
        if rc != 0 or "Traceback" in txt:
            print(f"DEMO_FAIL {n:02d} {title} — 로그 {lf}\n" + "\n".join(txt.strip().split("\n")[-15:]), flush=True); sys.exit(1)

# ---------------- 그림 ----------------
COL = dict(gt=(0, 200, 0), default=(255, 210, 0), comp=(80, 190, 255), ours=(255, 140, 0), other=(60, 110, 255))
FONT = os.environ.get("VIZ_FONT", "")
def font(sz):
    try: return ImageFont.truetype(FONT, sz)
    except Exception: return ImageFont.load_default()
def overlay(im, m, col, a_=0.45):
    x = np.asarray(im, np.float32).copy(); x[m] = (1 - a_) * x[m] + a_ * np.array(col, np.float32); o = Image.fromarray(x.astype(np.uint8))
    if m.any():
        e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)); y = np.asarray(o).copy(); y[e] = col; o = Image.fromarray(y)
    return o
def fit(im, w, h):
    s = min(w / im.width, h / im.height); return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))))
def wrap(dr, text, fnt, width):
    lines, cur = [], ""
    for w in text.split(" "):
        t = (cur + " " + w).strip()
        if dr.textlength(t, font=fnt) <= width: cur = t
        else: lines.append(cur); cur = w
    return lines + [cur]
def panel(title, tiles, cols, tw=420, th=320, cap=None):
    """tiles = [(그림, [글 줄...], 테두리 색 | None)]"""
    f1, f2 = font(34), font(24); rows = (len(tiles) + cols - 1) // cols; W = cols * (tw + 20) + 20
    head = wrap(ImageDraw.Draw(Image.new("RGB", (1, 1))), title, f1, W - 40); H0 = 30 + 44 * len(head)
    cv = Image.new("RGB", (W, H0 + rows * (th + 110) + (50 if cap else 0)), "white"); dr = ImageDraw.Draw(cv)
    for i, ln in enumerate(head): dr.text((20, 15 + 44 * i), ln, fill="black", font=f1)
    for k, (im, txt, col) in enumerate(tiles):
        r, c = divmod(k, cols); x, y = 20 + c * (tw + 20), H0 + r * (th + 110); t = fit(im, tw, th); cv.paste(t, (x, y))
        if col: dr.rectangle([x - 3, y - 3, x + t.width + 2, y + t.height + 2], outline=col, width=6)
        for j, ln in enumerate(txt[:3]): dr.text((x, y + t.height + 6 + 28 * j), ln, fill="black", font=f2)
    if cap: dr.text((20, cv.height - 45), cap, fill=(60, 60, 60), font=f2)
    return cv

def render():
    J = lambda p: json.load(open(p))
    photo = Image.open(IMG).convert("RGB")
    z = np.load(f"{P}/out/{TAG}/pool/{SID}.npz"); H, W = [int(v) for v in z["shape"]]
    M = np.unpackbits(z["masks"], axis=-1)[..., :W].astype(bool) if z["masks"].size else np.zeros((0, H, W), bool)
    if photo.size != (W, H): photo = photo.resize((W, H))
    G = {g["id"]: g for g in J(f"{P}/out/{TAG}/groups_test_J2k5.json")}[SID]
    R = J(f"{P}/test_pools/{TAG}/final41.json")["rows"][SID]
    V = J(f"{P}/out/{FT}/run_J2k5/val_3.json").get(SID, {})
    AS = J(f"{P}/out/{FT}/vcheck36/ask_dev.json") if os.path.exists(f"{P}/out/{FT}/vcheck36/ask_dev.json") else {}
    cand = {c["cid"]: c for c in G["cands"]}; mk = lambda cid: M[int(cand[cid]["pool_idx"])] if cid is not None and cid in cand else np.zeros((H, W), bool)
    d, fin = R["default"], R["final"]; fin = R["j2"] if fin == "J2" else fin
    comp = R["j2_order"][0] if (d is not None and R["j2_order"]) else None
    os.makedirs(OUT, exist_ok=True); fb = font(30)
    # 1 입력
    cv = panel("지시문: " + a.instruction, [(photo, [], None)], 1, tw=1200, th=800); cv.save(f"{OUT}/01_input.jpg", quality=92)
    # 2 후보 전체 (중복 합친 뒤 풀)
    tiles = [(overlay(photo, M[i], COL["other"]), [f"후보 {i + 1}"], None) for i in range(len(M))][:40]
    panel(f"후보 생성: 합친 뒤 후보 {len(M)}개 (그림은 앞 40개까지)", tiles, 8, tw=220, th=170).save(f"{OUT}/02_pool.jpg", quality=90)
    # 3 보기 5개
    tiles = []
    for c in G["cands"]:
        col = COL["default"] if c["cid"] == d else None
        tiles.append((overlay(photo, mk(c["cid"]), COL["default"] if c["cid"] == d else COL["other"]), [f'C{c["cid"]}' + (" (기본 후보)" if c["cid"] == d else ""), c["name"][:34], f'{c["label"]} · 경로 {c["npath"]}개'], col))
    panel(f"후보 정리: 보기 {len(tiles)}개", tiles, 5, tw=330, th=260).save(f"{OUT}/03_options.jpg", quality=90)
    # 4 1단계
    runs = [r.get("cid") for r in V.get("runs", [])]
    tiles = [(overlay(photo, mk(R["j2"]), COL["comp"]), [f"5번 고른 결과: {', '.join('C%s' % c for c in runs)}", f"1단계 1위 = C{R['j2']}", f"비교 후보 = C{comp}" if comp is not None else "기본 후보 없음"], COL["comp"])]
    panel("1단계: 원본 사진과 후보 표를 보고 5번 고름 (순서 섞음)", tiles, 1, tw=900, th=600).save(f"{OUT}/04_stage1.jpg", quality=90)
    # 5 2단계
    ans = []
    if d is not None and comp is not None and comp != d:
        pos = {c: n for n, c in enumerate(R["parts"])}; x, y = (d, comp) if pos[d] < pos[comp] else (comp, d); v = AS.get(f"{SID}|{x}|{y}")
        if v:
            p1 = x if v["o1"]["pick"] == "A" else y; p2 = y if v["o2"]["pick"] == "A" else x
            ans = [f"첫 번째 순서 (C{x}, C{y}) → C{p1}", f"바꾼 순서 (C{y}, C{x}) → C{p2}"]
    verdict = "교체" if (fin == comp and comp != d) else "유지"
    tiles = [(overlay(photo, mk(d), COL["default"]), [f"기본 후보 C{d}"], COL["default"]), (overlay(photo, mk(comp), COL["comp"]), [f"비교 후보 C{comp}"], COL["comp"])]
    panel("2단계: 두 그림을 순서 바꿔 두 번 비교 → " + verdict, tiles, 2, tw=600, th=450, cap="  ·  ".join(ans) if ans else None).save(f"{OUT}/05_stage2.jpg", quality=90)
    # 6 최종
    fm = mk(fin); Image.fromarray(fm.astype(np.uint8) * 255).save(f"{OUT}/final_mask.png")
    summ = dict(tag=TAG, exp=a.exp, instruction=a.instruction, n_pool=int(len(M)), options=[dict(cid=c["cid"], name=c["name"], label=c["label"], srcs=c["srcs"]) for c in G["cands"]],
                default=d, stage1_runs=runs, stage1_top=R["j2"], comparison=comp, stage2=ans, final=fin, decision=verdict if d is not None else "기본 후보 없음 — 앞 4개 비교")
    tiles = [(overlay(photo, fm, COL["ours"]), [f"Ours = C{fin}"], COL["ours"])]
    if a.gt:
        g = np.asarray(Image.open(a.gt).convert("L").resize((W, H), Image.NEAREST)) > 0; I = int((g & fm).sum()); U = int((g | fm).sum())
        iou = 1.0 if (not g.any() and not fm.any()) else I / (U + 1e-5); summ["iou"] = round(iou, 4)
        tiles.append((overlay(photo, g, COL["gt"]), [f"정답 · IoU {iou:.3f}"], COL["gt"]))
    panel("최종 마스크", tiles, len(tiles), tw=600, th=450).save(f"{OUT}/06_final.jpg", quality=92)
    json.dump(summ, open(f"{OUT}/summary.json", "w"), ensure_ascii=False, indent=1)
    print("DEMO_DONE", json.dumps(summ, ensure_ascii=False), flush=True)

if not a.render_only: run_steps()
render()
