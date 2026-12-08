"""design_tfgrpo.md §39.4 (사용자 2026-11-27 "보고 1 후속" 3): A4-Agent test 예측 입력 — CPU, env ipeval, cwd $P/ipe. **정답을 열지 않음** (정답 경로 문자열도 없음).
입력 = $P/test_pools/bundles/{test3doi,testra,testumd}.json (tp_bundle.py: id · image · trps · group 만).
A4 공식 읽기 코드가 정답 자리를 여는 곳: 3DOI 길 = pkl 의 mask_path 를 Image.open + 출력에 gt_mask.png 로 복사, UMD 길 = *_gt_mask.png 파일 이름으로 (사진, 행동) 을 정하고 복사.
  → 정답 자리는 모두 빈 자리표 PNG ($P/a4test/in/placeholder_mask.png, 8×8 검정) 로.
3doi · ra: 3DOI 길 pkl <조각>/3doi_easy_reasoning_val.pkl, 항목 = frame_path (사진 링크) · mask_path (자리표) · task_object_class "" · question (trps) · answer "" (task_object_class · answer 는 프롬프트에 안 쓰임).
  사진 링크 이름 = 출력 폴더 이름 (A4 규칙) → 3doi: <id>.jpg, ra: rat_<id>.png (겹치지 않게; 겹치면 멈춤).
umd: A4 UmdDataset 꼴 <조각>/<도구>/<프레임>_rgb.jpg (사진 링크) + <프레임>_<행동>_gt_mask.png (자리표 링크). 지시문은 A4 코드가 행동 이름으로 만듦 (묶음 trps 와 같은지 확인).
조각 = 묶음 순서대로 150 개씩: $P/a4test/in/<벤치마크>/c<kk>/.
python grpo_pipeline/a4t_prep.py → A4T_PREP 줄 (개수 · 사진 있음 수만)"""
import json, os, pickle, collections
from PIL import Image
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); BD = f"{P}/test_pools/bundles"; IN = f"{P}/a4test/in"; CH = 150
os.makedirs(IN, exist_ok=True); PH = f"{IN}/placeholder_mask.png"
if not os.path.exists(PH): Image.new("L", (8, 8), 0).save(PH)
def link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        assert os.path.realpath(dst) == os.path.realpath(src), (dst, src); return
    os.symlink(src, dst)
def chunks(xs): return [xs[i:i + CH] for i in range(0, len(xs), CH)]
OUT = {}
for bench, fn, ext, pre in (("3doi", "test3doi.json", "jpg", ""), ("ra", "testra.json", "png", "rat_")):
    B = json.load(open(f"{BD}/{fn}")); assert all(set(x) <= {"id", "image", "trps", "group"} for x in B), "묶음에 다른 칸"
    names = [f"{pre}{x['id']}" for x in B]; c = collections.Counter(names); assert max(c.values()) == 1, [k for k, v in c.items() if v > 1][:5]
    for k, ch in enumerate(chunks(list(zip(B, names))), 1):
        d = f"{IN}/{bench}/c{k:02d}"; os.makedirs(f"{d}/img", exist_ok=True); rows = []
        for x, nm in ch:
            im = f"{d}/img/{nm}.{ext}"; link(x["image"], im)
            rows.append(dict(frame_path=im, mask_path=PH, task_object_class="", question=x["trps"], answer=""))
        pickle.dump(rows, open(f"{d}/3doi_easy_reasoning_val.pkl", "wb"))
    OUT[bench] = dict(n=len(B), chunks=k, img_missing=sum(not os.path.exists(x["image"]) for x in B))
B = json.load(open(f"{BD}/testumd.json")); assert all(set(x) <= {"id", "image", "trps", "group"} for x in B), "묶음에 다른 칸"
c = collections.Counter(x["id"] for x in B); assert max(c.values()) == 1
bad = 0
for k, ch in enumerate(chunks(B), 1):
    for x in ch:
        tool = x["group"]; fr = os.path.basename(x["image"])[:-len("_rgb.jpg")]; act = x["id"][len(fr) + 1:]
        assert x["id"] == f"{fr}_{act}" and x["image"].endswith("_rgb.jpg"), x["id"]
        mf = f"{fr}_{act}_gt_mask.png"; base = "_".join(mf.split("_")[:-3]); aff = mf.split("_gt_mask.png")[0].split("_")[-1]  # A4 UmdDataset 해석 그대로
        bad += not (base == fr and aff == act and x["trps"] == "Find the part of the object in the center of the image that can " + act)
        d = f"{IN}/umd/c{k:02d}/{tool}"; os.makedirs(d, exist_ok=True); link(x["image"], f"{d}/{fr}_rgb.jpg"); link(PH, f"{d}/{mf}")
OUT["umd"] = dict(n=len(B), chunks=k, img_missing=sum(not os.path.exists(x["image"]) for x in B), parse_mismatch=bad)
print("A4T_PREP", json.dumps(OUT), flush=True)
assert OUT["3doi"]["n"] == 1012 and OUT["ra"]["n"] == 600 and OUT["umd"]["n"] == 2004 and bad == 0, "개수 · 해석 다름 — 멈춤"
