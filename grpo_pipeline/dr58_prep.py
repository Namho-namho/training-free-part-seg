"""design_tfgrpo.md §58-C2 (사용자 C-2 "A4-Agent Dreamer 포함, 고정 300 장"): 바퀴별 A4 입력 — CPU, env ipeval, cwd $P/ipe. **정답을 열지 않음** (정답 경로 문자열도 없음, a4t_prep.py 와 같은 꼴).
목록 = tfz58_t2 와 같음 (벤치마크마다 묶음 id 정렬 → random.Random(0).shuffle → 앞 300). 바퀴 r (1 부터) = 벤치마크마다 목록의 [10(r−1), 10r).
바퀴 폴더 $P/a4test/dr58in/r<rr>/: t3/3doi_easy_reasoning_val.pkl (ReasonAff 줄 먼저, 그다음 3DOI 줄; A4 3DOI 길) · umd/<도구>/<프레임>_rgb.jpg + <프레임>_<행동>_gt_mask.png (자리표) · items.json.
사진 링크 이름 = A4 출력 폴더 이름: 3DOI <id> · ReasonAff rat_<id> · UMD <프레임>_rgb_<행동> (tfz46_lib.a4_dir 와 같음).
items.json = [{bench, id, ds (3DOI | UMD), name (출력 폴더 이름), image (사진 링크)}] 바퀴 안 순서 ReasonAff → UMD → 3DOI (편집 단계 순서).
python grpo_pipeline/dr58_prep.py --round r → DR58_PREP 줄"""
import argparse, json, os, pickle, random
from PIL import Image
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); BD = f"{P}/test_pools/bundles"; IN = f"{P}/a4test/dr58in"; PER = 10; CAP = 300
ap = argparse.ArgumentParser(); ap.add_argument("--round", type=int, required=True); a = ap.parse_args(); r = a.round
assert 1 <= r <= CAP // PER, r
PH = f"{IN}/placeholder_mask.png"; os.makedirs(IN, exist_ok=True)
if not os.path.exists(PH): Image.new("L", (8, 8), 0).save(PH)
def link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        assert os.path.realpath(dst) == os.path.realpath(src), (dst, src); return
    os.symlink(src, dst)
def order(fn):
    B = json.load(open(f"{BD}/{fn}")); assert all(set(x) <= {"id", "image", "trps", "group"} for x in B), "묶음에 다른 칸"
    X = {x["id"]: x for x in B}; assert len(X) == len(B); ids = sorted(X); random.Random(0).shuffle(ids); return [X[i] for i in ids[:CAP]][PER * (r - 1):PER * r], len(B)
D = f"{IN}/r{r:02d}"; os.makedirs(f"{D}/t3/img", exist_ok=True); items = []; rows = []; N = {}
for bench, fn, ext, pre in (("tfz3ra", "testra.json", "png", "rat_"), ("tfz4umd", "testumd.json", None, None), ("tfz2", "test3doi.json", "jpg", "")):
    xs, N[bench] = order(fn)
    for x in xs:
        if bench == "tfz4umd":
            tool = x["group"]; fr = os.path.basename(x["image"])[:-len("_rgb.jpg")]; act = x["id"][len(fr) + 1:]
            assert x["id"] == f"{fr}_{act}" and x["image"].endswith("_rgb.jpg"), x["id"]
            mf = f"{fr}_{act}_gt_mask.png"; assert "_".join(mf.split("_")[:-3]) == fr and mf.split("_gt_mask.png")[0].split("_")[-1] == act, x["id"]  # A4 UmdDataset 해석 그대로
            assert x["trps"] == "Find the part of the object in the center of the image that can " + act, x["id"]
            d = f"{D}/umd/{tool}"; os.makedirs(d, exist_ok=True); im = f"{d}/{fr}_rgb.jpg"; link(x["image"], im); link(PH, f"{d}/{mf}")
            items.append(dict(bench=bench, id=x["id"], ds="UMD", name=f"{fr}_rgb_{act}", image=im))
        else:
            nm = f"{pre}{x['id']}"; im = f"{D}/t3/img/{nm}.{ext}"; link(x["image"], im)
            rows.append(dict(frame_path=im, mask_path=PH, task_object_class="", question=x["trps"], answer=""))
            items.append(dict(bench=bench, id=x["id"], ds="3DOI", name=nm, image=im))
names = [(it["ds"], it["name"]) for it in items]; assert len(set(names)) == len(names), "출력 폴더 이름 겹침"
pickle.dump(rows, open(f"{D}/t3/3doi_easy_reasoning_val.pkl", "wb")); json.dump(items, open(f"{D}/items.json", "w"), ensure_ascii=False, indent=1)
cnt = {b: sum(it["bench"] == b for it in items) for b in ("tfz3ra", "tfz4umd", "tfz2")}
print("DR58_PREP", json.dumps(dict(round=r, dir=D, n=cnt, bundle_n=N, img_missing=sum(not os.path.exists(it["image"]) for it in items))), flush=True)
assert N == {"tfz3ra": 600, "tfz4umd": 2004, "tfz2": 1012} or os.environ.get("T46_MOCK") == "1", N
assert all(v == PER for v in cnt.values()), cnt
