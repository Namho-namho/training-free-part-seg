"""design_tfgrpo.md §32: test 묶음 (정답 없음) — CPU, env ipeval, cwd $P/ipe. 정답 파일을 열지 않음 (경로 문자열도 옮기지 않음).
3doi : $DATA_ROOT/3doi/3doi_samples.json (1,012) 에서 id · image · trps 만 옮김. group = id (보고용 묶음은 평가 때 따로 정함).
umd  : A4-Agent dataset/preprocess_umd_new.py 규칙 — 도구 폴더 정렬, 종류 = 폴더 이름 첫 토막 (affordance_map 에 있는 것만), 폴더 안 *_label_rank.mat 이름 정렬 · *.jpg 이름 정렬,
       위치 i % 30 == 2, 행동 = affordance_map[종류] 두 개. **파일 이름 목록만** 씀 (.mat 안 엶). 지시문 = A4 agent.py 가 UMD 에서 만드는 문장 그대로 ("Find the part of the object in the center of the image that can {행동}", 사용자 2026-11-26 통일). group = 도구 폴더. 2,004 쌍 기대.
ra   : $DATA_ROOT/reasonaff/reasonaff_samples.json (600) 에서 id · image · trps 만.
조각 : 차례대로 고르게 나눔 — 3doi 4 · umd 8 · ra 3 → $P/test_pools/bundles/{test3doi,testumd,testra}.json (전체) · <이름>_<k>.json (조각, k = 1 …).
python grpo_pipeline/tp_bundle.py → TP_BUNDLE 줄 (개수 · 사진 파일 있음 수만)"""
import json, os
P = os.environ["AFF_ROOT"]; B = os.environ["DATA_ROOT"]; OD = f"{P}/test_pools/bundles"; os.makedirs(OD, exist_ok=True)
KEYS = ("id", "image", "trps", "group")
def keep(x): return {k: x[k] for k in ("id", "image", "trps")}
def chunks(xs, k): n = len(xs); return [xs[i * n // k:(i + 1) * n // k] for i in range(k)]
SETS = {}
SETS["test3doi"] = [dict(keep(x), group=x["id"]) for x in json.load(open(f"{B}/3doi/3doi_samples.json"))]
SETS["testra"] = [dict(keep(x), group=x["id"]) for x in json.load(open(f"{B}/reasonaff/reasonaff_samples.json"))]
AM = {"knife": ["cut", "grasp"], "saw": ["cut", "grasp"], "scissors": ["cut", "grasp"], "shears": ["cut", "grasp"], "scoop": ["scoop", "grasp"], "spoon": ["scoop", "grasp"], "trowel": ["scoop", "grasp"],
      "bowl": ["contain", "grasp"], "cup": ["contain", "grasp"], "ladle": ["contain", "grasp"], "mug": ["contain", "grasp"], "pot": ["contain", "grasp"], "shovel": ["support", "grasp"], "turner": ["support", "grasp"],
      "hammer": ["pound", "grasp"], "mallet": ["pound", "grasp"], "tenderizer": ["pound", "grasp"]}  # A4 preprocess_umd_new.py affordance_map 그대로
U = f"{B}/umd/part-affordance-dataset/tools"; S = []
for t in sorted(d for d in os.listdir(U) if os.path.isdir(f"{U}/{d}")):
    c = t.split("_")[0]
    if c not in AM: continue
    fs = sorted(os.listdir(f"{U}/{t}")); lr = [f for f in fs if f.endswith("_label_rank.mat")]; rg = [f for f in fs if f.endswith(".jpg")]
    assert len(lr) == len(rg), (t, len(lr), len(rg))
    for i in range(len(lr)):
        if i % 30 != 2: continue
        f = rg[i]; assert f.endswith("_rgb.jpg") and lr[i][:-len("_label_rank.mat")] == f[:-len("_rgb.jpg")], (t, lr[i], f)  # 이름만 맞춰 봄
        for act in AM[c]: S.append(dict(id=f"{f[:-8]}_{act}", image=f"{U}/{t}/{f}", trps=f"Find the part of the object in the center of the image that can {act}", group=t))  # A4 agent.py UMD 지시문 그대로 (사용자 2026-11-26)
SETS["testumd"] = S
NCH = {"test3doi": 4, "testumd": 8, "testra": 3}
for name, xs in SETS.items():
    assert len({x["id"] for x in xs}) == len(xs), name; assert all(tuple(x) == KEYS for x in xs), name  # 정답 · 물체 · 답 키 없음
    json.dump(xs, open(f"{OD}/{name}.json", "w"), ensure_ascii=False, indent=0)
    for k, ch in enumerate(chunks(xs, NCH[name]), 1): json.dump(ch, open(f"{OD}/{name}_{k}.json", "w"), ensure_ascii=False, indent=0)
    print("TP_BUNDLE", name, "쌍", len(xs), "사진 파일", len({x["image"] for x in xs}), "있음", sum(os.path.exists(p) for p in {x["image"] for x in xs}), "조각", [len(c) for c in chunks(xs, NCH[name])], flush=True)
print("TP_BUNDLE_DONE", flush=True)
