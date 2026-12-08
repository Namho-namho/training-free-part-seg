"""design_tfgrpo.md §42.3 (사용자 2026-11-28 승인): test 채점용 영상 단위 묶음을 채점 전에, 정답을 보지 않고 고정 (CPU, env ipeval, cwd $P/ipe).
입력 = test_pools/bundles/{test3doi,testumd,testra}.json (정답 없는 입력 묶음: id · image · trps · group) 과 그 사진 파일만. 정답 파일 · 원본 기록은 안 엶.
규칙 (§42.3):
  3DOI  AR_<YouTube id 11 자>_…              → "AR:<YouTube id>"
        EK_<번호>_P<a>_<b>_frame_…            → "EK:P<a>_<b>" (EPIC-KITCHENS 영상)
        EK_frame_<번호> (영상 id 없음)          → 이 꼴끼리 축소본 묶기 → "EKu:<묶음 첫 id>" (안 묶이면 혼자)
        taskonomy_<건물>_point_…              → "TX:<건물>"
        그 밖                                 → "X:<id>" (혼자, 수를 적음)
  UMD   입력 묶음 group (도구 폴더) 그대로       → "U:<도구 폴더>"
  ReasonAff 600 장 전부 축소본 묶기            → "RA:<묶음 첫 id>"
축소본 묶기 = tfx_bundle.py (개발용 ReasonAff 묶음을 만든 코드) 와 같은 함수 · 같은 문턱: 사진 RGB → 회색 (cv2 RGB2GRAY) → 32×32 INTER_AREA float32,
  두 사진의 화소 차 절댓값 평균 < 12 이면 잇고 union-find (모든 쌍). 묶음 이름 = 묶음 안 가장 앞 (입력 순서) id.
출력 $P/test_pools/bundles/groups42.json = {규칙, 문턱, 벤치마크별 {id: 묶음}, 개수}. 이미 있으면 덮지 않음 (고정). python grpo_pipeline/tfz42_groups.py → GROUPS42 줄 (개수만)"""
import json, os, re, sys, collections, hashlib, numpy as np, cv2
from PIL import Image
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); BD = os.environ.get("G42_BD", f"{P}/test_pools/bundles"); OUTF = f"{BD}/groups42.json"; THR = 12.0
if os.path.exists(OUTF) and not os.environ.get("G42_FORCE"): print("GROUPS42 이미 있음 — 고정, 안 덮음", flush=True); sys.exit(0)
J = lambda f: json.load(open(f))
def th(p):  # tfx_bundle.th_arr 와 같음 (RGB → 회색 → 32×32 INTER_AREA)
    g = cv2.cvtColor(np.array(Image.open(p).convert("RGB")), cv2.COLOR_RGB2GRAY); return cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
def uf_groups(items, pref):  # items = [(id, image)], tfx_bundle 의 union-find 와 같은 셈 (i 와 i 뒤 모두 비교)
    if not items: return {}, 0
    A = np.stack([th(p) for _, p in items]); par = list(range(len(A)))
    def fd(u):
        while par[u] != u: par[u] = par[par[u]]; u = par[u]
        return u
    for i in range(len(A)):
        d = np.abs(A[i + 1:] - A[i][None]).mean(axis=(1, 2))
        for j in np.nonzero(d < THR)[0]: par[fd(i)] = fd(i + 1 + int(j))
    root = [fd(i) for i in range(len(A))]; first = {}
    for i, r in enumerate(root): first.setdefault(r, items[i][0])
    return {items[i][0]: f"{pref}:{first[root[i]]}" for i in range(len(A))}, len(A)
OUT = dict(rule="§42.3 (채점 전, 정답 안 봄)", thr=THR, thumb="RGB→회색 32×32 INTER_AREA, 화소 차 절댓값 평균 < 12, union-find (tfx_bundle 개발용 ReasonAff 와 같음)", group={}, counts={})
# 3DOI
X = J(f"{BD}/test3doi.json"); G = {}; ek_frame = []; src = collections.Counter()
for x in X:
    i = x["id"]; m = re.match(r"^\d{4}_AR_(.{11})_", i); e = re.match(r"^\d{4}_EK_(?:\d+_)?(P\d+_\d+)_frame_", i); t = re.match(r"^\d{4}_taskonomy_(.+?)_point_", i)
    if m: G[i] = f"AR:{m.group(1)}"; src["AR"] += 1
    elif e: G[i] = f"EK:{e.group(1)}"; src["EK 영상 id"] += 1
    elif re.match(r"^\d{4}_EK_frame_\d+$", i): ek_frame.append((i, x["image"])); src["EK 영상 id 없음"] += 1
    elif t: G[i] = f"TX:{t.group(1)}"; src["taskonomy"] += 1
    else: G[i] = f"X:{i}"; src["그 밖 (혼자)"] += 1
gu, _ = uf_groups(ek_frame, "EKu"); G.update(gu); assert set(G) == {x["id"] for x in X}
cu = collections.Counter(gu.values())
OUT["group"]["tfz2"] = G
OUT["counts"]["tfz2"] = dict(n=len(G), n_groups=len(set(G.values())), by_source=dict(src),
                              groups_by_source={k: len({g for g in G.values() if g.startswith(k + ":")}) for k in ("AR", "EK", "EKu", "TX", "X")},
                              ek_no_video_photos=len(ek_frame), ek_no_video_groups=len(cu), ek_no_video_joined_photos=sum(v for v in cu.values() if v > 1), ek_no_video_single=sum(v == 1 for v in cu.values()),
                              largest_group=max(collections.Counter(G.values()).values()))
# UMD
X = J(f"{BD}/testumd.json"); G = {x["id"]: f"U:{x['group']}" for x in X}; assert len(G) == len(X)
OUT["group"]["tfz4umd"] = G; OUT["counts"]["tfz4umd"] = dict(n=len(G), n_groups=len(set(G.values())), largest_group=max(collections.Counter(G.values()).values()))
# ReasonAff
X = J(f"{BD}/testra.json"); G, _ = uf_groups([(x["id"], x["image"]) for x in X], "RA"); assert len(G) == len(X)
c = collections.Counter(G.values())
OUT["group"]["tfz3ra"] = G; OUT["counts"]["tfz3ra"] = dict(n=len(G), n_groups=len(c), joined_photos=sum(v for v in c.values() if v > 1), single=sum(v == 1 for v in c.values()), largest_group=max(c.values()))
s = json.dumps(OUT, ensure_ascii=False, indent=1); open(OUTF, "w").write(s)
print("GROUPS42", json.dumps(dict(counts=OUT["counts"], sha256=hashlib.sha256(s.encode()).hexdigest()[:16]), ensure_ascii=False), flush=True)
