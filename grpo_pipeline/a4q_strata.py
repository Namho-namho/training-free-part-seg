"""A4-Agent (Qwen3.5, 장면 생성 없음) 새 확인용 200 — 어느 층에서 점수를 얻는지 (CPU 1, env ipeval, cwd $P/ipe). a4q_vs_keep.py 와 같은 정의 (기본 유지 · v1 · 영상 단위).
층 = 부위 (tool handle) 를 이름으로 '여닫는 물체' (서랍 · 문 · 냉장고 …, tfz_bundle3 ART 규칙) 와 '손잡이 물체' 로 나누고 + 물체 전체.
출력: out/a4/strata.json (층 · 아래층별 n · A4 · 기본 유지 · v1 · 차 · 영상 구간), figures/tfz2/a4q_strata.png (층별 사진마다 A4 vs 기본 유지 점그림), 아래층 예시판 a4q_sub_<층>.png"""
import json, os, re, random, collections, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
P = os.environ["AFF_ROOT"]; O = f"{P}/out/tfz2"
E = json.load(open(f"{P}/out/a4/evalq_full.json")); A = {r["id"]: r for r in E["rows"]}
PH = json.load(open(f"{O}/photo.json")); G = {g["id"]: g for g in json.load(open(f"{O}/groups_val_J2k5.json"))}
BV = {s["id"]: s for s in json.load(open(f"{P}/out/tfx/bundles/ragnet2_val.json"))}
ART = re.compile(r"door|drawer|microwave|oven|refrigerator|fridge|washing machine|wardrobe|cabinet|dishwasher|cupboard", re.I)
def objname(i):
    s = BV.get(i, {}); ph = PH[i]
    for k in ("obj", "object", "task_object_class"):
        if s.get(k): return s[k]
        if ph.get(k): return ph[k]
    return None
def keep(i):
    g = G[i]; dc = next((c for c in g["cands"] if "3" in c["srcs"]), None); cs = sorted(g["cands"], key=lambda c: c["cid"])
    return dc["iou"] if dc is not None else (cs[0]["iou"] if cs else PH[i]["empty_iou"])
ids = sorted(i for i in A if i in G); K = {i: keep(i) for i in ids}; V1 = {i: PH[i]["v1"] for i in ids}; A4 = {i: A[i]["iou"] for i in ids}
on = {i: objname(i) for i in ids}; print("A4Q_STRATA 물체 이름 있음", sum(v is not None for v in on.values()), "/", len(ids), "예", list(on.items())[:3], "photo 키", list(PH[ids[0]].keys())[:20], "bundle 키", list(BV.get(ids[0], {}).keys())[:20], flush=True)
sub = {i: ("물체 전체" if PH[i]["tool"] != "handle" else ("여닫는 물체" if on[i] and ART.search(on[i]) else ("손잡이 물체" if on[i] else "부위 (이름 없음)"))) for i in ids}
GR = collections.defaultdict(list); [GR[PH[i]["group"]].append(i) for i in ids]
def boot(f, B=2000):
    GK = sorted(GR); rng = np.random.default_rng(0); vs = []
    for _ in range(B):
        xs = [i for gk in rng.choice(GK, len(GK)) for i in GR[gk]]; v = f(xs)
        if v is not None: vs.append(v)
    return [round(float(x), 3) for x in np.percentile(vs, [2.5, 97.5])] if vs else None
OUT = {}
for nm, sel in [("전체", lambda i: True), ("부위", lambda i: PH[i]["tool"] == "handle")] + [(s_, (lambda s_: lambda i: sub[i] == s_)(s_)) for s_ in sorted(set(sub.values()))]:
    xs = [i for i in ids if sel(i)]
    if not xs: continue
    d = lambda ref: (lambda ys: float(np.mean([A4[i] - ref[i] for i in ys if sel(i)])) if any(sel(i) for i in ys) else None)
    OUT[nm] = dict(n=len(xs), videos=len({PH[i]["group"] for i in xs}), A4=round(float(np.mean([A4[i] for i in xs])), 3), keep=round(float(np.mean([K[i] for i in xs])), 3), v1=round(float(np.mean([V1[i] for i in xs])), 3),
                   d_keep=round(d(K)(xs), 3), ci_keep=boot(d(K)), d_v1=round(d(V1)(xs), 3), ci_v1=boot(d(V1)),
                   gain_keep=round(sum(A4[i] - K[i] for i in xs), 2), better=sum(A4[i] - K[i] > .05 for i in xs), worse=sum(A4[i] - K[i] < -.05 for i in xs))
json.dump(dict(rows={i: dict(st=sub[i], obj=on[i], a4=A4[i], keep=K[i], v1=V1[i]) for i in ids}, strata=OUT), open(f"{P}/out/a4/strata.json", "w"), ensure_ascii=False, indent=1)
print("A4Q_STRATA", json.dumps(OUT, ensure_ascii=False), flush=True)
os.makedirs("figures/tfz2", exist_ok=True)
fp = os.environ.get("VIZ_FONT")
if fp and os.path.exists(fp): from matplotlib import font_manager as fm; fm.fontManager.addfont(fp); plt.rcParams["font.family"] = fm.FontProperties(fname=fp).get_name()
SS = [s_ for s_ in ("여닫는 물체", "손잡이 물체", "부위 (이름 없음)", "물체 전체") if s_ in OUT]
fig, ax = plt.subplots(1, len(SS), figsize=(4.2 * len(SS), 4.4))
for a_, s_ in zip(np.atleast_1d(ax), SS):
    xs = [i for i in ids if sub[i] == s_]; a_.scatter([K[i] for i in xs], [A4[i] for i in xs], s=14, alpha=.7, color="#3b6fb6"); a_.plot([0, 1], [0, 1], color="#999", lw=1)
    o_ = OUT[s_]; a_.set_title(f"{s_}  n={o_['n']}\nA4 {o_['A4']:.3f} · 기본 유지 {o_['keep']:.3f} · 차 {o_['d_keep']:+.3f}", fontsize=10); a_.set_xlabel("기본 유지 IoU"); a_.set_ylabel("A4 IoU"); a_.set_xlim(-.02, 1.02); a_.set_ylim(-.02, 1.02)
fig.suptitle("A4-Agent (Qwen3.5) vs 기본 유지 — 새 확인용 200, 사진마다 (대각선 위 = A4 가 나음)", fontsize=11); fig.tight_layout(); fig.savefig("figures/tfz2/a4q_strata.png", dpi=110); print("A4Q_STRATA 그림 figures/tfz2/a4q_strata.png", flush=True)
