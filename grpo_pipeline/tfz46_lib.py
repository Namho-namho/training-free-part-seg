"""design_tfgrpo.md §46 test 채점 공용 (tfz46_score.py · tfz46_fig.py 가 import). 정답을 여는 함수 (gt_of) 는 문 (T46_SCORE_OK=1 + $P/tmp/t46_score_ok) 이 열렸을 때만 부름.
예측 마스크: 우리 줄 = test 조각 final41.json 의 cid → $P/out/<조각>/pool/<id>.npz (풀 해상도) · 비교군 = $P/test_pools/<조각>/base41/<id>.npz [b3, bpt, brex]
  · A4 = $P/a4test/out_g8/<b>/<폴더>/mask.png (탐욕 8192; 온도 0.7 = $P/a4test/out/<b>/…), 폴더 = 3DOI <id> · ReasonAff rat_<id> · UMD <프레임>_rgb_<행동> (A4 출력 규칙, a4t_prep.py).
정답 (§42.3 · bench_prep.py · tfx_bundle.py 와 같은 정의): 3DOI = 3doi_samples.json gt (jpg, 첫 채널 > 0; > 127 참고) · UMD = <프레임>_label_rank.mat gt_label[:, :, NUM[행동] − 1] == 1
  · ReasonAff = reasonaff_samples.json gt (png, > 0). 예측 크기가 다르면 정답 크기로 최근접 맞춤. IoU = I / (U + 1e-5), 둘 다 비면 1 (tfz40_score.rag)."""
import json, os, numpy as np
from PIL import Image
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); NB = os.environ.get("T46_NAS", os.environ["DATA_ROOT"])
BENCH = {"tfz2": dict(bund="test3doi", nch=4, a4="3doi", n=1012), "tfz4umd": dict(bund="testumd", nch=8, a4="umd", n=2004), "tfz3ra": dict(bund="testra", nch=3, a4="ra", n=600)}
MOCK = os.environ.get("T46_MOCK") == "1"  # 로컬 가짜 자료 시험에서만 (항목 수 · groups42 해시를 가짜 묶음 것으로); 서버 실행에서는 안 씀 (T46_PRECHECK 줄에 mock 칸)
G42_SHA = "49b743fbb6c89a39"
NUM = {"grasp": 1, "cut": 2, "scoop": 3, "contain": 4, "pound": 5, "support": 6, "wrap-grasp": 7}
J = lambda p: json.load(open(p))
def gate(): return os.environ.get("T46_SCORE_OK") == "1" and os.path.exists(f"{P}/tmp/t46_score_ok")
def bundle(B): return J(f"{P}/test_pools/bundles/{BENCH[B]['bund']}.json")
def umd_split(x): fr = os.path.basename(x["image"])[:-len("_rgb.jpg")]; return fr, x["id"][len(fr) + 1:]
def a4_dir(B, x):
    if B == "tfz2": return x["id"]
    if B == "tfz3ra": return f"rat_{x['id']}"
    fr, act = umd_split(x); return f"{fr}_rgb_{act}"
def a4_root(B, setting): return f"{P}/a4test/{'out_g8' if setting == 'g8' else 'out'}/{BENCH[B]['a4']}"
def a4_status(B, x, setting):
    d = f"{a4_root(B, setting)}/{a4_dir(B, x)}"
    return "mask" if os.path.exists(f"{d}/mask.png") else ("failed" if os.path.exists(f"{d}/FAILED.txt") else "missing")
def b2(a): a = np.array(a); return (a[..., 0] if a.ndim == 3 else a)
def a4_mask(B, x, setting):
    p = f"{a4_root(B, setting)}/{a4_dir(B, x)}/mask.png"; return (b2(Image.open(p)) > 0) if os.path.exists(p) else None
def chunk_of(B):  # id → 조각 이름
    out = {}
    for k in range(1, BENCH[B]["nch"] + 1):
        for x in J(f"{P}/test_pools/bundles/{BENCH[B]['bund']}_{k}.json"): out[x["id"]] = f"{BENCH[B]['bund']}_{k}"
    return out
def final41(B):
    R = {}
    for k in range(1, BENCH[B]["nch"] + 1): R.update(J(f"{P}/test_pools/{BENCH[B]['bund']}_{k}/final41.json")["rows"])
    return R
def unp(x, H, W): return np.unpackbits(x, axis=-1)[..., :W].astype(bool) if x.size else np.zeros((0, H, W), bool)
def ours_masks(ch, sid, f):  # → dict 줄 → 마스크 (풀 해상도); "J2" 는 J2 고름으로
    z = np.load(f"{P}/out/{ch}/pool/{sid}.npz"); H, W = [int(v) for v in z["shape"]]; M = unp(z["masks"], H, W); E = np.zeros((H, W), bool)
    def m(c):
        if c == "J2": c = f["j2"]
        return E if c is None else M[int(f["pool_idx"][str(c)])]
    return dict(v1=m(f["default"]), keep=m(f["keep"]), j2=m(f["j2"]), a_only=m(f["a_only"]), final=m(f["final"])), (H, W)
def base_masks(ch, sid):
    z = np.load(f"{P}/test_pools/{ch}/base41/{sid}.npz"); H, W = [int(v) for v in z["shape"]]; M = unp(z["masks"], H, W); nm = [str(v) for v in z["names"]]; return {k: M[i] for i, k in enumerate(nm)}
_S = {}
def samples(B):
    if B not in _S:
        if B == "tfz2": _S[B] = {x["id"]: x for x in J(f"{NB}/3doi/3doi_samples.json")}
        elif B == "tfz3ra":
            S = {x["id"]: x for x in J(f"{NB}/reasonaff/reasonaff_samples.json")}
            from datasets import load_from_disk
            d = load_from_disk(f"{NB}/reasonaff/test_new")["test"]; aff = dict(zip([str(v) for v in d["id"]], d["aff_name"]))
            for k in S: S[k]["aff_name"] = aff[k]
            _S[B] = S
        else: _S[B] = {}
    return _S[B]
def gt_of(B, x):  # → (GT > 0, GT > 127) — 문이 열렸을 때만
    assert gate(), "채점 문이 닫힘"
    if B == "tfz4umd":
        import scipy.io
        fr, act = umd_split(x); g = scipy.io.loadmat(x["image"].replace("_rgb.jpg", "_label_rank.mat"))["gt_label"][:, :, NUM[act] - 1] == 1; return g, g
    a = b2(Image.open(samples(B)[x["id"]]["gt"])); return a > 0, a > 127
def rz(m, H, W): return m if m.shape == (H, W) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
def strata(B, x, g):
    import tfz_ds, tfy_fmt
    if B == "tfz2": return ["part" if tfy_fmt.tool(samples(B)[x["id"]]["object"]) == "handle" else "whole"]
    if B == "tfz4umd": fr, act = umd_split(x); return [tfz_ds.UMD_COARSE.get(act, "other"), "빈 정답" if not g.any() else "정답 있음"]
    return ["hold-type" if samples(B)[x["id"]]["aff_name"] in tfz_ds.RA_HOLD else "use-type"]
