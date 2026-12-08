"""design_tfgrpo.md §40.3: 미사용 검증 판정 2 단계 = 채점 (**정답을 엶 — 사용자가 "최종 판정" 을 말한 뒤에만**). CPU, env ipeval, cwd $P/ipe.
문 (둘 다 있어야 함): 환경 H40_SCORE_OK=1 과 표시 파일 $P/tmp/h40_score_ok (사용자 지시 뒤에만 만듦). 없으면 정답 경로를 만들기 전에 멈춤.
정답 (개발용과 같은 셈, tfz_prep.py L21 · L25–27 · L163–166): 풀 마스크 (pool/<id>.npz, shape H×W) vs 정답을 H×W 로 NEAREST 맞춤, IoU = I / (U + 1e-5), 둘 다 비면 1.
  3DOI  = ragnet2_holdout 의 zip_mask (RAGNet data.zip 안 jpg, > 0) · UMD = umd_holdout 의 gt (.mat) gt_label[:, :, action_index] == 1 · ReasonAff = train_new[idx]["mask"] (> 0, 첫 채널).
줄 (§41, 사용자 2026-11-28): v1 (기본 후보, 없으면 빈 마스크 — tfz_prep v1 과 같음) · 기본 유지 (keep = 기본, 없으면 cid 가장 작은 보기, 보기 없으면 빈 마스크) · J2 단독 · 규칙 A 만 (A + N0, 기본 없음 = J2) · 확정 방식 (A + N2-4) · 표 최고 (상한, 참고).
  줄마다 층별 평균 · 기본 유지 대비 차 [영상 단위 95 %] · 되찾음 / 잃음 (기본 유지 대비, 0.5).
멈춤 규칙 (§41, 결과 보기 전 고정): 확정 방식 − 기본 유지 전체 차의 구간 상한 < 0 이면 stop=True (잡이 세 벤치마크를 모아 test 예측 문을 안 엶).
기준 (§31.5 / §30.19-7 그대로, 최종 − 기본 유지): (1) 전체 차 영상 단위 95 % 하한 > 0 (붓스트랩 2,000, seed 0, group) · (2) 어려운 층 차 ≥ −0.01 (3DOI 부위 · UMD 기능 · ReasonAff 쓰기) · (3) 기본이 맞던 (≥ 0.5) 사진 중 잃음 ≤ 10.
층: 3DOI 부위 / 물체 전체 (tfy_fmt.tool(object) == handle → 부위, 개발용 photo.json 과 같은 정의; 묶음 stratum 과 다른 수도 적음) · UMD 잡기 / 기능 (tfz_ds.UMD_COARSE) + 빈 정답 / 정답 있음 ·
    ReasonAff 잡기 / 쓰기 (tfz_ds.RA_HOLD) + 설계 묶음과 지시문이 안 겹치는 행 (testra_hold_nooverlap_ids.json no_overlap, 138 예상) 따로 표.
python grpo_pipeline/tfz40_score.py --bench B → out/tfz37/score40_<B>.json, H40SCORE 줄"""
import json, os, sys, io, re, zipfile, collections, argparse, numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True, choices=["tfz2", "tfz4umd", "tfz3ra"]); a = ap.parse_args()
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); B = a.bench
if not (os.environ.get("H40_SCORE_OK") == "1" and os.path.exists(f"{P}/tmp/h40_score_ok")): print("H40SCORE_LOCKED 사용자 지시 표시 없음 — 정답 안 엶", flush=True); sys.exit(9)
sys.path.insert(0, "grpo_pipeline"); import tfz_ds, tfy_fmt
HOLD = {"tfz2": "test3doi_hold", "tfz4umd": "testumd_hold", "tfz3ra": "testra_hold"}[B]; TB = f"{P}/out/tfx/bundles"; NB = os.environ.get("H40_NAS", os.environ["DATA_ROOT"])
J = lambda p: json.load(open(p)); FIN = J(f"{P}/test_pools/{HOLD}/final40.json")["rows"]
def rag(m, g): I, U = int(np.logical_and(m, g).sum()), int(np.logical_or(m, g).sum()); return 1.0 if U == 0 else I / (U + 1e-5)
def rz(m, H, W): return m if m.shape == (H, W) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
def unp(x, H, W): return np.unpackbits(x, axis=-1)[..., :W].astype(bool) if x.size else np.zeros((0, H, W), bool)
def img2(a): a = np.array(a); return (a[..., 0] if a.ndim == 3 else a) > 0
if B == "tfz2":
    SB = {s["id"]: s for s in J(f"{TB}/ragnet2_holdout.json")}; Z = zipfile.ZipFile(f"{NB}/ragnet/data.zip")
    def gt_of(i): return img2(Image.open(io.BytesIO(Z.read(re.sub("/+", "/", SB[i]["zip_mask"].lstrip("./"))))))
    def strata(i, g): return ["part" if tfy_fmt.tool(SB[i]["object"]) == "handle" else "whole"]
    HARD = "part"
elif B == "tfz4umd":
    import scipy.io
    SB = {s["id"]: s for s in J(f"{TB}/umd_holdout.json")}
    def gt_of(i): return scipy.io.loadmat(SB[i]["gt"])["gt_label"][:, :, int(SB[i]["action_index"])] == 1
    def strata(i, g): return [tfz_ds.UMD_COARSE.get(SB[i]["action"], "other"), "빈 정답" if not g.any() else "정답 있음"]
    HARD = "function"
else:
    from datasets import load_from_disk
    SB = {s["id"]: s for s in J(f"{TB}/ra_holdout.json")}; DR = load_from_disk(f"{NB}/reasonaff/train_new")["train"]
    NO = set(J(f"{P}/test_pools/bundles/testra_hold_nooverlap_ids.json")["no_overlap"])
    def gt_of(i):
        r = DR[SB[i]["idx"]]; assert f"ra_{r['id']}" == i, i; return img2(r["mask"])
    def strata(i, g): return ["hold-type" if SB[i]["aff_name"] in tfz_ds.RA_HOLD else "use-type"] + (["안 겹침"] if i in NO else [])
    HARD = "use-type"
assert set(FIN) <= set(SB), "고름 기록에 묶음에 없는 id"
rows = {}; smis = 0
for i, f in sorted(FIN.items()):
    z = np.load(f"{P}/out/{HOLD}/pool/{i}.npz"); H, W = [int(v) for v in z["shape"]]; M = unp(z["masks"], H, W); g = rz(gt_of(i), H, W)
    io_ = {c: rag(M[int(k)], g) for c, k in f["pool_idx"].items()}; emp = rag(np.zeros((H, W), bool), g)
    val = lambda c: emp if c is None else io_[str(c)]
    assert f["final"] != "MISSING" and f.get("a_only") != "MISSING", i
    res = lambda c: val(f["j2"] if c == "J2" else c)
    rows[i] = dict(v1=val(f["default"]), keep=val(f["keep"]), j2=val(f["j2"]), a_only=res(f["a_only"]), final=res(f["final"]), upper=max(list(io_.values()) or [emp]),
                   st=strata(i, g), group=SB[i]["group"], has_default=f["default"] is not None, empty_gt=not g.any())
    if B == "tfz2": smis += (SB[i].get("stratum") or rows[i]["st"][0]) != rows[i]["st"][0]
ids = sorted(rows); GR = collections.defaultdict(list); [GR[rows[i]["group"]].append(i) for i in ids]
SUBS = ["all"] + sorted({s for i in ids for s in rows[i]["st"]}); inS = lambda i, s: s == "all" or s in rows[i]["st"]
ROWS = ("v1", "keep", "j2", "a_only", "final", "upper")
def mean(xs): return round(float(np.mean(xs)), 4) if len(xs) else None
GK = sorted(GR); rng = np.random.default_rng(0); DRAWS = [rng.choice(GK, len(GK)) for _ in range(2000)]  # 모든 줄 · 층이 같은 재표집 (seed 0)
def ci_d(k, s):
    vs = []
    for dr in DRAWS:
        xs = [i for g_ in dr for i in GR[g_] if inS(i, s)]
        if xs: vs.append(float(np.mean([rows[i][k] - rows[i]["keep"] for i in xs])))
    return [round(float(q), 4) for q in np.percentile(vs, [2.5, 97.5])] if vs else None
TAB = {}
for s in SUBS:
    S_ = [i for i in ids if inS(i, s)]; T_ = dict(n=len(S_), n_groups=len({rows[i]["group"] for i in S_}), n_keep_ok=sum(rows[i]["keep"] >= .5 for i in S_))
    for k in ROWS:
        T_[k] = dict(mean=mean([rows[i][k] for i in S_]))
        if k != "keep":
            T_[k].update(d=mean([rows[i][k] - rows[i]["keep"] for i in S_]), ci=ci_d(k, s), recovered=sum(rows[i]["keep"] < .5 <= rows[i][k] for i in S_), lost=sum(rows[i]["keep"] >= .5 > rows[i][k] for i in S_))
    TAB[s] = T_
def crit(all_, hard):
    F, Hh = TAB[all_]["final"], TAB[hard]["final"]; return {"1 전체 하한 > 0": F["ci"][0] > 0, f"2 {hard} 차 ≥ −0.01": Hh["d"] >= -0.01, "3 잃음 ≤ 10": F["lost"] <= 10}
CR = crit("all", HARD); STOP = TAB["all"]["final"]["ci"][1] < 0
OUT = dict(bench=B, pool=HOLD, n=len(ids), n_groups=len(GR), gpu_pick="A6000 (판단 모델 물음, tfz40_hold)", table=TAB, criteria=CR, pass_all=all(CR.values()), stop_rule_hit=STOP,
           stratum_mismatch_vs_bundle=smis if B == "tfz2" else None, rows=rows)
if B == "tfz3ra" and "안 겹침" in TAB:  # 참고: 겹치지 않는 행만으로 같은 기준 (어려운 층 = 그 안의 쓰기)
    NO_ = [i for i in ids if "안 겹침" in rows[i]["st"]]; nu = [i for i in NO_ if "use-type" in rows[i]["st"]]
    OUT["criteria_nooverlap_ref"] = {"n": len(NO_), "1 하한 > 0": TAB["안 겹침"]["final"]["ci"][0] > 0, "2 쓰기 차 ≥ −0.01": (mean([rows[i]["final"] - rows[i]["keep"] for i in nu]) or 0) >= -0.01, "n_use": len(nu), "3 잃음 ≤ 10": TAB["안 겹침"]["final"]["lost"] <= 10}
os.makedirs(f"{P}/out/tfz37", exist_ok=True); json.dump(OUT, open(f"{P}/out/tfz37/score40_{B}.json", "w"), ensure_ascii=False, indent=1)
print("H40SCORE", json.dumps({k: v for k, v in OUT.items() if k not in ("rows", "table")}, ensure_ascii=False), flush=True)
