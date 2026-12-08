"""design_tfgrpo.md §40.3 (사용자 2026-11-27 "Rex · 충실도 점검 후속" 3): 미사용 검증 판정 1 단계 준비 — **정답 없이** (CPU, env ipeval, cwd $P/ipe).
개발용에 쓴 코드 (tfz_gpu.py val · tfz36_prep.py · tfz36_gpu.py) 를 **한 줄도 안 바꾸고** 돌리려고, 그 코드가 읽는 파일 꼴의 "가짜 태그" 폴더를 만듦:
  groups_val_J2k5.json = 판정할 표 (보기마다 iou · iou127 = 0.0 자리값 — 고름에 안 쓰이고 기록에만 들어감; 미사용 검증 표에는 원래 iou 가 없음을 확인)
  photo.json           = 사진마다 group · fmt 등 + 정답 칸 자리값 (empty_iou 0 · v1 0 …) — tfz_gpu 요약 줄 · tfz36_prep 이 키를 찾기 때문
  groups_exp_J2k5.json · diag_J2k5.json → 그 벤치마크 경험용 파일 링크 (풀어 본 사례 문장 임베딩 · 시작 때 읽기용; val 고름에는 경험용 정답이 안 쓰임)
  run_J2k5/lessons_3.json · cases_3.json = 그 벤치마크 J2 회차 3 경험 · 사례 사본 (sha256 적음) → tfz_gpu val --it 3 이 그대로 읽음
  pool → 판정할 풀 (pool/<id>.npz) 링크 (tfz36_prep 의 참가 후보 · 그림)
--src hold   : 미사용 검증 풀 (test3doi_hold · testumd_hold · testra_hold, tfz_testprep 출력 groups_test_J2k5 · photo_test) → 가짜 태그 h40<벤치> = $P/test_pools/<풀>/h40
--src test   : (§41) test 풀 조각 (--pool test3doi_1 …, tfz_testprep 출력 같은 꼴) → 가짜 태그 t41_<풀> = $P/test_pools/<풀>/t41 (hold 와 같은 assert)
--src devchk : 같은 길이 개발용과 같은 답을 내는지 보는 재현 점검 — 개발용 표 앞 N 개 (id 순) 의 iou 를 자리값으로 바꿔 같은 꼴 → 가짜 태그 h40c<벤치> = $P/tmp/h40c/<벤치>
python grpo_pipeline/tfz40_hprep.py --bench tfz2|tfz4umd|tfz3ra --src hold|devchk [--n 10] → H40PREP 줄 (개수만)"""
import json, os, shutil, hashlib, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True, choices=["tfz2", "tfz4umd", "tfz3ra"]); ap.add_argument("--src", required=True, choices=["hold", "devchk", "test"]); ap.add_argument("--n", type=int, default=10); ap.add_argument("--pool", default=""); a = ap.parse_args()
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); B = a.bench; OB = f"{P}/out/{B}"; HOLD = {"tfz2": "test3doi_hold", "tfz4umd": "testumd_hold", "tfz3ra": "testra_hold"}[B]
J = lambda p: json.load(open(p)); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
GTKEYS = ("tool", "v1", "v1_127", "final", "empty_iou", "empty_iou127", "gt_empty", "best", "ncand", "kinds", "obj_miss", "str_wrong", "ngt", "stratum", "stratum_coarse", "str_check")
if a.src == "test": assert a.pool.startswith({"tfz2": "test3doi_", "tfz4umd": "testumd_", "tfz3ra": "testra_"}[B]) and not a.pool.endswith("_hold"), a.pool
if a.src in ("hold", "test"):
    SO = f"{P}/out/{HOLD}" if a.src == "hold" else f"{P}/out/{a.pool}"; FT = f"h40{B}" if a.src == "hold" else f"t41_{a.pool}"; FD = f"{P}/test_pools/{HOLD}/h40" if a.src == "hold" else f"{P}/test_pools/{a.pool}/t41"
    G = J(f"{SO}/groups_test_J2k5.json"); PH0 = J(f"{SO}/photo_test.json"); POOL = f"{SO}/pool"
    assert all("iou" not in c and "iou127" not in c for g in G for c in g["cands"]), "미사용 검증 표에 iou 가 있음 — 멈춤"
    assert all(not (set(PH0[g["id"]]) & set(GTKEYS)) for g in G), "photo_test 에 정답 칸이 있음 — 멈춤"
else:
    FT = f"h40c{B}"; FD = f"{P}/tmp/h40c/{B}"; G = sorted(J(f"{OB}/groups_val_J2k5.json"), key=lambda g: g["id"])[:a.n]; PH0 = J(f"{OB}/photo.json"); POOL = f"{OB}/pool"
os.makedirs(f"{FD}/run_J2k5", exist_ok=True)
G2 = []
for g in G:
    g = dict(g, cands=[{**{k: v for k, v in c.items() if k not in ("iou", "iou127", "default")}, "iou": 0.0, "iou127": 0.0} for c in g["cands"]]); G2.append(g)
PH = {}
for g in G2:
    p = PH0[g["id"]]; PH[g["id"]] = dict({k: v for k, v in p.items() if k not in GTKEYS and k != "pool"}, empty_iou=0.0, empty_iou127=0.0, v1=0.0, v1_127=0.0, gt_empty=False, stratum_coarse=None, tool=None)
json.dump(G2, open(f"{FD}/groups_val_J2k5.json", "w"), ensure_ascii=False); json.dump(PH, open(f"{FD}/photo.json", "w"), ensure_ascii=False)
for nm in ("groups_exp_J2k5.json", "diag_J2k5.json"):
    d = f"{FD}/{nm}"
    if os.path.islink(d) or os.path.exists(d): os.remove(d)
    os.symlink(f"{OB}/{nm}", d)
d = f"{FD}/pool"
if os.path.islink(d): os.remove(d)
if not os.path.exists(d): os.symlink(POOL, d)
for nm in ("lessons_3.json", "cases_3.json"): shutil.copyfile(f"{OB}/run_J2k5/{nm}", f"{FD}/run_J2k5/{nm}")
ln = f"{P}/out/{FT}"
if os.path.islink(ln) and os.path.realpath(ln) != os.path.realpath(FD): os.remove(ln)
if not os.path.exists(ln): os.symlink(FD, ln)
assert os.path.realpath(ln) == os.path.realpath(FD)
print("H40PREP", json.dumps(dict(bench=B, src=a.src, tag=FT, dir=FD, n=len(G2), with_cands=sum(bool(g["cands"]) for g in G2),
                                 lessons_3=sha(f"{FD}/run_J2k5/lessons_3.json"), cases_3=sha(f"{FD}/run_J2k5/cases_3.json"), n_lessons=len(J(f"{FD}/run_J2k5/lessons_3.json")))), flush=True)
