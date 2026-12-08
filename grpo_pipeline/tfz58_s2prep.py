"""design_tfgrpo.md §58-C3S (사용자 2026-12-03 "경험의 몫을 단계별로"): 단계별 경험 빼기 — 2 단계만 다시 돌릴 태그 폴더 만들기 (CPU, env ipeval, cwd $P/ipe). **정답 안 봄**.
1 단계 (tfz_gpu val J2) 는 2 단계 경험 L 을 안 씀 (L 은 tfz36_gpu --L 로만 들어감) → 1 단계 입력이 같은 조건의 1 단계 출력 · 2 단계 그림 (part_dev.json · vcheck36/dev) 을 그대로 씀:
  --cond z1 (1 단계 경험 · 유사 사례만 뺌, 2 단계 경험 있음): 1 단계 = z58z0 (lessons [] · cases {}) 의 part_dev.json, L = 확정 L (tfz58_prep.py LF 와 같은 파일).
  --cond z2 (2 단계 경험만 뺌, 1 단계 경험 · 사례 있음): 1 단계 = 확정 t41 의 part_dev.json, L = {"L": []} (tfz36_gpu.qof: 경험 문단 없음).
  --cond f5 (§58-사용자 결정 3: 확정 설정 그대로 2 단계만 A5000 에서 다시 — GPU 차이 없애기): 1 단계 = 확정 t41 의 part_dev.json, L = 확정 L.
폴더 = $P/test_pools/<조각>/z58<cond> (링크 $P/out/z58<cond>_<조각>): vcheck36/part_dev.json (출처 사본; 그림 경로는 출처 폴더 그대로) · L.json · MADE58.json. ask_dev.json 은 안 옮김 (2 단계를 새로 물음).
이미 있으면 같은지만 보고 안 덮음 (이어 하기). 출처 1 단계가 안 끝났으면 (final58 / final41 없음) 멈춤.
  --cond r1 | r2 (§58-RS, 12-04 저녁: 2 단계 경험을 seed 1 · 2 로 다시 쌓은 L): 1 단계 = 확정 t41 의 part_dev.json, L = out/tfz58/rs/<B>/s<k>/L.json (tfz58_rs.py). STOP (L 없음) 이면 멈춤.
python grpo_pipeline/tfz58_s2prep.py --cond z1|z2 --pool test3doi_1 → Z58S2PREP 줄"""
import json, os, hashlib, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--cond", required=True, choices=["z1", "z2", "f5", "r1", "r2"]); ap.add_argument("--pool", required=True); a = ap.parse_args()
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); PRE = {"test3doi": "tfz2", "testumd": "tfz4umd", "testra": "tfz3ra"}
B = PRE[a.pool.rsplit("_", 1)[0]]; assert not a.pool.endswith("_hold"), a.pool
LF = {"tfz2": f"{P}/out/tfz2/vcheck31/L.json", "tfz4umd": f"{P}/out/tfz4umd/vcheck36/aprime/L.json", "tfz3ra": f"{P}/out/tfz3ra/vcheck36/aprime/L.json"}  # tfz58_prep.py · tfz41_test.sh 23 줄과 같음
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]; J = lambda p: json.load(open(p))
TP = f"{P}/test_pools/{a.pool}"
if a.cond == "z1": SD, done = f"{TP}/z58z0", f"{TP}/z58z0/final58.json"; L = open(LF[B]).read(); Lsrc = LF[B]  # 확정 실행이 --L 로 준 파일 글자 그대로
elif a.cond == "z2": SD, done = f"{TP}/t41", f"{TP}/final41.json"; L = json.dumps({"L": []}); Lsrc = "빈 L"
elif a.cond == "f5": SD, done = f"{TP}/t41", f"{TP}/final41.json"; L = open(LF[B]).read(); Lsrc = LF[B]  # f5
else: Lsrc = f"{P}/out/tfz58/rs/{B}/s{a.cond[1]}/L.json"; assert os.path.exists(Lsrc), f"seed {a.cond[1]} L 없음: {Lsrc}"; SD, done = f"{TP}/t41", f"{TP}/final41.json"; L = open(Lsrc).read()  # §58-RS r1 · r2
assert os.path.exists(done), f"출처 1 단계가 안 끝남: {done}"
src_part = f"{SD}/vcheck36/part_dev.json"; PT = J(src_part)
assert all(c.get("iou") in (None, 0, 0.0) for r in PT for c in (r["cands"].values() if isinstance(r["cands"], dict) else r["cands"])), "part_dev 에 정답 iou 가 있음 — 멈춤"
miss = [p["img"] for r in PT for p in r["parts"] if not os.path.exists(p["img"])]; assert not miss, ("그림 없음", len(miss), miss[:3])
FD = f"{TP}/z58{a.cond}"; FT = f"z58{a.cond}_{a.pool}"; os.makedirs(f"{FD}/vcheck36", exist_ok=True)
def put(p, txt):
    if os.path.exists(p): assert open(p).read() == txt, f"{p} 가 이미 있고 다름"
    else: open(p + ".tmp", "w").write(txt); os.replace(p + ".tmp", p)
put(f"{FD}/vcheck36/part_dev.json", open(src_part).read()); put(f"{FD}/L.json", L)
ln = f"{P}/out/{FT}"
if os.path.islink(ln) and os.path.realpath(ln) != os.path.realpath(FD): os.remove(ln)
if not os.path.exists(ln): os.symlink(FD, ln)
assert os.path.realpath(ln) == os.path.realpath(FD), ln
n_need = sum(1 for r in PT if (r["default"] is not None and r["j2_pick"] is not None and r["j2_order"] and r["j2_order"][0] in [p["cid"] for p in r["parts"] if p["cid"] != r["default"]]) or (r["default"] is None and len(r["parts"]) > 1))
rec = dict(bench=B, pool=a.pool, cond=a.cond, tag=FT, dir=FD, stage1_src=os.path.realpath(SD), part_dev=sha(src_part), n=len(PT), L=sha(f"{FD}/L.json"), L_src=Lsrc, n_L=len(J(f"{FD}/L.json")["L"]), n_photos_need_stage2_approx=n_need)
json.dump(rec, open(f"{FD}/MADE58.json", "w"), ensure_ascii=False, indent=1); print("Z58S2PREP", json.dumps(rec, ensure_ascii=False), flush=True)
