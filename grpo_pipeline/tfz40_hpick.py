"""design_tfgrpo.md §40.3: 미사용 검증 판정 1 단계 끝 — 최종 고름 (정답 없이, CPU, env ipeval, cwd $P/ipe).
규칙 = 지금 방식 A + N2-4 (tfz37_umdempty.pick 과 같은 함수, cid 를 돌려줌; 기본 있음 → 기본 대 J2 1 위 두 순서 모두 이기면 바꿈, 기본 없음 → 참가 앞 4 개 리그전 lp 합, 같으면 J2 순위).
함께 저장 (채점 단계에서 같은 사진의 비교 줄로): keep = 기본 (없으면 cid 가장 작은 보기, 보기 없으면 빈 마스크) · J2 = J2 고름 · a_only = 규칙 A 만 (기본 없음 = J2, §39.3 의 A + N0; §41 표 줄).
--mode hold   : 가짜 태그 h40<벤치> → $P/test_pools/<풀>/final40.json. 찍는 것 = 개수만 (사진 · 고름 있음 · 빈 마스크 · 묻지 않은 쌍 0 인지).
--mode test   : (§41) test 풀 조각 (--pool test3doi_1 …) → 가짜 태그 t41_<풀> → $P/test_pools/<풀>/final41.json (같은 고름, 정답 없음).
--mode devchk : 가짜 태그 h40c<벤치> 의 J2 · 참가 · 물음 · 최종 고름이 개발용 기록 (run_J2k5/val_3 · vcheck36/part_dev · ask_dev) 과 같은지 (사진마다). 개발용이라 정답 기록을 봐도 되지만 여기서는 고름만 대조.
python grpo_pipeline/tfz40_hpick.py --bench B --mode hold|devchk → H40PICK / H40CHK 줄"""
import json, os, sys, collections, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True, choices=["tfz2", "tfz4umd", "tfz3ra"]); ap.add_argument("--mode", required=True, choices=["hold", "devchk", "test"]); ap.add_argument("--pool", default=""); a = ap.parse_args()
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); B = a.bench; HOLD = {"tfz2": "test3doi_hold", "tfz4umd": "testumd_hold", "tfz3ra": "testra_hold"}[B]
J = lambda p: json.load(open(p))
def pos(r, c): return [p["cid"] for p in r["parts"]].index(c)
def rec_of(AS, r, x, y): return (AS[f"{r['id']}|{x}|{y}"], True) if pos(r, x) < pos(r, y) else (AS[f"{r['id']}|{y}|{x}"], False)
def beats2(AS, r, ch, df):
    v, xf = rec_of(AS, r, df, ch); return (v["o1"]["pick"] == "B" and v["o2"]["pick"] == "A") if xf else (v["o1"]["pick"] == "A" and v["o2"]["pick"] == "B")
def lpsum(AS, r, u, w):
    v, uf = rec_of(AS, r, u, w); return (v["o1"]["lpA"] - v["o1"]["lpB"]) + (v["o2"]["lpB"] - v["o2"]["lpA"]) if uf else (v["o1"]["lpB"] - v["o1"]["lpA"]) + (v["o2"]["lpA"] - v["o2"]["lpB"])
def rank(r): return {c: n for n, c in enumerate(r["j2_order"])}
def league(AS, r, cs):
    rk = rank(r); w = collections.Counter()
    for x in range(len(cs)):
        for y in range(x + 1, len(cs)):
            u, v_ = cs[x], cs[y]; s = lpsum(AS, r, u, v_); win = u if s > 0 else (v_ if s < 0 else min(u, v_, key=lambda c: rk[c])); w[win] += 1
    return min(cs, key=lambda c: (-w[c], rk[c]))
def others(r): return [p["cid"] for p in r["parts"] if p["cid"] != r["default"]]
def pick(AS, r, nod="N2-4"):  # tfz37_umdempty.pick 과 같음 → cid · "J2" · None (빈 마스크)
    if r["default"] is not None:
        d = r["default"]
        if r["j2_pick"] is None: return "J2"
        if not r["j2_order"] or r["j2_order"][0] not in others(r): return d
        c = r["j2_order"][0]; return c if beats2(AS, r, c, d) else d
    if not r["cands"]: return None
    if nod == "N0": return "J2"
    top = [p["cid"] for p in r["parts"]][:4]; return top[0] if len(top) == 1 else league(AS, r, top)
def keep(r): return r["default"] if r["default"] is not None else (min(int(c) for c in r["cands"]) if r["cands"] else None)
def run(tag):
    VD = f"{P}/out/{tag}/vcheck36"; PT = J(f"{VD}/part_dev.json"); AS = J(f"{VD}/ask_dev.json") if os.path.exists(f"{VD}/ask_dev.json") else {}; out = {}; miss = 0
    for r in PT:
        try: f = pick(AS, r)
        except KeyError: f = "MISSING"; miss += 1
        try: fa = pick(AS, r, "N0")
        except KeyError: fa = "MISSING"
        out[r["id"]] = dict(final=f, a_only=fa, keep=keep(r), j2=r["j2_pick"], default=r["default"], j2_order=r["j2_order"], parts=[p["cid"] for p in r["parts"]],
                            pool_idx={c: v["pool_idx"] for c, v in r["cands"].items()})
    return out, miss, PT, AS
if a.mode in ("hold", "test"):
    if a.mode == "test": assert a.pool.startswith({"tfz2": "test3doi_", "tfz4umd": "testumd_", "tfz3ra": "testra_"}[B]) and not a.pool.endswith("_hold"), a.pool; HOLD = a.pool
    FN = "final40" if a.mode == "hold" else "final41"
    out, miss, PT, AS = run(f"h40{B}" if a.mode == "hold" else f"t41_{HOLD}"); fo = f"{P}/test_pools/{HOLD}/{FN}.json" if not miss else f"{P}/test_pools/{HOLD}/{FN}_incomplete.json"  # 묻지 않은 쌍이 있으면 final40.json 을 안 씀 (잡이 "끝" 으로 건너뛰지 않게)
    json.dump(dict(bench=B, pool=HOLD, rule="A + N2-4", rows=out), open(fo, "w"), ensure_ascii=False)
    print("H40PICK", json.dumps(dict(bench=B, n=len(out), with_pick=sum(isinstance(x["final"], int) for x in out.values()), empty=sum(x["final"] is None for x in out.values()), missing_pairs=miss, out=fo)), flush=True)
    if miss: sys.exit(3)
else:
    out, miss, PT, AS = run(f"h40c{B}"); OB = f"{P}/out/{B}"; V3 = J(f"{OB}/run_J2k5/val_3.json"); PD = {r["id"]: r for r in J(f"{OB}/vcheck36/part_dev.json")}; AD = J(f"{OB}/vcheck36/ask_dev.json")
    NV = J(f"{P}/out/h40c{B}/run_J2k5/val_3.json"); bad = collections.defaultdict(list); dlp = 0.0; nk = 0
    for r in PT:
        i = r["id"]; o, n = V3[i], NV[i]
        if (o["pick"], o["how"], o.get("votes")) != (n["pick"], n["how"], n.get("votes")): bad["j2_pick"].append(i)
        for x, y in zip(o["runs"], n["runs"]):
            if x["cid"] != y["cid"]: bad["j2_run_cid"].append(f"{i}|{x['k']}")
            for c in x.get("lp") or {}: dlp = max(dlp, abs(x["lp"][c] - (y.get("lp") or {}).get(c, 99)))
        q = PD[i]
        if ([p["cid"] for p in q["parts"]], q["j2_order"], q["default"]) != ([p["cid"] for p in r["parts"]], r["j2_order"], r["default"]): bad["parts"].append(i)
        for k, v in AS.items():
            if k.startswith(i + "|") and k in AD:
                nk += 1
                if (v["o1"]["pick"], v["o2"]["pick"]) != (AD[k]["o1"]["pick"], AD[k]["o2"]["pick"]): bad["ask_pick"].append(k)
        try: f0 = pick(AD, q)
        except KeyError: f0 = "MISSING"
        if f0 != out[i]["final"]: bad["final"].append(i)
    R = dict(bench=B, n=len(PT), j2_lp_maxdiff=round(dlp, 4), asked_keys_compared=nk, missing_pairs=miss, **{k: len(v) for k, v in bad.items()}, examples={k: v[:5] for k, v in bad.items()})
    json.dump(R, open(f"{P}/out/h40c{B}/devchk40.json", "w"), ensure_ascii=False, indent=1); print("H40CHK", json.dumps(R, ensure_ascii=False), flush=True)
    ok = len(bad["final"]) <= 1 and len(bad["j2_pick"]) <= 1 and len(bad["parts"]) <= 1 and miss == 0
    print("H40CHK_" + ("OK" if ok else "FAIL"), flush=True); sys.exit(0 if ok else 4)
