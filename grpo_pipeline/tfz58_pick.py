"""design_tfgrpo.md §58-C3 · C4: 조건 태그의 최종 고름 (정답 없이, CPU, env ipeval, cwd $P/ipe). 규칙 = 확정 A + N2-4 — tfz40_hpick.py 의 함수를 글자 그대로 옮김 (그 파일은 불러오면 바로 실행돼서).
tfz40_hpick --mode test 는 test_pools/<조각>/final41.json (확정 결과) 에 쓰므로 쓰지 않음 → 이 파일은 조건 태그 폴더의 final58.json 에만 씀.
--check : 옮긴 함수로 확정 태그 t41_<조각> 을 다시 골라 final41.json 과 사진마다 같은지 (다르면 rc 4).
python grpo_pipeline/tfz58_pick.py --tag z58z0_test3doi_1 | --check --pool test3doi_1 → Z58PICK 줄"""
import json, os, sys, collections, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default=""); ap.add_argument("--pool", default=""); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
P = os.environ.get("T36_P", os.environ["AFF_ROOT"])
J = lambda p: json.load(open(p))
# ---- tfz40_hpick.py 16–37 줄 그대로 ----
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
def pick(AS, r, nod="N2-4"):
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
    return out, miss
# ---- 끝 ----
if a.check:
    out, miss = run(f"t41_{a.pool}"); ref = J(f"{P}/test_pools/{a.pool}/final41.json")["rows"]
    bad = [i for i in ref if i not in out or any(out[i][k] != ref[i][k] for k in ("final", "a_only", "keep", "j2", "default"))]
    print("Z58PICK_CHECK", json.dumps(dict(pool=a.pool, n=len(ref), n_out=len(out), diff=len(bad), missing=miss, ex=bad[:5])), flush=True); sys.exit(0 if not bad and len(out) == len(ref) else 4)
out, miss = run(a.tag); FD = os.path.realpath(f"{P}/out/{a.tag}"); fo = f"{FD}/final58.json" if not miss else f"{FD}/final58_incomplete.json"
json.dump(dict(tag=a.tag, rule="A + N2-4", rows=out), open(fo, "w"), ensure_ascii=False)
print("Z58PICK", json.dumps(dict(tag=a.tag, n=len(out), with_pick=sum(isinstance(x["final"], int) for x in out.values()), empty=sum(x["final"] is None for x in out.values()), missing_pairs=miss, out=fo)), flush=True)
sys.exit(3 if miss else 0)
