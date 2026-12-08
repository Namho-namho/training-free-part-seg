"""design_tfgrpo.md §12.1: InstructPart 학습 쪽 풀(data/pool_samples.json)을 지시문 틀 단위로 근거용 100 / 점수용 50 으로 나눔.
틀 = (원 사진 id ∪ 정규화 지시문) 연결 성분 (판단 모델 단계와 같은 정의). 성분 하나는 한쪽에만, 성분당 최대 5 장(근거용 6). 시범 20 장 자체는 점수용에서 뺌. seed 2 (0–49 중, 점수용 사진 중 근거용에 같은 범주가 3 장 이상 있는 수가 최대인 첫 seed. 정답 미사용). 정답 미사용."""
import json, re, random, collections, sys
P = json.load(open("data/pool_samples.json")); PL = {s["id"] for s in json.load(open(sys.argv[1]))}
def norm(t): return re.sub(r"[^a-z ]", "", t.lower()).strip()
par = {}
def f(x):
    while par.setdefault(x, x) != x: par[x] = par[par[x]]; x = par[x]
    return x
for s in P: par[f("I" + s["id"])] = f("M" + s["id"].split("-")[0]); par[f("I" + s["id"])] = f("T" + norm(s["trps"]))
C = collections.defaultdict(list)
for s in P: C[f("I" + s["id"])].append(s)
comps = sorted(C.values(), key=lambda v: v[0]["id"]); rng = random.Random(2); rng.shuffle(comps); CAP = 5
score, evid, sc_c, ev_c = [], [], 0, 0
for v in comps:
    v = sorted(v, key=lambda s: s["id"]); rng.shuffle(v)
    if len(score) < 50:
        take = [s for s in v if s["id"] not in PL][:CAP]; score += take; sc_c += 1
    elif len(evid) < 100: evid += v[:CAP + 1]; ev_c += 1
score, evid = score[:50], evid[:100]
assert not ({s["id"].split("-")[0] for s in score} & {s["id"].split("-")[0] for s in evid}) and not ({norm(s["trps"]) for s in score} & {norm(s["trps"]) for s in evid})
for name, S in (("evid", evid), ("score", score)):
    json.dump(S, open(f"out_tfe/{name}.json", "w"), indent=1, ensure_ascii=False)
print("점수용", len(score), "성분", sc_c, "| 근거용", len(evid), "성분", ev_c, "| 전체 성분", len(comps))
for name, S in (("근거용", evid), ("점수용", score)): print(name, collections.Counter(s["object"] for s in S).most_common(12))
