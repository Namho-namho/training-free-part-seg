"""design_tfgrpo.md §58-A2 (사용자 2026-12-02 "A-2", 결과 전 고정): 표시 · 물음 바꾸기, 개발용 (CPU 부분, env ipeval, cwd $P/ipe). 개발용이라 정답 봐도 됨.
a = j44c_<B> (확정 그대로, A5000). 개발용 코드 (tfz_gpu.py val · tfz36_prep.py · tfz36_gpu.py) 는 안 바꿈 — 그 코드가 읽는 태그 폴더만 만듦 (g · h 의 글 · 그림 바꿈은 tfz58_patch.py 가 실행 때만).
mode
  prep1 --cond b|c|d|e|f : 1 단계 조건 태그 out/a58<x>j_<B>. groups_val 표 글 (· 사례 표 글) 만 바꿈, 경험 (교훈 · 사례 고르기 · 사례 이유 글) 은 a 그대로.
        b 기본 표시 뺌: srcs 의 "3" → "3n" (tfz_gpu 22 줄이 표시를 안 붙임) + 사례 표의 " (default candidate)" 뺌.
        c 표시 옮김: 진짜 기본의 "3" → "3n", random.Random("a58c|" + id) 로 고른 기본 아닌 보기에 "3" 붙임 (기본 있고 보기 2 개 이상인 사진만). 사례 표 그대로.
        d " Found by N method(s)." 뺌 · e " (covers N% of the object)" 뺌 · f 이름 → "N1", "N2", … (cid 순서로 처음 나온 이름부터, 같은 이름 = 같은 기호). d · e · f 는 사례 표도 (사례 표는 줄 순서로 처음 나온 이름부터).
  prep2 --cond b..h : 2 단계 태그 out/a58<x>_<B> (원래 groups_val = 진짜 기본 · photo.json · pool) + run_J2k5/val_3.json.
        b–f = 1 단계 조건 태그 val_3 의 5 번 실행 그대로, J2 고름만 진짜 기본으로 다시 셈 (갈림 → 기본 규칙은 확정 파이프라인 규칙이라 표시와 떼어 둠; d · e · f 는 기록과 같아야 함 — 다르면 멈춤).
        g = a 의 vcheck36/part_dev.json 사본 (참가 · 그림 a 그대로, tfz36_prep 안 돎). h = a 의 val_3 사본 (tfz36_prep 은 확대 없는 그림으로, tfz58_patch.py h prep).
  seed --cond b..f : 2 단계 태그 ask_dev 에 a 의 A5000 물음 기록 (두 순서 열쇠) — tfz44_seed.py 와 같은 셈. 같은 (사진, 두 후보) = 같은 그림 · 같은 물음 · 같은 L. g · h 는 안 넣음.
  score : 조건마다 a 대비 → out/tfz58/a2_<B>.json, A58 줄. 최종 고름 = 확정 규칙 A + N2-4 (tfz44_score.pick 과 같은 함수), 값 = part_dev 후보 iou (빈 고름 → empty_iou, "J2" → j2_iou).
        J2 고름 바뀐 사진 · 최종 고름 바뀐 사진 · 최종 (와 J2 단독) IoU 짝 차 + 묶음 부트스트랩 (원래 part_dev group, 2,000 번 seed 0), 판정 d = 0.02 (v0 0).
        겨냥한 값 (실행 5 번 단위 비율을 사진마다 → 짝 차, 판정 d = 0.05): b 진짜 기본 고른 비율 · c 표시 붙은 후보 (c) vs 같은 후보 (a) = 표시 따라가기, 진짜 기본 c vs a ·
        d 방법 수 최대 후보 (최대가 모든 보기가 아닌 사진) · e 고른 후보 cover 평균 (판정 없이 값만) · f 고른 이름 분포 − 맞는 이름 분포 거리 (TVD, 상위 10 이름 + 그 밖) f − a ·
        g · h (필요한 쌍, 같은 쌍): A 고른 비율 · 두 순서 어긋난 쌍 비율 · 정확도 (IoU 차 > 0.05 인 쌍에서 두 순서 모두 더 나은 쪽) 와 유형별 · 유형 차 (ReasonAff 쓰기 − 잡기 등).
(12-04 더함, §58-A2m 사용자 "경험을 벤치마크 구분 없이 합쳐 써도 되는가", 진단용 · 확정 안 바꿈) m = 2 단계 경험 L 을 세 벤치마크 것을 합친 한 목록 (3DOI 5 → UMD 4 → ReasonAff 2 = 11 문장, from_ 도 같은 순서) 으로.
  prep2 --cond m = g 와 같이 a 의 part_dev 사본 + out/tfz58/L_merged58.json (모든 벤치마크 같은 파일). 2 단계는 필요한 쌍 전부 새로 (코드 안 바꾼 tfz36_gpu --L L_merged58). score 는 g · h 와 같은 셈.
(12-04 저녁 더함, §58-RS "2 단계 경험을 다시 쌓아도 같은 효과가 나오는가", 진단용 · 확정 안 바꿈) n = 빈 L (2 단계 경험 없음, out/tfz58/L_empty58.json) · r1 · r2 = tfz58_rs.py 가 seed 1 · 2 로 다시 쌓은 L
  (out/tfz58/rs/<B>/s<k>/L.json). prep2 = m 과 같이 a 의 part_dev 사본, 2 단계는 tfz36_gpu --L <파일> --need. score 는 g · h · m 과 같은 셈 + 사진별 최종 고름을 out/tfz58/a2picks_<B>.json 에 (tfz58_rsdev.py 가 읽음).
python grpo_pipeline/tfz58_a2.py prep1 --cond c --bench tfz2 → A58PREP1 줄 (나머지도 A58… 줄)"""
import json, os, re, sys, random, shutil, hashlib, argparse, collections, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["prep1", "prep2", "seed", "score"]); ap.add_argument("--cond", default=""); ap.add_argument("--bench", required=True, choices=["tfz2", "tfz4umd", "tfz3ra"]); a = ap.parse_args()
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); B = a.bench; OB = f"{P}/out/{B}"; AC = f"{P}/out/j44c_{B}"
J = lambda p: json.load(open(p)); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
def dump(o, p): json.dump(o, open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p)
def link(dst, src):
    if os.path.islink(dst) and os.path.realpath(dst) != os.path.realpath(src): os.remove(dst)
    if not os.path.lexists(dst): os.symlink(src, dst)
    assert os.path.realpath(dst) == os.path.realpath(src), dst
def put(p, obj):  # 이미 있으면 같은지만 (이어 하기), 없으면 씀
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    if os.path.exists(p): assert json.dumps(J(p), ensure_ascii=False, sort_keys=True) == s, f"{p} 가 이미 있고 다름"; return "있음"
    dump(obj, p); return "씀"
NEED = 3  # tfz_gpu NEED = (NV + 2) // 2, NV = 5
RX_D = re.compile(r" Found by \d+ methods?\."); RX_E = re.compile(r" \(covers \d+% of the object\)"); RX_M = re.compile(r"^(C\d+) \(default candidate\): ")
RX_NL = re.compile(r'^(C\d+(?: \(default candidate\))?: )"(.*?)"\. ')
def sym_map(names):
    m = {}
    for n in names: m.setdefault(n, f"N{len(m) + 1}")
    return m
def edit_case_table(x, t):
    lines = t.split("\n"); sm = None
    if x == "f":
        ms = [RX_NL.match(ln) for ln in lines]; assert all(ms), t; sm = sym_map([m.group(2) for m in ms])
    out = []
    for ln in lines:
        if x == "b": ln = RX_M.sub(r"\1: ", ln)
        elif x == "d": assert len(RX_D.findall(ln)) == 1, ln; ln = RX_D.sub("", ln)
        elif x == "e": ln = RX_E.sub("", ln)
        elif x == "f": m = RX_NL.match(ln); ln = m.group(1) + f'"{sm[m.group(2)]}". ' + ln[m.end():]
        out.append(ln)
    return "\n".join(out)
def j2_rule(runs, C, dc, PHi):  # tfz_gpu.py val 의 J2 고름 (다수 → 갈림이면 기본 → 최다 → k0) 그대로, dc = 진짜 기본
    cnt = collections.Counter(x["cid"] for x in runs if x["cid"] is not None); top = cnt.most_common()
    if top and top[0][1] >= NEED: pk, how = top[0][0], "다수"
    elif dc is not None: pk, how = dc, "갈림→기본"
    elif top and (len(top) == 1 or top[0][1] > top[1][1]): pk, how = top[0][0], "갈림→최다(기본 없음)"
    else: pk, how = runs[0]["cid"], "갈림→k0(기본 없음)"
    return dict(pick=pk, how=how, iou=C[pk]["iou"] if pk is not None else PHi["empty_iou"], iou127=(C[pk].get("iou127") if pk is not None else PHi.get("empty_iou127")), is_default=pk is not None and pk == dc)

if a.mode == "prep1":
    x = a.cond; assert x in ("b", "c", "d", "e", "f"), x
    T = f"a58{x}j_{B}"; D = f"{P}/out/{T}"; os.makedirs(f"{D}/run_J2k5", exist_ok=True)
    G = J(f"{AC}/groups_val_J2k5.json"); C3 = J(f"{AC}/run_J2k5/cases_3.json")
    assert all("(default candidate)" not in c["desc"] for g in G for c in g["cands"]), "표 글에 이미 기본 표시가 있음"
    rec = dict(cond=x, bench=B, tag=T, n=len(G), n_default=0, n_movable=0, changed_desc=0, moved={}, case_tables=len(C3), case_tables_changed=0)
    for g in G:
        cs = sorted(g["cands"], key=lambda c: c["cid"]); ds = [c for c in cs if "3" in c["srcs"]]; assert len(ds) <= 1, g["id"]; dc = ds[0] if ds else None; rec["n_default"] += dc is not None; rec["n_movable"] += dc is not None and len(cs) > 1
        if x in ("b", "c") and dc is not None:
            if x == "b" or len(cs) > 1: dc["srcs"] = ["3n" if s == "3" else s for s in dc["srcs"]]
            if x == "c" and len(cs) > 1:
                nc = random.Random(f"a58c|{g['id']}").choice([c for c in cs if c is not dc]); nc["srcs"] = nc["srcs"] + ["3"]; rec["moved"][g["id"]] = [dc["cid"], nc["cid"]]
        if x in ("d", "e", "f"):
            sm = sym_map([c["name"] for c in cs]) if x == "f" else None
            for c in cs:
                d0 = c["desc"]
                if x == "d": assert len(RX_D.findall(d0)) == 1, d0; c["desc"] = RX_D.sub("", d0)
                elif x == "e": c["desc"] = RX_E.sub("", d0)
                else: h = f'C{c["cid"]}: "{c["name"]}". '; assert d0.startswith(h), (d0, h); c["desc"] = f'C{c["cid"]}: "{sm[c["name"]]}". ' + d0[len(h):]
                rec["changed_desc"] += c["desc"] != d0
    C3n = json.loads(json.dumps(C3))
    if x in ("b", "d", "e", "f"):
        for k, c in C3n.items(): t0 = c["table"]; c["table"] = edit_case_table(x, t0); rec["case_tables_changed"] += c["table"] != t0
    rec["write"] = dict(groups=put(f"{D}/groups_val_J2k5.json", G), cases=put(f"{D}/run_J2k5/cases_3.json", C3n), lessons=put(f"{D}/run_J2k5/lessons_3.json", J(f"{AC}/run_J2k5/lessons_3.json")), photo=put(f"{D}/photo.json", J(f"{AC}/photo.json")))
    for nm in ("groups_exp_J2k5.json", "diag_J2k5.json", "pool"): link(f"{D}/{nm}", os.path.realpath(f"{OB}/{nm}"))
    if x == "c": assert len(rec["moved"]) == rec["n_movable"] > 0 and all(next(c["cid"] for c in GG["cands"] if "3" in c["srcs"]) == rec["moved"][GG["id"]][1] for GG in G if GG["id"] in rec["moved"]), "옮김 점검 실패"
    if x == "b": assert not any("3" in c["srcs"] for g in G for c in g["cands"])
    if x in ("d", "e", "f"): assert rec["changed_desc"] > 0
    if x in ("b", "d", "f"): assert rec["case_tables_changed"] > 0 or not C3
    rec["sha"] = dict(groups=sha(f"{D}/groups_val_J2k5.json"), cases=sha(f"{D}/run_J2k5/cases_3.json"), lessons=sha(f"{D}/run_J2k5/lessons_3.json"))
    ex = next((c["desc"] for g in G for c in g["cands"]), ""); dump(rec, f"{D}/MADE58A.json")
    print("A58PREP1", json.dumps({k: (len(v) if k == "moved" else v) for k, v in rec.items()}, ensure_ascii=False), "예", ex[:160], flush=True)

elif a.mode == "prep2":
    x = a.cond; assert x in ("b", "c", "d", "e", "f", "g", "h", "m", "n", "r1", "r2"), x
    T = f"a58{x}_{B}"; D = f"{P}/out/{T}"; os.makedirs(f"{D}/run_J2k5", exist_ok=True); os.makedirs(f"{D}/vcheck36", exist_ok=True); rec = dict(cond=x, bench=B, tag=T)
    if x in ("g", "m", "n", "r1", "r2"):
        rec["part_dev"] = put(f"{D}/vcheck36/part_dev.json", J(f"{AC}/vcheck36/part_dev.json"))
        if x == "n": os.makedirs(f"{P}/out/tfz58", exist_ok=True); rec["L_empty"] = put(f"{P}/out/tfz58/L_empty58.json", {"L": []})  # §58-RS: 2 단계 경험 없음 (tfz36_gpu.qof 경험 문단 없음)
        if x in ("r1", "r2"):
            LP = f"{P}/out/tfz58/rs/{B}/s{x[1]}/L.json"; assert os.path.exists(LP), f"seed {x[1]} L 없음 (쌓기 안 끝남 또는 STOP): {LP}"; rec["L_rs"] = LP; rec["L_rs_sha"] = sha(LP); rec["n_L"] = len(J(LP)["L"])
        if x == "m":  # 합친 L: a58.sh Lof 와 같은 세 파일을 3DOI → UMD → ReasonAff 순서로 이어 붙임
            LS = [J(f) for f in (f"{P}/out/tfz2/vcheck31/L.json", f"{P}/out/tfz4umd/vcheck36/aprime/L.json", f"{P}/out/tfz3ra/vcheck36/aprime/L.json")]
            LM = dict(L=[t for l in LS for t in l["L"]], from_=[t for l in LS for t in l.get("from_", [None] * len(l["L"]))], parts=[len(l["L"]) for l in LS])
            assert LM["parts"] == [5, 4, 2] and len(set(LM["L"])) == 11, LM["parts"]; os.makedirs(f"{P}/out/tfz58", exist_ok=True)
            rec["L_merged"] = put(f"{P}/out/tfz58/L_merged58.json", LM); rec["L_merged_sha"] = sha(f"{P}/out/tfz58/L_merged58.json")
    else:
        G = J(f"{AC}/groups_val_J2k5.json"); PH = J(f"{AC}/photo.json")
        rec["groups"] = put(f"{D}/groups_val_J2k5.json", G); rec["photo"] = put(f"{D}/photo.json", PH)
        for nm in ("groups_exp_J2k5.json", "diag_J2k5.json", "pool"): link(f"{D}/{nm}", os.path.realpath(f"{OB}/{nm}"))
        if x == "h": V = J(f"{AC}/run_J2k5/val_3.json")
        else:
            src = f"{P}/out/a58{x}j_{B}/run_J2k5/val_3.json"; V = J(src); GG = {g["id"]: g for g in G}; assert set(V) == set(GG), "1 단계 기록이 다 안 끝남"; chg = []
            for i, r in V.items():
                g = GG[i]
                if not g["cands"] or not r["runs"]: continue
                C = {c["cid"]: c for c in g["cands"]}; dc = next((c["cid"] for c in g["cands"] if "3" in c["srcs"]), None); nw = j2_rule(r["runs"], C, dc, PH[i])
                if any(r.get(k) != v for k, v in nw.items()): chg.append(i); r["cond_pick"] = r["pick"]; r["cond_how"] = r["how"]; r.update(nw)
            rec["recomputed"] = len(chg); rec["recomputed_ex"] = chg[:5]; rec["pick_changed"] = sum(V[i]["pick"] != V[i]["cond_pick"] for i in chg)  # 기록 고침 (is_default 깃발 포함) 중 고름이 바뀐 수
            if x in ("d", "e", "f"): assert not chg, f"표시를 안 바꾼 조건인데 J2 고름 다시 셈이 다름 {chg[:5]}"
        rec["val_3"] = put(f"{D}/run_J2k5/val_3.json", V)
    dump(rec, f"{D}/MADE58A.json"); print("A58PREP2", json.dumps(rec, ensure_ascii=False), flush=True)

elif a.mode == "seed":
    x = a.cond; assert x in ("b", "c", "d", "e", "f"), x
    FO = f"{P}/out/a58{x}_{B}/vcheck36/ask_dev.json"; SRC = J(f"{AC}/vcheck36/ask_dev.json"); OUT = J(FO) if os.path.exists(FO) else {}; n0 = len(OUT); add = 0
    for k, v in SRC.items():  # tfz44_seed.py 와 같음
        i, u, w = k.rsplit("|", 2); ks = f"{i}|{w}|{u}"
        if k not in OUT: OUT[k] = v; add += 1
        if ks not in OUT: OUT[ks] = dict(o1=v["o2"], o2=v["o1"]); add += 1
    dump(OUT, FO); print("A58SEED", json.dumps(dict(bench=B, cond=x, src_keys=len(SRC), had=n0, added=add, now=len(OUT))), flush=True)

else:  # score
    sys.path.insert(0, "grpo_pipeline"); import tfz58_lib as L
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
    def pick(AS, r):  # tfz44_score.pick (= tfz40_hpick.pick, N2-4) 그대로
        if r["default"] is not None:
            d = r["default"]
            if r["j2_pick"] is None: return "J2"
            if not r["j2_order"] or r["j2_order"][0] not in others(r): return d
            c = r["j2_order"][0]; return c if beats2(AS, r, c, d) else d
        if not r["cands"]: return None
        top = [p["cid"] for p in r["parts"]][:4]; return top[0] if len(top) == 1 else league(AS, r, top)
    def val(r, c): return r["j2_iou"] if c == "J2" else (r["cands"][str(c)]["iou"] if c is not None else r["empty_iou"])
    def need_pairs(rec, cs):  # tfz36_gpu.need_pairs 그대로
        if rec["default"] is not None:
            oth = [c for c in cs if c != rec["default"]]
            if rec["j2_pick"] is None or not rec["j2_order"] or rec["j2_order"][0] not in oth: return []
            x, y = rec["default"], rec["j2_order"][0]; return [(x, y) if cs.index(x) < cs.index(y) else (y, x)]
        if not rec["cands"]: return []
        t = cs[:4]; return [(t[x], t[y]) for x in range(len(t)) for y in range(x + 1, len(t))]
    O0 = {r["id"]: r for r in J(f"{OB}/vcheck36/part_dev.json")}; ids = sorted(O0); GR = [O0[i]["group"] for i in ids]
    ST = {i: (O0[i]["st"] if B == "tfz2" else (O0[i]["coarse"] or "other")) for i in ids}
    G0 = {g["id"]: g for g in J(f"{AC}/groups_val_J2k5.json")}; DC = {i: next((c["cid"] for c in G0[i]["cands"] if "3" in c["srcs"]), None) for i in ids}
    LARGE = {"tfz4umd": ("function", "grasp-type"), "tfz3ra": ("use-type", "hold-type"), "tfz2": ("whole", "part")}  # tfz58_bias.py 140 줄
    t2 = lambda x: AC if x == "a" else f"{P}/out/a58{x}_{B}"; t1 = lambda x: AC if x in ("a", "g", "h", "m", "n", "r1", "r2") else f"{P}/out/a58{x}j_{B}"
    def fin(x):
        PT = {r["id"]: r for r in J(f"{t2(x)}/vcheck36/part_dev.json")}; AS = J(f"{t2(x)}/vcheck36/ask_dev.json"); out = {}; miss = 0
        for i in ids:
            r = PT[i]
            try: c = pick(AS, r); v = val(r, c)
            except KeyError: c, v = "MISSING", float("nan"); miss += 1
            out[i] = dict(final=c, v=v, j2=r["j2_pick"], j2v=r["j2_iou"])
        return out, miss, PT, AS
    def ready(x): return os.path.exists(f"{t2(x)}/vcheck36/part_dev.json") and os.path.exists(f"{t2(x)}/vcheck36/ask_dev.json") and (x in ("g", "h", "m", "n", "r1", "r2") or os.path.exists(f"{t1(x)}/run_J2k5/val_3.json"))
    bt = L.Boot(GR); FA, ma, PTA, ASA = fin("a"); assert ma == 0, "a 에 빠진 쌍"; VA = J(f"{AC}/run_J2k5/val_3.json")
    def runfrac(V, i, cset):
        rr = [q["cid"] for q in (V.get(i) or {}).get("runs", [])]; return float(np.mean([c in cset for c in rr])) if rr else float("nan")
    def paired(xs, ys, m, d):
        dd = np.array(xs) - np.array(ys); e, ci = bt.mean(dd, m); return L.pack(e, ci, 0.0, d, n=int((np.asarray(m) & np.isfinite(dd)).sum()), cond=L.r4(np.nanmean(np.array(xs)[m])) if np.asarray(m).any() else None, a=L.r4(np.nanmean(np.array(ys)[m])) if np.asarray(m).any() else None)
    def cand_num(i, rx):
        out = {}
        for c in G0[i]["cands"]:
            mm = re.search(rx, c["desc"]); out[c["cid"]] = int(mm.group(1)) if mm else None
        return out
    def name_class(nm):  # tfz58_bias.py 14 줄 그대로
        nm = re.sub(r"\s*\(another region[^)]*\)\s*$", "", (nm or "").strip())
        if nm.startswith("the whole ") or nm == "the whole": return "whole object"
        if nm.startswith("an unnamed region"): return "unnamed region"
        m = re.match(r"^(?:the |an? )?(.+?) of (?:the |an? )?.+$", nm)
        return (m.group(1) if m else re.sub(r"^(the|an?) ", "", nm)).strip().lower()
    def s2items(PT, AS):  # 필요한 쌍 (a 의 참가 · 순서 기준) 마다 o1 · o2
        out = []
        for n, i in enumerate(ids):
            r = PTA[i]; cs = [p["cid"] for p in r["parts"]]
            for x, y in need_pairs(r, cs):
                v = AS.get(f"{i}|{x}|{y}")
                if v is None: continue
                ix, iy = r["cands"][str(x)]["iou"], r["cands"][str(y)]["iou"]; c1 = x if v["o1"]["pick"] == "A" else y; c2 = y if v["o2"]["pick"] == "A" else x
                out.append(dict(n=n, i=i, a=(float(v["o1"]["pick"] == "A") + float(v["o2"]["pick"] == "A")) / 2, cons=c1 == c2, q=abs(ix - iy) > .05, ok=float(c1 == c2 and c1 == (x if ix > iy else y))))
        return out
    RES = dict(bench=B, n=len(ids), n_groups=bt.ng, a_tag=AC, conds={})
    PICKS = {"a": {i: FA[i]["final"] for i in ids}}  # §58-RS: 사진별 최종 고름 (tfz58_rsdev.py 가 마스크로 I · U 를 셈)
    for x in ("c", "g", "b", "d", "e", "f", "h", "m", "n", "r1", "r2"):
        if not ready(x): continue
        FX, mx, PTX, ASX = fin(x); o = dict(missing_pairs=mx)
        o["j2_changed"] = sum(FX[i]["j2"] != FA[i]["j2"] for i in ids); o["final_changed"] = sum(FX[i]["final"] != FA[i]["final"] for i in ids)
        dv = np.array([FX[i]["v"] - FA[i]["v"] for i in ids]); e, ci = bt.mean(dv)
        o["final"] = L.pack(e, ci, 0.0, 0.02, cond=L.r4(np.nanmean([FX[i]["v"] for i in ids])), a=L.r4(np.mean([FA[i]["v"] for i in ids])), better05=int((dv > .05).sum()), worse05=int((dv < -.05).sum()))
        dj = np.array([FX[i]["j2v"] - FA[i]["j2v"] for i in ids]); e, ci = bt.mean(dj); o["j2_only"] = L.pack(e, ci, 0.0, 0.02)
        allm = np.ones(len(ids), bool)
        PICKS[x] = {i: FX[i]["final"] for i in ids}
        if x not in ("g", "h", "m", "n", "r1", "r2"):
            VX = J(f"{t1(x)}/run_J2k5/val_3.json"); hasd = np.array([DC[i] is not None for i in ids])
            if x == "b": o["target"] = dict(true_default_runs=paired([runfrac(VX, i, {DC[i]}) for i in ids], [runfrac(VA, i, {DC[i]}) for i in ids], hasd, 0.05))
            if x == "c":
                MV = J(f"{t1('c')}/MADE58A.json")["moved"]; mm = np.array([i in MV for i in ids]); nc = {i: MV[i][1] for i in MV}
                o["target"] = dict(marker_follow_runs=paired([runfrac(VX, i, {nc[i]}) if i in nc else np.nan for i in ids], [runfrac(VA, i, {nc[i]}) if i in nc else np.nan for i in ids], mm, 0.05),
                                   true_default_runs=paired([runfrac(VX, i, {DC[i]}) if i in nc else np.nan for i in ids], [runfrac(VA, i, {DC[i]}) if i in nc else np.nan for i in ids], mm, 0.05), n_moved=int(mm.sum()))
            if x == "d":
                NN = {i: cand_num(i, r"Found by (\d+) method") for i in ids}; mxs = {i: {c for c, v in NN[i].items() if v is not None and v == max(NN[i].values())} if NN[i] else set() for i in ids}
                m = np.array([0 < len(mxs[i]) < len(NN[i]) for i in ids])
                o["target"] = dict(max_methods_runs=paired([runfrac(VX, i, mxs[i]) if m[k] else np.nan for k, i in enumerate(ids)], [runfrac(VA, i, mxs[i]) if m[k] else np.nan for k, i in enumerate(ids)], m, 0.05))
            if x == "e":
                CV = {i: cand_num(i, r"covers (\d+)% of the object") for i in ids}
                def mcov(V, i): v = [CV[i].get(q["cid"]) for q in (V.get(i) or {}).get("runs", []) if q["cid"] is not None]; v = [z for z in v if z is not None]; return float(np.mean(v)) if v else np.nan
                xs, ys = [mcov(VX, i) for i in ids], [mcov(VA, i) for i in ids]; m = np.isfinite(xs) & np.isfinite(ys)
                o["target"] = dict(chosen_cover_pct=paired(xs, ys, m, 5.0))  # 판정 폭 5 %p (값 보기용)
            if x == "f":
                NC = {i: {c["cid"]: name_class(c["name"]) for c in G0[i]["cands"]} for i in ids}
                best = {i: max(G0[i]["cands"], key=lambda c: c["iou"]) for i in ids if G0[i]["cands"]}; okb = {i: NC[i][best[i]["cid"]] for i in best if best[i]["iou"] >= .5}
                top = [k for k, _ in collections.Counter(okb.values()).most_common(10)]; cl = lambda n: n if n in top else "(그 밖)"; K = top + ["(그 밖)"]
                def mat(V):  # 사진 × 이름 칸: 실행 5 번 중 그 이름을 고른 수 / 실행 수
                    M = np.zeros((len(ids), len(K)))
                    for k, i in enumerate(ids):
                        rr = [q["cid"] for q in (V.get(i) or {}).get("runs", []) if q["cid"] is not None]
                        for c in rr: M[k, K.index(cl(NC[i][c]))] += 1 / len(rr)
                    return M
                Q = np.zeros((len(ids), len(K)))
                for k, i in enumerate(ids):
                    if i in okb: Q[k, K.index(cl(okb[i]))] = 1.0
                MX, MA = mat(VX), mat(VA); W = bt.W
                def tvd(Mm, w): p = w @ Mm; q = w @ Q; return 0.5 * np.abs(p / p.sum(-1, keepdims=True) - q / q.sum(-1, keepdims=True)).sum(-1)
                one = np.ones((1, len(ids))); tx, ta = float(tvd(MX, one)[0]), float(tvd(MA, one)[0]); dd = tvd(MX, W) - tvd(MA, W); dd = dd[np.isfinite(dd)]
                o["target"] = dict(name_tvd=L.pack(tx - ta, [float(v) for v in np.percentile(dd, [2.5, 97.5])], 0.0, 0.05, cond=L.r4(tx), a=L.r4(ta), names=K))
        else:
            assert all([p["cid"] for p in PTX[i]["parts"]] == [p["cid"] for p in PTA[i]["parts"]] and PTX[i]["j2_order"] == PTA[i]["j2_order"] for i in ids), "g/h 참가 · 순서가 a 와 다름"
            IX, IA = s2items(PTX, ASX), s2items(PTA, ASA)
            # 같은 쌍끼리 (a 의 필요한 쌍 순서가 같으므로 목록이 같아야 함)
            assert [(it["i"]) for it in IX] == [(it["i"]) for it in IA], "g/h 와 a 의 필요한 쌍이 다름"
            gb = L.Boot([GR[it["n"]] for it in IA]); tg = {}
            for nm, f in (("pick_A", "a"), ("inconsistent", None)):
                xs = np.array([it[f] if f else float(not it["cons"]) for it in IX]); ys = np.array([it[f] if f else float(not it["cons"]) for it in IA]); e, ci = gb.mean(xs - ys)
                tg[nm] = L.pack(e, ci, 0.0, 0.05, cond=L.r4(xs.mean()), a=L.r4(ys.mean()), n=len(xs))
            qm = np.array([it["q"] for it in IA]); xs = np.array([it["ok"] for it in IX]); ys = np.array([it["ok"] for it in IA]); e, ci = gb.mean(xs - ys, qm)
            tg["accuracy"] = L.pack(e, ci, 0.0, 0.05, cond=L.r4(xs[qm].mean()) if qm.any() else None, a=L.r4(ys[qm].mean()) if qm.any() else None, n=int(qm.sum()))
            hi, lo = LARGE[B]; stv = np.array([ST[it["i"]] for it in IA]); bt_ = {}
            for s in sorted(set(stv)):
                m = qm & (stv == s)
                if m.any(): e, ci = gb.mean(xs - ys, m); bt_[str(s)] = L.pack(e, ci, 0.0, 0.05, cond=L.r4(xs[m].mean()), a=L.r4(ys[m].mean()), n=int(m.sum()))
            tg["accuracy_by_type"] = bt_
            for nm, v in (("cond", xs), ("a", ys)):
                e, ci = gb.diff_mean(v, v, qm & (stv == hi), qm & (stv == lo)); tg[f"{hi}_minus_{lo}_{nm}"] = L.pack(e, ci, 0.0, 0.05, n_hi=int((qm & (stv == hi)).sum()), n_lo=int((qm & (stv == lo)).sum()))
            o["target"] = tg
        by = {}
        for s in sorted(set(ST.values())):
            m = np.array([ST[i] == s for i in ids]); e, ci = bt.mean(dv, m); by[str(s)] = L.pack(e, ci, 0.0, 0.02, n=int(m.sum()))
        o["final_by_type"] = by; RES["conds"][x] = o
        print("A58", B, x, json.dumps(dict(j2_changed=o["j2_changed"], final_changed=o["final_changed"], final=(o["final"]["est"], o["final"]["ci"], o["final"]["verdict"]), missing=mx,
                                         target={k: ((v.get("est"), v.get("ci"), v.get("verdict")) if isinstance(v, dict) and "est" in v else "…") for k, v in o.get("target", {}).items()}), ensure_ascii=False), flush=True)
    os.makedirs(f"{P}/out/tfz58", exist_ok=True); dump(RES, f"{P}/out/tfz58/a2_{B}.json"); dump(PICKS, f"{P}/out/tfz58/a2picks_{B}.json"); print("A58_END", B, sorted(RES["conds"]), flush=True)
