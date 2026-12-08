"""design_tfgrpo.md §58-RS (사용자 2026-12-04 저녁 "2 단계 경험을 다시 쌓아도 같은 효과가 나오는가", 진단용 · 확정 안 바꿈): 2 단계 경험 쌓기를 반쪽 나누기 seed 만 바꿔 다시.
코드 = tfz31_gpu.py (3DOI) · tfz36_aprime.py (UMD · ReasonAff) 를 글자 그대로 옮김 (판단 모델 · 그림 · 물음 · 틀린 사례 글 · 경험 쓰기 · 거르기 · 묶음 · L 고르기). 바꾼 곳만:
 (1) 반쪽 섞기 Random(0) → Random(--seed). (2) 출력 out/tfz58/rs/<B>/s<seed> (확정 폴더는 읽기만). (3) 경험 없는 기준 물음 (base, seed 무관) = out/tfz58/rs/<B>/base/run_base.json 을 두 seed 가 같이 씀;
     UMD 는 확정 run_base.json 사본 (확정 쌓기도 A5000), 3DOI · ReasonAff 는 A5000 에서 다시 물음 (확정 쌓기는 A6000) → 확정 base 와 허용 다른 쌍 수를 찍음.
 (4) 마지막 확인용 물음 (vR1 · vR1L) 안 돌림 (§58-RS). (5) seed 0 반쪽을 다시 만들어 확정 halves.json 의 H 와 같은지 먼저 대조 (다르면 rc 5).
 STOP (두 반쪽 모두 묶음 확인 실패) = rc 4, STOP58.json. 이어 하기 = 같은 명령 (물음 기록 10 쌍마다 저장, 경험 글 · L 은 파일 있으면 다시 안 씀).
 RS_MOCK=1 = 로컬 가짜 시험 (모델 안 올림, 고름 · 경험 글을 정해진 규칙으로 흉내; 가짜 아닌 길은 위 코드 그대로).
python grpo_pipeline/tfz58_rs.py --bench tfz2|tfz4umd|tfz3ra --seed 1|2 → out/tfz58/rs/<B>/s<seed>/{halves,exps_H1,exps_H2,filter,block,L}.json, TFZ31 · RS58 줄. rc 0 = L 있음, 4 = STOP"""
import json, os, re, sys, time, random, shutil, collections, argparse
import numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True, choices=["tfz2", "tfz4umd", "tfz3ra"]); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args(); assert a.seed != 0
MOCK = os.environ.get("RS_MOCK") == "1"
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); B = a.bench; O2 = f"{P}/out/{B}"; SKIP = 0.8; MAXE = 6; MAXL = 8
if B == "tfz2": SRC = f"{O2}/vcheck31"; VD2 = f"{O2}/vcheck2"  # tfz31_gpu.py 16–17 줄
else: SRC = f"{O2}/vcheck36/aprime"; VD2 = SRC  # tfz36_aprime.py 9–10 줄
RSD = f"{P}/out/tfz58/rs/{B}"; VD = f"{RSD}/s{a.seed}"; BD = f"{RSD}/base"; os.makedirs(VD, exist_ok=True); os.makedirs(BD, exist_ok=True)
MAN = json.load(open(f"{SRC}/manifest_ax.json")); PH = json.load(open(f"{O2}/photo.json"))
DESC = ("Each of the two images marks one region of the photo: the region is shown bright with a yellow outline, and the rest of the photo is darkened. "
        "If the region is small, an enlarged view of it is attached on the right.\n")
Q1 = "Instruction: {instr}\n" + DESC + "To carry out this instruction, where on the object must the hand (gripper) touch? Which image, A or B, marks that region more accurately?\nAnswer with one letter: A or B."  # tfz_vc2_gpu.Q1 그대로
QH = "Instruction: {instr}\n" + DESC; QT = "To carry out this instruction, where on the object must the hand (gripper) touch? Which image, A or B, marks that region more accurately?\nAnswer with one letter: A or B."
LH = "Lessons from earlier comparisons (they may not apply here):\n"
def qof(instr, L): return QH.format(instr=instr) + (LH + "".join(f"- {x}\n" for x in L) if L else "") + QT
assert qof("x", []) == Q1.format(instr="x")
PREFIX = "Answer: Image"; t0 = time.time()
# --- (5) seed 0 반쪽 대조 (GPU 전, 모델 안 씀) — 아래 "2 halves" 와 같은 셈 ---
EXPI = [i for i in PH if PH[i]["split"] == "exp"]; EXPV = sorted({PH[i]["group"] for i in EXPI})
if B == "tfz2": stv = {v: "part" if any(PH[i]["tool"] == "handle" for i in EXPI if PH[i]["group"] == v) else "whole" for v in EXPV}; SORD = ("part", "whole")  # tfz31_gpu.py 78 · 80 줄
else: stv = {v: "+".join(sorted({str(PH[i].get("stratum_coarse")) for i in EXPI if PH[i]["group"] == v})) for v in EXPV}; SORD = tuple(sorted(set(stv.values())))  # tfz36_aprime.py 69 · 71 줄
def halves(seed):
    H = {"H1": set(), "H2": set()}
    for s_ in SORD:
        vs = sorted(v for v in EXPV if stv[v] == s_); random.Random(seed).shuffle(vs); [H["H1" if n % 2 == 0 else "H2"].add(v) for n, v in enumerate(vs)]
    return H
H0 = halves(0); HC = json.load(open(f"{SRC}/halves.json"))["H"]
if {h: sorted(v) for h, v in H0.items()} != {h: sorted(v) for h, v in HC.items()}: print("RS58_STOP seed 0 반쪽이 확정 halves.json 과 다름", flush=True); sys.exit(5)
H = halves(a.seed); print("RS58 반쪽 대조 seed 0 = 확정 · seed", a.seed, "H1 영상 중 확정 H1 과 같은 수", len(H["H1"] & set(HC["H1"])), "/", len(H["H1"]), flush=True)
if not MOCK:
    import torch
    from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig
    m = AutoModelForMultimodalLM.from_pretrained(f"{P}/models/Qwen3.5-27B", dtype=torch.bfloat16, device_map={"": 0}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    proc = AutoProcessor.from_pretrained(f"{P}/models/Qwen3.5-27B"); tok = proc.tokenizer; print("TFZ31 적재", f"{time.time() - t0:.0f}s", torch.cuda.get_device_name(0), flush=True)
    def ids1(ss):
        out = []
        for s in ss:
            e = tok.encode(s, add_special_tokens=False)
            if len(e) == 1: out.append(e[0])
        return sorted(set(out))
    TA, TB = ids1(["A", " A"]), ids1(["B", " B"]); assert TA and TB
    def lpab(logits):
        ls = torch.log_softmax(logits.float(), -1); lA = float(torch.logsumexp(ls[TA], 0)); lB = float(torch.logsumexp(ls[TB], 0)); top = torch.topk(ls, 3)
        return lA, lB, float(torch.exp(torch.tensor(lA)) + torch.exp(torch.tensor(lB))), [[tok.decode([int(k)]), round(float(v), 3)] for v, k in zip(top.values, top.indices)]
    def msg(q, imA, imB): return [{"role": "user", "content": [{"type": "text", "text": "Image A:"}, {"type": "image", "image": imA}, {"type": "text", "text": "Image B:"}, {"type": "image", "image": imB}, {"type": "text", "text": q}]}]
    def ask_pre(q, imA, imB):  # tfz_vc2_gpu.ask_pre 그대로 (입력 대조 줄만 뺌)
        s = proc.apply_chat_template(msg(q, imA, imB), add_generation_prompt=True, tokenize=False, enable_thinking=False) + PREFIX
        x = proc(text=[s], images=[imA, imB], return_tensors="pt").to("cuda")
        with torch.no_grad(): o = m.generate(**x, max_new_tokens=1, do_sample=False, return_dict_in_generate=True, output_logits=True)
        lA, lB, ms, top = lpab(o.logits[0][0])
        return dict(lpA=lA, lpB=lB, mass=ms, pick="A" if lA >= lB else "B", top=top, nin=int(x["input_ids"].shape[-1]), fmt=True)
    def gen_lessons(text):  # tfz31_gpu.py 122–124 줄 그대로
        x = proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": text}]}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda")
        with torch.no_grad(): o = m.generate(**x, max_new_tokens=400, do_sample=False)
        return tok.decode(o[0, x["input_ids"].shape[-1]:], skip_special_tokens=True)
else:  # 가짜: 그림 크기 · 질문 길이 · 경험 수로 정해지는 고름, 경험 글 = 사례 수로 만든 줄
    print("TFZ31 적재 MOCK", flush=True)
    def ask_pre(q, imA, imB):
        h = (len(q) * 7 + imA.size[0] * 3 + imB.size[1]) % 11; lA = -0.1 * h; lB = -0.1 * (10 - h)
        return dict(lpA=lA, lpB=lB, mass=1.0, pick="A" if lA >= lB else "B", top=[], nin=len(q), fmt=True)
    def gen_lessons(text):
        if os.environ.get("RS_MOCK_NOLESSON") == "1": return "no lessons"
        n = text.count("Case "); return "\n".join(f"- mock lesson {k} from {n} cases (seed-dependent text length {len(text) % 97})." for k in range(1 + n % 5))
def one(r, L):  # tfz_vc2_gpu.one 과 같은 기록
    base = dict(place=r["place"], dir=r["dir"], id=r["id"], st=r["st"], group=r["group"], d_iou=r["def"]["iou"], s_iou=r["sw"]["iou"], change=r["sw"]["iou"] - r["def"]["iou"], mask_iou=r["mask_iou"])
    if r["mask_iou"] >= SKIP: return dict(base, skipped=True, o1=None, o2=None, allow=False, sec=0)
    tp = time.time(); D = Image.open(r["def"]["img"]).convert("RGB"); S = Image.open(r["sw"]["img"]).convert("RGB"); q = qof(r["trps"], L)
    o1 = ask_pre(q, D, S); o2 = ask_pre(q, S, D); return dict(base, skipped=False, o1=o1, o2=o2, allow=o1["pick"] == "B" and o2["pick"] == "A", sec=round(time.time() - tp, 1))
def key(r): return r.get("key") or f"{r['place']}|{r['id']}"
def save(OUT, fo): json.dump(OUT, open(fo + ".tmp", "w"), ensure_ascii=False, indent=1); os.replace(fo + ".tmp", fo)
def run(name, recs, L, fo=None):
    fo = fo or f"{VD}/run_{name}.json"; OUT = json.load(open(fo)) if os.path.exists(fo) else {}; tc = time.time(); n0 = sum(key(r) in OUT for r in recs)
    for n, r in enumerate(recs):
        if key(r) in OUT: continue
        OUT[key(r)] = one(r, L)
        if n % 10 == 0: save(OUT, fo)
    save(OUT, fo); print("TFZ31 물음", name, len(recs), "이어받음", n0, f"{time.time() - tc:.0f}s", flush=True); return OUT
fin = lambda v: v["s_iou"] if v["allow"] else v["d_iou"]
def score(O, keys, B=None):  # 최종 IoU 합 (층별) + base 대비 새로 잃음 · 되찾음
    out = {s_: round(sum(fin(O[k]) for k in keys if s_ == "all" or O[k]["st"] == s_), 3) for s_ in ("all", "part", "whole")}
    if B is not None:
        out["d"] = {s_: round(out[s_] - sum(fin(B[k]) for k in keys if s_ == "all" or B[k]["st"] == s_), 3) for s_ in ("all", "part", "whole")}
        out["new_lost"] = sum(fin(B[k]) >= .5 > fin(O[k]) for k in keys); out["new_rec"] = sum(fin(B[k]) < .5 <= fin(O[k]) for k in keys)
        out["flips"] = sum(B[k]["allow"] != O[k]["allow"] for k in keys)
        hw = [k for k in keys if O[k]["st"] == "part" and MK[k]["rel"] == "default_inside_other" and O[k]["change"] <= -.05]  # 부위 층 "좁은 기본 (손잡이 등) → 그것을 품는 넓은 영역" 틀린 통과
        out["part_narrow_to_wide_wrong_pass"] = dict(base=sum(B[k]["allow"] for k in hw), now=sum(O[k]["allow"] for k in hw), n=len(hw))
    return out
MK = {key(r): r for r in MAN}
# 1 base (seed 무관, 두 seed 가 같이 씀)
BF = f"{BD}/run_base.json"
if B == "tfz4umd" and not os.path.exists(BF): shutil.copyfile(f"{SRC}/run_base.json", BF); print("RS58 base = 확정 run_base.json 사본 (UMD 확정 쌓기도 A5000)", flush=True)
Bc = json.load(open(f"{SRC}/run_base.json")); B_ = run("base", MAN, [], fo=BF); ASKED = [key(r) for r in MAN if not B_[key(r)]["skipped"]]
print("RS58 base 대 확정 base: 허용 다름", sum(B_[k]["allow"] != Bc[k]["allow"] for k in ASKED if k in Bc), "/", len(ASKED), "두 고름 다름", sum((B_[k]["o1"]["pick"], B_[k]["o2"]["pick"]) != (Bc[k]["o1"]["pick"], Bc[k]["o2"]["pick"]) for k in ASKED if k in Bc and Bc[k]["o1"]), flush=True)
B = B_  # 아래 코드의 B (= base 기록) 이름을 확정 코드와 같게
if a.bench == "tfz2":
    R1OLD = json.load(open(f"{VD2}/vc_R1.json")); same = [(B[key(r)]["allow"] == R1OLD[f"i|{r['id']}"]["allow"], B[key(r)]["o1"]["pick"] == R1OLD[f"i|{r['id']}"]["o1"]["pick"] and B[key(r)]["o2"]["pick"] == R1OLD[f"i|{r['id']}"]["o2"]["pick"])
                                                         for r in MAN if r["orig"] and not B[key(r)]["skipped"] and f"i|{r['id']}" in R1OLD and R1OLD[f"i|{r['id']}"]["o1"]]
    print("TFZ31 재현 (옛 75 쌍, 경험 없음 R1 vs vc_R1.json): 허용 같음", sum(x for x, _ in same), "/", len(same), "두 고름 같음", sum(y for _, y in same), flush=True)
# 2 halves (seed 만 바뀜, 위 halves())
HK = {h: [k for k in ASKED if MK[k]["group"] in H[h]] for h in H}
json.dump(dict(seed=a.seed, H={h: sorted(v) for h, v in H.items()}, n_pairs={h: len(v) for h, v in HK.items()}, base={h: score(B, HK[h]) for h in H}), open(f"{VD}/halves.json", "w"), ensure_ascii=False, indent=1)
print("TFZ31 반쪽", {h: (len(H[h]), len(HK[h])) for h in H}, flush=True)
# 3 extract
if a.bench == "tfz2": R3 = json.load(open(f"{VD2}/vc_R3.json")); MO = {x["id"]: x for x in json.load(open(f"{VD2}/manifest.json")) if x["place"] == "i"}  # tfz31_gpu.py 86 줄
else: R3 = json.load(open(f"{VD2}/vcexp_R3.json")); MO = {x["id"]: x for x in json.load(open(f"{VD2}/manifest_exp.json")) if x["place"] == "i"}  # tfz36_aprime.py 77 줄
RELT = {"other_inside_default": "the other region is a small part inside the kept region", "default_inside_other": "the kept region is a small part inside the other region (the other region is larger and contains it)",
        "overlap": "the two regions partly overlap", "separate": "the two regions are separate (different parts or different objects)"}
def kind(v):
    if max(v["d_iou"], v["s_iou"]) < .3: return None
    if v["allow"] and v["change"] <= -.05: return "wrong switch"
    if not v["allow"] and v["change"] >= .05: return "wrong keep"
    if v["allow"] and v["change"] >= .05: return "right switch"
    if not v["allow"] and v["change"] <= -.05: return "right keep"
    return None
def case(n, r, v, why=None):
    better = "the other region" if v["change"] > 0 else "the kept (default) region"; did = "switched to the other region" if v["allow"] else "kept the default region"
    t = (f"Case {n}: instruction: \"{r['trps']}\" | object: {r.get('object') or '?'} | kept (default) region: \"{r['def']['name'] or 'unnamed region'}\" | other region: \"{r['sw']['name'] or 'unnamed region'}\" | "
         f"relation: {RELT[r['rel']]} | better region: {better} | the judge {did} (mistake)")
    return t + (f" | the judge's reasoning: \"{' '.join(why.split())[:500]}\"" if why else "")
EXPROMPT = ("You are helping a visual judge. The judge sees a photo twice, each time with one region highlighted, and an instruction for a robot hand. It must decide which highlighted region better marks where the hand (gripper) must touch to carry out the instruction. "
            "Usually one region is the current default answer and the other is an alternative; the judge should switch only when the alternative is clearly better.\n"
            "Below are past comparisons from other photos where the judge made a mistake, with facts computed by code (region names come from an automatic tool and can be inaccurate), followed by counts of right and wrong decisions for each relation type.\n"
            "Write at most 6 general lessons that would help the judge decide correctly on new photos.\nRules: each lesson has at most 2 sentences; say when it applies using only what the judge can see (the instruction, the object, what each highlighted region covers, how the two regions relate); "
            "object and part names are allowed; do not mention numbers, scores, case numbers, the words 'ground truth' or 'correct answer', or the image letters A and B. Output only the lessons, one per line, each starting with '- '.\n\n")
def extract(h):
    fe = f"{VD}/exps_{h}.json"
    if os.path.exists(fe): return json.load(open(fe))
    cs, n = [], 0; cnt = collections.defaultdict(collections.Counter)
    for k in HK[h]:
        v = B[k]; kd = kind(v)
        if kd: cnt[MK[k]["rel"]][kd] += 1
        if kd and kd.startswith("wrong"): n += 1; cs.append(case(n, MK[k], v))
    for k, v in R3.items():  # 옛 R3 기록 (곳 i, 이유 글)
        if v["place"] != "i" or v["skipped"] or PH[v["id"]]["group"] not in H[h]: continue
        kd = kind(v)
        if kd and kd.startswith("wrong"):
            r = dict(MO[v["id"]], rel=next((MK[q]["rel"] for q in MK if MK[q]["id"] == v["id"] and MK[q]["orig"]), "overlap"), object=PH[v["id"]].get("object")); n += 1
            cs.append(case(n, r, v, why=(v["o1"] or {}).get("text") or "") + " [reasoning judge]")
    tab = "\n".join(f"- {RELT[rl]}: " + ", ".join(f"{k_} {c_[k_]}" for k_ in ("right switch", "right keep", "wrong switch", "wrong keep")) for rl, c_ in sorted(cnt.items()))
    text = EXPROMPT + "Past mistakes:\n" + "\n".join(cs) + "\n\nCounts of decisions by relation type (same photos):\n" + tab + "\n\nLessons:"
    raw = gen_lessons(text); E = [l.strip()[2:].strip() for l in raw.splitlines() if l.strip().startswith("- ")][:MAXE]
    R = dict(half=h, n_cases=len(cs), counts={rl: dict(c_) for rl, c_ in cnt.items()}, prompt=text, raw=raw, exps=E); json.dump(R, open(fe, "w"), ensure_ascii=False, indent=1)
    print("TFZ31 경험", h, "사례", len(cs), "경험", len(E), json.dumps(E, ensure_ascii=False), flush=True); return R
EX = {h: extract(h) for h in ("H1", "H2")}
# 4 filter (하나씩, 다른 반쪽)
OTH = {"H1": "H2", "H2": "H1"}; FL = {}
for h in ("H1", "H2"):
    for j, e in enumerate(EX[h]["exps"]):
        ot = OTH[h]; recs = [MK[k] for k in HK[ot]]; O = run(f"f_{h}_{j}", recs, [e]); sc = score(O, HK[ot], B)
        keep = sc["d"]["all"] > 0 and sc["d"]["part"] >= 0 and sc["new_lost"] <= sc["new_rec"]
        FL[f"{h}_{j}"] = dict(half=h, tested_on=ot, exp=e, keep=keep, **sc); print("TFZ31 거르기", h, j, "남김" if keep else "버림", json.dumps(sc, ensure_ascii=False), flush=True)
json.dump(FL, open(f"{VD}/filter.json", "w"), ensure_ascii=False, indent=1)
# 5 block
LL = {h: [v["exp"] for v in FL.values() if v["half"] == h and v["keep"]] for h in ("H1", "H2")}; BK = {}
for h in ("H1", "H2"):
    ot = OTH[h]
    if not LL[h]: BK[h] = dict(tested_on=ot, n=0, pass_=False, why="남은 경험 없음"); continue
    O = run(f"b_{h}", [MK[k] for k in HK[ot]], LL[h]); sc = score(O, HK[ot], B); BK[h] = dict(tested_on=ot, n=len(LL[h]), pass_=sc["d"]["all"] > 0, **sc)
    print("TFZ31 묶음", h, "→", ot, json.dumps(BK[h], ensure_ascii=False), flush=True)
json.dump(BK, open(f"{VD}/block.json", "w"), ensure_ascii=False, indent=1)
if not any(v["pass_"] for v in BK.values()):
    json.dump(dict(seed=a.seed, why="두 반쪽 모두 묶음 확인 실패", filter_keep=sum(v["keep"] for v in FL.values())), open(f"{VD}/STOP58.json", "w"), ensure_ascii=False, indent=1)
    print("TFZ31 STOP — 두 반쪽 모두 묶음 확인 실패 (§58-RS: 이 seed 는 경험 없음, 몫 = 0)", flush=True); sys.exit(4)
# 6 L (확인용 물음은 안 돌림, §58-RS (4))
Lk = sorted([v for v in FL.values() if v["keep"]], key=lambda v: -v["d"]["all"])[:MAXL]; L = [v["exp"] for v in Lk]
json.dump(dict(L=L, from_=[f"{v['half']}" for v in Lk], seed=a.seed), open(f"{VD}/L.json", "w"), ensure_ascii=False, indent=1); print("TFZ31 L", len(L), json.dumps(L, ensure_ascii=False), flush=True)
print("RS58_DONE", B_ is B, a.bench, a.seed, len(L), f"{time.time() - t0:.0f}s", flush=True)
