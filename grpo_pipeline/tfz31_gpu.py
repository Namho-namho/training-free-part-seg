"""design_tfgrpo.md §31 A′ (사용자 결정 2026-11-26, §31.8): 1:1 그림 검문 R1 + 경험 (Training-Free GRPO 식 경험 목록). env qwen35, A6000, cwd $P/ipe.
판단 모델 · 그림 · 질문 · prefill 읽기 = tfz_vc2_gpu.py R1 그대로. 경험이 없으면 프롬프트가 R1 과 글자 하나 다르지 않음 (assert). 경험은 DESC 와 질문 사이에 목록으로.
단계 (끊기면 같은 명령으로 이어짐: 물음 기록은 vcheck31/run_*.json 에 10 쌍마다 저장):
 1 base : A′ 쌍 전부 (manifest_ax, 묻지 않음 규칙 그대로) 를 경험 없이 R1 → run_base.json. 옛 75 쌍은 vc_R1.json 과 고름이 같은지 셈 (재현).
 2 halves: 경험용 영상을 층 (부위 영상 · 물체 전체 영상) 안에서 seed 0 으로 섞어 번갈아 H1 · H2.
 3 extract: 반쪽마다 틀린 결정 (base 의 R1 + 옛 R3 기록, R3 는 이유 글 포함; 둘 다 정답 IoU < 0.3 인 쌍은 뺌) 과 관계 종류별 맞음 · 틀림 수를 글로 → Qwen 이 경험 ≤ 6 (글만, 생각 끔, 탐욕 400 토큰).
 4 filter: 경험 하나씩 다른 반쪽의 물은 쌍에 → 남김 = Δ 전체 > 0 · Δ 부위 층 ≥ 0 · 새로 잃음 ≤ 새로 되찾음 (Δ = 최종 IoU 합 − base).
 5 block : L1 (H1 에서 나와 남은 것) 을 H2 에, L2 를 H1 에 한꺼번에. 둘 다 base 보다 높지 않으면 STOP (확인용 안 돌림).
 6 L = L1 ∪ L2 (8 넘으면 Δ 전체 큰 순 8) → 새 확인용 (iii) 에 R1 (경험 없음) · R1 + L → vcheck2/vcval_R1.json · vcval_R1L.json (tfz_vc2_eval.py --val 로 셈).
틀린 통과 = 허용 · 변화 ≤ −0.05, 틀린 막힘 = 안 허용 · 변화 ≥ +0.05 (변화 = 상대 IoU − 기본 IoU). 최종 IoU = 허용이면 상대, 아니면 기본.
python grpo_pipeline/tfz31_gpu.py [--limit n (시험)] → out/tfz2/vcheck31/*, TFZ31 줄. 끝 rc: 0 = 확인용까지, 4 = STOP"""
import json, os, re, sys, time, random, collections, argparse, torch, numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
P = os.environ["AFF_ROOT"]; O2 = f"{P}/out/tfz2"; VD = f"{O2}/vcheck31"; VD2 = f"{O2}/vcheck2"; SKIP = 0.8; MAXE = 6; MAXL = 8
MAN = json.load(open(f"{VD}/manifest_ax.json")); MV = json.load(open(f"{VD2}/manifest_val.json")); PH = json.load(open(f"{O2}/photo.json"))
if a.limit: MAN = MAN[::max(1, len(MAN) // a.limit)][:a.limit]; MV = MV[:a.limit]; VD = f"{VD}/smoke"; os.makedirs(VD, exist_ok=True)  # 시험: 고르게 뽑은 쌍, 모든 단계를 지남
DESC = ("Each of the two images marks one region of the photo: the region is shown bright with a yellow outline, and the rest of the photo is darkened. "
        "If the region is small, an enlarged view of it is attached on the right.\n")
Q1 = "Instruction: {instr}\n" + DESC + "To carry out this instruction, where on the object must the hand (gripper) touch? Which image, A or B, marks that region more accurately?\nAnswer with one letter: A or B."  # tfz_vc2_gpu.Q1 그대로
QH = "Instruction: {instr}\n" + DESC; QT = "To carry out this instruction, where on the object must the hand (gripper) touch? Which image, A or B, marks that region more accurately?\nAnswer with one letter: A or B."
LH = "Lessons from earlier comparisons (they may not apply here):\n"
def qof(instr, L): return QH.format(instr=instr) + (LH + "".join(f"- {x}\n" for x in L) if L else "") + QT
assert qof("x", []) == Q1.format(instr="x")
PREFIX = "Answer: Image"; t0 = time.time()
m = AutoModelForMultimodalLM.from_pretrained(f"{P}/models/Qwen3.5-27B", dtype=torch.bfloat16, device_map={"": 0}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
proc = AutoProcessor.from_pretrained(f"{P}/models/Qwen3.5-27B"); tok = proc.tokenizer; print("TFZ31 적재", f"{time.time() - t0:.0f}s", flush=True)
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
# 1 base
B = run("base", MAN, []); ASKED = [key(r) for r in MAN if not B[key(r)]["skipped"]]
R1OLD = json.load(open(f"{VD2}/vc_R1.json")); same = [(B[key(r)]["allow"] == R1OLD[f"i|{r['id']}"]["allow"], B[key(r)]["o1"]["pick"] == R1OLD[f"i|{r['id']}"]["o1"]["pick"] and B[key(r)]["o2"]["pick"] == R1OLD[f"i|{r['id']}"]["o2"]["pick"])
                                                     for r in MAN if r["orig"] and not B[key(r)]["skipped"] and f"i|{r['id']}" in R1OLD and R1OLD[f"i|{r['id']}"]["o1"]]
print("TFZ31 재현 (옛 75 쌍, 경험 없음 R1 vs vc_R1.json): 허용 같음", sum(x for x, _ in same), "/", len(same), "두 고름 같음", sum(y for _, y in same), flush=True)
# 2 halves
EXPI = [i for i in PH if PH[i]["split"] == "exp"]; EXPV = sorted({PH[i]["group"] for i in EXPI})
stv = {v: "part" if any(PH[i]["tool"] == "handle" for i in EXPI if PH[i]["group"] == v) else "whole" for v in EXPV}  # 영상 층 = 그 영상에 부위 사진이 있으면 부위
H = {"H1": set(), "H2": set()}
for s_ in ("part", "whole"):
    vs = sorted(v for v in EXPV if stv[v] == s_); random.Random(0).shuffle(vs); [H["H1" if n % 2 == 0 else "H2"].add(v) for n, v in enumerate(vs)]
HK = {h: [k for k in ASKED if MK[k]["group"] in H[h]] for h in H}
json.dump(dict(H={h: sorted(v) for h, v in H.items()}, n_pairs={h: len(v) for h, v in HK.items()}, base={h: score(B, HK[h]) for h in H}), open(f"{VD}/halves.json", "w"), ensure_ascii=False, indent=1)
print("TFZ31 반쪽", {h: (len(H[h]), len(HK[h])) for h in H}, flush=True)
# 3 extract
R3 = json.load(open(f"{VD2}/vc_R3.json")); MO = {x["id"]: x for x in json.load(open(f"{VD2}/manifest.json")) if x["place"] == "i"}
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
    x = proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": text}]}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda")
    with torch.no_grad(): o = m.generate(**x, max_new_tokens=400, do_sample=False)
    raw = tok.decode(o[0, x["input_ids"].shape[-1]:], skip_special_tokens=True); E = [l.strip()[2:].strip() for l in raw.splitlines() if l.strip().startswith("- ")][:MAXE]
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
    if not a.limit: print("TFZ31 STOP — 두 반쪽 모두 묶음 확인 실패 (확인용 안 돌림)", flush=True); sys.exit(4)
    print("TFZ31 시험: 묶음 실패여도 계속 (코드 확인용)", flush=True)
# 6 L → 새 확인용 (iii)
Lk = sorted([v for v in FL.values() if v["keep"]], key=lambda v: -v["d"]["all"])[:MAXL]; L = [v["exp"] for v in Lk]
if a.limit and not L: L = (EX["H1"]["exps"] + EX["H2"]["exps"])[:2]; Lk = [dict(half="시험") for _ in L]
json.dump(dict(L=L, from_=[f"{v['half']}" for v in Lk]), open(f"{VD}/L.json", "w"), ensure_ascii=False, indent=1); print("TFZ31 L", len(L), json.dumps(L, ensure_ascii=False), flush=True)
run("vR1", MV, [], fo=f"{VD2 if not a.limit else VD}/vcval_R1.json"); run("vR1L", MV, L, fo=f"{VD2 if not a.limit else VD}/vcval_R1L.json")
print("TFZ31_DONE", f"{time.time() - t0:.0f}s", flush=True)
