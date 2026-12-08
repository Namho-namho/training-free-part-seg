"""design_tfgrpo.md §36.1 모든 쌍 묻기 (env qwen35, cwd $P/ipe). 판단 모델 · 그림 · 질문 · 경험 붙이기 · prefill 읽기 = tfz31_gpu.py (A′ R1+L) 그대로, 묻는 쌍만 늘림.
--tag T --set dev|exp --L <L.json> [--check] : tfz36_prep.py 의 part_<set>.json 에서 참가 후보 모든 쌍을 o1 = (앞, 뒤) · o2 = (뒤, 앞) 두 번 → vcheck36/ask_<set>.json (사진마다 10 사진씩 저장, 이어받음).
--check (tfz2 dev): 본 물음 전에 "기본 대 J2 1 위" 쌍만 먼저 묻고 A′ 기록 (vcheck2/vcval_R1L.json) 과 쌍마다 허용 · 두 고름 · 묻지 않음이 같은지. 하나라도 다르면 rc 5 로 멈춤.
python grpo_pipeline/tfz36_gpu.py --tag tfz2 --set dev --L out/tfz2/vcheck31/L.json --check → TFZ36 줄"""
import json, os, sys, time, argparse, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--set", required=True, choices=["dev", "exp"]); ap.add_argument("--L", required=True); ap.add_argument("--check", action="store_true"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--need", action="store_true"); a = ap.parse_args()  # --need (§40.3, 2026-11-27): 최종 규칙 A + N2-4 에 필요한 쌍만 (tfz37_exp2.need 와 같음). 없으면 예전과 같음 (모든 쌍)
P = os.environ["AFF_ROOT"]; VD = f"{P}/out/{a.tag}/vcheck36"; PT = json.load(open(f"{VD}/part_{a.set}.json")); L = json.load(open(a.L))["L"]
if a.limit: PT = PT[:a.limit]
FO = f"{VD}/ask_{a.set}{'_smoke' if a.limit else ''}.json"
DESC = ("Each of the two images marks one region of the photo: the region is shown bright with a yellow outline, and the rest of the photo is darkened. "
        "If the region is small, an enlarged view of it is attached on the right.\n")
Q1 = "Instruction: {instr}\n" + DESC + "To carry out this instruction, where on the object must the hand (gripper) touch? Which image, A or B, marks that region more accurately?\nAnswer with one letter: A or B."  # tfz_vc2_gpu.Q1
QH = "Instruction: {instr}\n" + DESC; QT = "To carry out this instruction, where on the object must the hand (gripper) touch? Which image, A or B, marks that region more accurately?\nAnswer with one letter: A or B."
LH = "Lessons from earlier comparisons (they may not apply here):\n"
def qof(instr, L): return QH.format(instr=instr) + (LH + "".join(f"- {x}\n" for x in L) if L else "") + QT  # tfz31_gpu.qof 그대로
assert qof("x", []) == Q1.format(instr="x")
PREFIX = "Answer: Image"; t0 = time.time()
m = AutoModelForMultimodalLM.from_pretrained(f"{P}/models/Qwen3.5-27B", dtype=torch.bfloat16, device_map={"": 0}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
proc = AutoProcessor.from_pretrained(f"{P}/models/Qwen3.5-27B"); tok = proc.tokenizer; print("TFZ36 적재", f"{time.time() - t0:.0f}s", torch.cuda.get_device_name(0), "경험", len(L), flush=True)
def ids1(ss):
    out = []
    for s in ss:
        e = tok.encode(s, add_special_tokens=False)
        if len(e) == 1: out.append(e[0])
    return sorted(set(out))
TA, TB = ids1(["A", " A"]), ids1(["B", " B"]); assert TA and TB
def lpab(logits):
    ls = torch.log_softmax(logits.float(), -1); lA = float(torch.logsumexp(ls[TA], 0)); lB = float(torch.logsumexp(ls[TB], 0))
    return lA, lB, float(torch.exp(torch.tensor(lA)) + torch.exp(torch.tensor(lB)))
def msg(q, imA, imB): return [{"role": "user", "content": [{"type": "text", "text": "Image A:"}, {"type": "image", "image": imA}, {"type": "text", "text": "Image B:"}, {"type": "image", "image": imB}, {"type": "text", "text": q}]}]
def ask_pre(q, imA, imB):  # tfz31_gpu.ask_pre 그대로
    s = proc.apply_chat_template(msg(q, imA, imB), add_generation_prompt=True, tokenize=False, enable_thinking=False) + PREFIX
    x = proc(text=[s], images=[imA, imB], return_tensors="pt").to("cuda")
    with torch.no_grad(): o = m.generate(**x, max_new_tokens=1, do_sample=False, return_dict_in_generate=True, output_logits=True)
    lA, lB, ms = lpab(o.logits[0][0])
    return dict(lpA=round(lA, 5), lpB=round(lB, 5), mass=round(ms, 5), pick="A" if lA >= lB else "B")
def save(OUT): json.dump(OUT, open(FO + ".tmp", "w"), ensure_ascii=False); os.replace(FO + ".tmp", FO)
OUT = json.load(open(FO)) if os.path.exists(FO) else {}
def ask_pairs(rec, pairs, ims):
    q = qof(rec["trps"], L); n = 0
    for x, y in pairs:
        k = f"{rec['id']}|{x}|{y}"
        if k in OUT: continue
        OUT[k] = dict(o1=ask_pre(q, ims[x], ims[y]), o2=ask_pre(q, ims[y], ims[x])); n += 1
    return n
def load(rec): return {p["cid"]: Image.open(p["img"]).convert("RGB") for p in rec["parts"]}
def apair(rec):  # 지금 규칙 A 의 쌍: 기본 대 J2 1 위 (1 위가 건너뛰어졌으면 None = 기본 유지)
    if rec["default"] is None or not rec["j2_order"]: return None
    c = rec["j2_order"][0]; return (rec["default"], c) if any(p["cid"] == c for p in rec["parts"]) else None
if a.check:
    assert a.tag == "tfz2" and a.set == "dev"
    REF = json.load(open(f"{P}/out/tfz2/vcheck2/vcval_R1L.json")); tc = time.time(); bad = []; n = 0; dmax = 0.0
    for rec in PT:
        pr = apair(rec); rf = REF.get(f"iii|{rec['id']}")
        if rec["default"] is None: continue
        if pr is None:
            if not (rf is None or rf["skipped"]): bad.append((rec["id"], "기록은 물음, 여기는 묻지 않음"))
            continue
        if rf is None or rf["skipped"]: bad.append((rec["id"], "기록은 묻지 않음 · 없음, 여기는 물음")); continue
        ims = load(rec); n += ask_pairs(rec, [pr], ims); v = OUT[f"{rec['id']}|{pr[0]}|{pr[1]}"]
        allow = v["o1"]["pick"] == "B" and v["o2"]["pick"] == "A"; dmax = max(dmax, abs(v["o1"]["lpA"] - rf["o1"]["lpA"]), abs(v["o2"]["lpB"] - rf["o2"]["lpB"]))
        if (allow, v["o1"]["pick"], v["o2"]["pick"]) != (rf["allow"], rf["o1"]["pick"], rf["o2"]["pick"]): bad.append((rec["id"], f"허용 {allow}/{rf['allow']} 고름 {v['o1']['pick']}{v['o2']['pick']}/{rf['o1']['pick']}{rf['o2']['pick']}"))
        if n % 20 == 0: save(OUT)
    save(OUT); print("TFZ36 점검 (기본 대 J2 1 위 vs A′ R1+L 기록): 물은 쌍", n, "다름", len(bad), "lp 최대 차", round(dmax, 4), bad[:10], f"{time.time() - tc:.0f}s", flush=True)
    if bad: print("TFZ36 CHECK_FAIL — 멈춤", flush=True); sys.exit(5)
def need_pairs(rec, cs):  # §40.3: tfz37_exp2.need 와 같은 쌍 (기본 있음 → 기본 대 J2 1 위, 1 위가 참가 안 했거나 J2 고름 없음 → 없음 / 기본 없음 → 참가 앞 4 개 모든 쌍)
    if rec["default"] is not None:
        oth = [c for c in cs if c != rec["default"]]
        if rec["j2_pick"] is None or not rec["j2_order"] or rec["j2_order"][0] not in oth: return []
        x, y = rec["default"], rec["j2_order"][0]; return [(x, y) if cs.index(x) < cs.index(y) else (y, x)]
    if not rec["cands"]: return []
    t = cs[:4]; return [(t[x], t[y]) for x in range(len(t)) for y in range(x + 1, len(t))]
tc = time.time(); nq = 0
for j, rec in enumerate(PT):
    cs = [p["cid"] for p in rec["parts"]]; pairs = [(cs[x], cs[y]) for x in range(len(cs)) for y in range(x + 1, len(cs))]
    if a.need: pairs = need_pairs(rec, cs)
    if all(f"{rec['id']}|{x}|{y}" in OUT for x, y in pairs): continue
    nq += 2 * ask_pairs(rec, pairs, load(rec))
    if j % 10 == 0: save(OUT); print(f"TFZ36 {a.set} {j + 1}/{len(PT)} 물음 {nq} {time.time() - tc:.0f}s ({(time.time() - tc) / max(1, nq):.2f} s/물음)", flush=True)
save(OUT); ms = [v[o]["mass"] for v in OUT.values() for o in ("o1", "o2")]
print("TFZ36_DONE", a.tag, a.set, "쌍", len(OUT), "새 물음", nq, f"{time.time() - tc:.0f}s", "질량 최소", round(min(ms), 4) if ms else None, "0.95 밑", sum(x < .95 for x in ms), flush=True)
