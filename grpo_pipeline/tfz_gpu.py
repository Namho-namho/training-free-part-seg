"""design_tfgrpo.md §28.3: RAGNet 판단 모델 Training-Free GRPO (env qwen35, cwd $P/ipe). 3DOI 미사용.
tfl_gpu.py (§18.21 본 실행 = --no-merge --K 5 --tell-default --diag-text --scope --Kp 5 --retire0) 를 그대로 옮기고 바꾼 것만:
  1) 데이터 = out/tfz/groups_{exp,val}.json (넓힌 풀, tfz_prep.py), 범주 = 지시문 형식 (tfy_fmt)
  2) 데이터셋별 추출 상한 없음 (데이터셋 하나)
  3) 확인용 = 5 번 다수결 (tfl_vote.py 그대로: k = 0 원래 순서, k ≥ 1 후보 · 교훈 순서 섞기, 탐욕, 3/5 이상, 갈리면 기본, 기본 없으면 최다 → k = 0), 후보 0 개면 빈 마스크
§28.B 세 조건 (--cond): J0 = 위 그대로 (경로 수 상위 8) | J1 = J0 + 풀어 본 사례 3 개 (all-mpnet-base-v2 지시문 코사인, 경험용 안에서만) | J2 = J1 + 이름 붙은 가설 표 (이름 묶음 최대 5)
python grpo_pipeline/tfz_gpu.py round --it k --cond J  → out/tfz/run_J/log.json (iters[k-1]), lessons_k.json (J1 · J2: cases_k.json)
python grpo_pipeline/tfz_gpu.py val   --it k --cond J  → out/tfz/run_J/val_k.json (교훈 = lessons_k.json, 사례 = cases_k.json; k = 0 이면 없음)
python grpo_pipeline/tfz_gpu.py seed  --it 1 --cond J1 → J0 의 회차 1 기록 · 교훈을 복사하고 그 롤아웃에서 사례 (cases_1.json) 를 만듦 (회차 1 롤아웃에는 사례가 없어 J0 과 같음)"""
import json, os, re, sys, math, time, random, argparse, collections, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig
import tfe_prompts as Q
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["round", "val", "seed", "prompt"]); ap.add_argument("--ids", default=""); ap.add_argument("--cond", default="J0", choices=["J0", "J1", "J2"]); ap.add_argument("--it", type=int, required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tag", default=os.environ.get("TFZ_TAG", "tfz")); ap.add_argument("--tbv", default=""); ap.add_argument("--on", default="val", choices=["val", "exp"]); a = ap.parse_args()  # §30.9: --tag tfz2 (새 묶음), --tbv k5|k8 (J2 표 변형), --on exp (경험용에서 다수결, 회차 0 비교)
P = os.environ["AFF_ROOT"]; O = f"{P}/out/{a.tag}"; COND = a.cond; TB = "J2" if COND == "J2" else "J0"; CASES = COND in ("J1", "J2"); NCASE = 3
R_ = (f"{O}/prompt" if a.mode == "prompt" else f"{O}/run_{COND}{a.tbv}" + ("_smoke" if a.limit else "")); os.makedirs(R_, exist_ok=True)
G_ = 5; TEMP = .7; s = "c"; K = 5; KP = 5; NV = 5; NEED = (NV + 2) // 2
EV = json.load(open(f"{O}/groups_exp_{TB}{a.tbv}.json")); SC = json.load(open(f"{O}/groups_val_{TB}{a.tbv}.json")); PH = json.load(open(f"{O}/photo.json"))
for g in EV + SC:  # §18.11 2: 기본 후보 표시 (판단 · 추출 · 판정 모두)
    for c in g["cands"]:
        if "3" in c["srcs"]: c["desc"] = re.sub(r"^C(\d+): ", r"C\1 (default candidate): ", c["desc"]); c["default"] = True
DG = json.load(open(f"{O}/diag_{TB}{a.tbv}.json"))["diag"]
if a.mode == "val" and a.on == "exp": SC = list(EV)  # §30.9 보기 수 비교: 경험용에서 경험 없이 (회차 0) 다수결
ADD28 = "how many methods produced the same region, whether it is the whole object or a part of it, "  # §28.2 표 추가 두 가지를 머리말 · 교훈 규칙에도 (내 추가, §28.3)
HDR = Q.HDR[s].replace("(the kind of method that produced each one, ", "(the kind of method that produced each one, " + ADD28) if TB == "J0" else "Candidate regions for this instruction (the name of each region, whether it is the whole object or a part of it, and how many methods produced the same region):"
assert TB != "J0" or ADD28 in HDR
def fmt(d): return Q.fmt(d, s) if TB == "J0" else d  # J2: 이름을 가리지 않음
TRAIN = [g for g in EV if g["cands"]]
if a.limit: TRAIN, SC = TRAIN[:a.limit], SC[:a.limit]
if a.mode != "prompt": m = AutoModelForMultimodalLM.from_pretrained(f"{P}/models/Qwen3.5-27B", dtype=torch.bfloat16, device_map={"": 0}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval(); proc = AutoProcessor.from_pretrained(f"{P}/models/Qwen3.5-27B")  # prompt 모드: 모델 안 부름
LAST_NIN = 0
def gen(text, mx, im=None, temp=None, seed=0, lp_n=0):  # tfl_gpu.gen 그대로 (표본 하나에 generate 한 번). lp_n > 0: 고른 글자 자리의 로그 확률도 돌려줌 (§28.3 기록 추가)
    x = proc.apply_chat_template([{"role": "user", "content": ([{"type": "image", "image": im}] if im is not None else []) + [{"type": "text", "text": text}]}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda")
    kw = dict(do_sample=True, temperature=temp, top_p=1.0, top_k=0) if temp else dict(do_sample=False)
    torch.manual_seed(seed)
    with torch.no_grad(): o = m.generate(**x, max_new_tokens=mx, return_dict_in_generate=True, output_logits=bool(lp_n), **kw)
    global LAST_NIN; LAST_NIN = int(x["input_ids"].shape[-1])  # §30.9 입력 길이 기록
    sq = o.sequences[0, x["input_ids"].shape[-1]:]; t = proc.batch_decode(sq[None], skip_special_tokens=True)[0]
    return (t, choice_lp(sq.tolist(), o.logits, lp_n)) if lp_n else t
def _tid(s_):
    ids = proc.tokenizer.encode(s_, add_special_tokens=False); return ids[0] if len(ids) == 1 else None
if a.mode != "prompt": DIG = [_tid(str(d)) for d in range(10)]; CDIG = [_tid(f"C{d}") for d in range(10)]; assert all(v is not None for v in DIG), DIG
CHC = re.compile(r'"choice"\s*:\s*"\s*C$'); CHP = re.compile(r'"choice"\s*:\s*"\s*$')
def choice_lp(ids, logits, n):
    """선택지 번호가 정해지는 생성 자리를 찾아, 그 자리의 원래 로짓 (온도 · top-k 적용 전, output_logits) 으로 log_softmax 를 구하고 표 번호 0..n-1 의 값을 저장.
    "C" 다음 숫자 토큰 (digit) 또는 "C<숫자>" 한 토큰 (Cdigit) 두 경우. JSON 꼴이 아니면 notfound."""
    assert n <= 10
    for i in range(min(len(ids), 60)):
        pre = proc.tokenizer.decode(ids[:i], skip_special_tokens=True); cur = proc.tokenizer.decode([ids[i]], skip_special_tokens=True)
        if CHC.search(pre) and cur[:1].isdigit(): tab, how = DIG, "digit"
        elif CHP.search(pre) and re.match(r"C\d", cur): tab, how = CDIG, "Cdigit"
        else: continue
        if any(tab[j] is None for j in range(n)): return dict(how=how + "_notoken", pos=i)
        ls = torch.log_softmax(logits[i][0].float(), -1); lp = [float(ls[tab[j]]) for j in range(n)]
        return dict(how=how, pos=i, lp=lp, mass=float(sum(math.exp(v) for v in lp)), tok=cur)
    return dict(how="notfound")
def js(t):
    mm = re.search(r"\{.*\}", t, re.S)
    try: return json.loads(mm.group(0)) if mm else {}
    except Exception: return {}
def fit(im): sc = 1024 / max(im.size); return im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc)))) if sc < 1 else im
def relabel(g, perm):
    new = {cid: j for j, cid in enumerate(perm)}; C = {c["cid"]: c for c in g["cands"]}
    return "\n".join(re.sub(r"\bC(\d+)\b", lambda mm: f"C{new[int(mm.group(1))]}" if int(mm.group(1)) in new else mm.group(0), fmt(C[cid]["desc"])) for cid in perm)
def visible(l, it): return l["score"] >= 2 and l.get("judged_it") == it
CUR = {"it": 0}
def scope(l): return l.get("scope", "this_action")
def live(l): return l["score"] > 0  # §18.21 3: 점수 ≤ 0 빼둠
def pick(L, cat, cond):  # §18.21 2: 같은 범주 this_action 상위 K + all_actions 상위 KP
    xs = [l for l in sorted(L, key=lambda l: (-l["score"], l["no"])) if live(l) and cond(l)]
    return [l for l in xs if scope(l) == "this_action" and l["cat"] == cat][:K] + [l for l in xs if scope(l) == "all_actions"][:KP]
def lessons_for(L, cat): return pick(L, cat, lambda l: visible(l, CUR["it"]))
def les_txt(rs): return ("Lessons learned from other images (use them only if they apply to this instruction):\n" + "\n".join(f"{n + 1}. {r['text']}" for n, r in enumerate(rs)) + "\n") if rs else ""
def sel_text(g, perm, rs, ctx=""): return ctx + Q.SEL.format(instr=g["trps"], hdr=HDR, table=relabel(g, perm), lessons=les_txt(rs))  # 판단 모델에 넣는 글 (사진은 따로)
def select(g, L, im, perm=None, temp=None, seed=0, rs=None, ctx=""):
    perm = perm or sorted(c["cid"] for c in g["cands"]); rs = lessons_for(L, g["cat"]) if rs is None else rs
    t, lp = gen(sel_text(g, perm, rs, ctx), 300, im, temp, seed, lp_n=len(perm))
    ch = str(js(t).get("choice", "")).strip(); mm = re.fullmatch(r"C(\d+)", ch); how = "json"
    if not (mm and int(mm.group(1)) < len(perm)):
        xs = [int(x) for x in re.findall(r"\bC(\d+)\b", t) if int(x) < len(perm)]; how = "last" if xs else "fail"; j = xs[-1] if xs else None
    else: j = int(mm.group(1))
    cid = perm[j] if j is not None else None; iou = next((c["iou"] for c in g["cands"] if c["cid"] == cid), 0.0)
    dc = next((c["cid"] for c in g["cands"] if c.get("default")), None)
    lpc = {str(perm[q]): v for q, v in enumerate(lp["lp"])} if lp.get("lp") else None  # 후보 번호 (cid) 기준 로그 확률 (온도 1, 전체 어휘 기준)
    return dict(raw=t, cid=cid, iou=iou, how=how, perm=perm, n_rules=len(rs), rules=[r["no"] for r in rs], is_default=cid is not None and cid == dc,
                lp=lpc, lp_how=lp["how"], lp_mass=lp.get("mass"), lp_tok=lp.get("tok"))
# 추출 프롬프트: tfl_gpu.XK → XKD (진단 글) + 범위 연산 (§18.21) 그대로
XK = """You are reviewing a selector model. For the instruction below, the selector was given ONLY the original photo and a table of candidate regions, and chose the one candidate that best answers the instruction. The selector does NOT see any IoU or correctness information. It was run {G} times; each time the candidates were shuffled and renumbered. The choices below are mapped back to the numbering of this table.
Instruction: {instr}
Candidate table (each line: the kind of method that produced the candidate, its size and position relative to the object, its relations to other candidates). The IoU after each line is given only to you, to tell which candidates were right:
{table}
{default}
The selector's choices, each marked as keeping the default candidate or changing from it, and followed by a diagnosis computed from the correct region (this diagnosis is reliable; base your explanation on it):
{choices}
Best candidate in the table: {best}{ref}
Current lessons for the selector (same kind of action), with their scores:
{lessons}
Compare the high-IoU candidates with the selector's low-IoU choices. In one or two sentences, explain what in the table (or in the photo) led the selector to the low-IoU choices, that is, the selector's mistake.
Then give at most 2 operations on the lessons that would help the selector avoid this mistake:
{{"op": "ADD", "text": "..."}} adds a new lesson;
{{"op": "EDIT", "no": n, "text": "..."}} improves lesson n;
{{"op": "UPVOTE", "no": n}} means lesson n already describes this mistake well;
{{"op": "DOWNVOTE", "no": n}} means following lesson n would have led to a low-IoU choice here.
Rules for lesson text: the selector can use only what it sees, so a lesson may refer only to information in the table (whether a candidate is the default candidate, the kind of method, size and position relative to the object, number of pieces, relations to other candidates) and to what can be seen in the photo; never refer to IoU, correctness or the correct region. A lesson may say when to keep the default candidate and when to change it, with the condition (from the table or the photo) that tells the two cases apart. It must apply to other instructions and objects; do not name any specific object, do not quote the instruction, do not mention candidate numbers or their order in the table; at most 32 words.
Answer in JSON: {{"mistake": "...", "ops": [ ... ]}}"""
XKD = (XK.replace("The IoU after each line is given only to you, to tell which candidates were right:", "The verdict after each line (correct or wrong, computed from the correct region) is given only to you:")
       .replace("Compare the high-IoU candidates with the selector's low-IoU choices. In one or two sentences, explain what in the table (or in the photo) led the selector to the low-IoU choices", "Compare the correct candidates with the selector's wrong choices. In one or two sentences, explain what in the table (or in the photo) led the selector to the wrong choices")
       .replace("would have led to a low-IoU choice here", "would have led to a wrong choice here"))
assert XKD.count("IoU") == 2
SCOPE_OPS = ('{{"op": "ADD", "text": "...", "scope": "this_action" or "all_actions"}} adds a new lesson;\n{{"op": "EDIT", "no": n, "text": "...", "scope": "this_action" or "all_actions"}} improves lesson n;',
             'Use "all_actions" only if the lesson does not depend on the kind of action in the instruction and would hold for any instruction; otherwise "this_action". ')
XT = (XKD.replace('{{"op": "ADD", "text": "..."}} adds a new lesson;\n{{"op": "EDIT", "no": n, "text": "..."}} improves lesson n;', SCOPE_OPS[0])
      .replace("Current lessons for the selector (same kind of action), with their scores:", "Current lessons for the selector (this kind of action, and lessons for all actions), with their scores:")
      .replace("at most 32 words.\nAnswer in JSON", "at most 32 words. " + SCOPE_OPS[1] + "\nAnswer in JSON"))
assert SCOPE_OPS[1] in XT and '"scope": "this_action" or "all_actions"' in XT
if TB == "J0":  # §28.2 두 가지 (경로 수 · 물체 전체 / 부위) 를 추출 표 설명 · 교훈 규칙에 더함
    XT = (XT.replace("Candidate table (each line: the kind of method that produced the candidate, ", "Candidate table (each line: the kind of method that produced the candidate, " + ADD28)
          .replace("(whether a candidate is the default candidate, the kind of method, ", "(whether a candidate is the default candidate, the kind of method, " + ADD28))
    assert XT.count(ADD28) == 2
if TB == "J2":  # §28.B: 교훈에 쓸 수 있는 표 정보만 J2 표에 맞춤
    XT = (XT.replace("Candidate table (each line: the kind of method that produced the candidate, its size and position relative to the object, its relations to other candidates).", "Candidate table (each line: the name of the region, whether it is the whole object or a part of it, and how many methods found it).")
          .replace("(whether a candidate is the default candidate, the kind of method, size and position relative to the object, number of pieces, relations to other candidates)", "(whether a candidate is the default candidate, the name of the region, whether it is the whole object or a part of it, the number of methods that found it)"))
    assert "the name of the region, whether it is the whole object or a part of it, the number of methods" in XT and "how many methods found it" in XT
if a.tbv.endswith("nl"):  # §30.18-4 표시 없는 표 (tfz_labwhy.py 가 만든 groups_*_J2k5nl): 머리말 · 교훈 규칙에서도 "물체 전체인지 부위인지" 를 뺌. 다른 tbv 는 그대로
    HDR = HDR.replace("the name of each region, whether it is the whole object or a part of it, and how many", "the name of each region and how many")
    XT = XT.replace("the name of the region, whether it is the whole object or a part of it, and how many methods found it", "the name of the region and how many methods found it").replace("the name of the region, whether it is the whole object or a part of it, the number of methods", "the name of the region, the number of methods")
    assert "whole object" not in HDR and "whether it is the whole object" not in XT, (HDR, XT)
BAN = re.compile(r"\bIoU\b|intersection over union|overlap score|ground truth|correct region", re.I)
KN = {"location": "wrong location", "one_of_several": "only one of several parts", "whole_object": "whole object", "too_small": "too small", "spill": "too large", "partial": "partial overlap"}
def verdict(g, c): return "correct" if c["iou"] >= .5 else f"wrong ({KN.get(DG[g['id']]['cands'][str(c['cid'])]['kind'], 'wrong')})"
def case_txt(g, roll, with_default=False):
    D = DG[g["id"]]["cands"]; NI = with_default  # §18.21 1: 추출 입력만 IoU 숫자 없이
    tab = "\n".join((f"{fmt(c['desc'])} -> {verdict(g, c)}" if NI else f"{fmt(c['desc'])} -> IoU {c['iou']:.2f}") for c in sorted(g["cands"], key=lambda c: c["cid"]))
    iv = lambda x: "" if NI else f" (IoU {x:.2f})"
    dc = next((c for c in g["cands"] if c.get("default")), None)
    mark = lambda r: ("" if not with_default else (" [kept the default candidate]" if dc and r["cid"] == dc["cid"] else (" [changed from the default candidate]" if dc else "")))
    ch = "\n".join(f"Run {k + 1}: " + (f"C{r['cid']}{iv(r['iou'])}{mark(r)} - {D[str(r['cid'])]['text']}" if r["cid"] is not None else ("no valid choice" if NI else "no valid choice (IoU 0.00)")) for k, r in enumerate(roll))
    b = max(g["cands"], key=lambda c: c["iou"]); best = f"C{b['cid']}{iv(b['iou'])} - {D[str(b['cid'])]['text']}"
    if not with_default: return tab, ch, best
    dl = (f"Default candidate: {fmt(dc['desc'])} -> " + D[str(dc['cid'])]['text'] + " (the candidate the pipeline outputs when the selector does not change anything)" if dc else "There is no default candidate in this table.")
    return tab, ch, best, dl
def extract(g, roll, L, ref=None):
    tab, ch, best, dl = case_txt(g, roll, True)
    cur = pick(L, g["cat"], lambda l: True); lt = "\n".join(f"{l['no']}. [score {l['score']}] [{scope(l)}] {l['text']}" for l in cur) or "(none yet)"
    rf = f"\nNone of the runs chose a correct candidate. For reference, the candidate that best matches the correct region is C{ref}." if ref is not None else ""
    dc = next((c for c in g["cands"] if c.get("default")), None)
    if ref is not None and dc and dc["iou"] >= .5:  # §18.19 2
        rf = f"\nNone of the runs chose a correct candidate. The default candidate C{dc['cid']} was also correct, but every run changed away from it: {DG[g['id']]['cands'][str(dc['cid'])]['text']}" + f" For reference, the candidate that best matches the correct region is C{ref}."
    t = gen(XT.format(G=G_, instr=g["trps"], table=tab, default=dl, choices=ch, best=best, ref=rf, lessons=lt), 600); j = js(t); ops = [o for o in (j.get("ops") or [])[:2] if isinstance(o, dict)]
    ban = [o for o in ops if BAN.search(str(o.get("text") or ""))]; return dict(raw=t, mistake=j.get("mistake"), ops=[o for o in ops if o not in ban], banned=ban, seen=[l["no"] for l in cur], ref=ref)
VK = """A lesson was written for a selector model that chooses, from a table of candidate regions, the one region that answers an instruction. The selector sees only the photo and the table (no IoU).
Lesson: {lesson}
Check the lesson against this case.
Instruction: {instr}
Candidate table, with the IoU of each candidate (for you only):
{table}
Best candidate in the table: {best}
For reference only (not what you are judging), the selector's actual choices, each with a diagnosis computed from the correct region:
{choices}
Question: suppose a selector strictly follows this lesson when choosing from this table. Which candidate would the lesson lead it to? Judge only where following the lesson leads, not whether the lesson explains what the selector actually did.
"agree": following the lesson leads to the best candidate or another candidate with IoU of at least 0.5.
"contradict": following the lesson leads to a candidate with IoU below 0.5.
"not_applicable": the condition of the lesson does not hold in this case.
Answer in JSON, verdict first, with a one-sentence reason: {{"verdict": "agree|contradict|not_applicable", "led_to": "C<id> or null", "why": "..."}}"""
def judge(l, g, roll):
    tab, ch, best = case_txt(g, roll); t = gen(VK.format(lesson=l["text"], instr=g["trps"], table=tab, choices=ch, best=best), 600); j = js(t)
    mv = str(j.get("verdict", "")).lower(); lt = str(j.get("led_to") or ""); mm = re.fullmatch(r"C(\d+)", lt.strip()); C = {c["cid"]: c for c in g["cands"]}
    if mv == "not_applicable": v = mv
    elif mm and int(mm.group(1)) in C: v = "agree" if C[int(mm.group(1))]["iou"] >= .5 else "contradict"
    else: v = mv if mv in ("agree", "contradict") else "parse_fail"
    led_def = bool(mm and int(mm.group(1)) in C and C[int(mm.group(1))].get("default"))
    return dict(verdict=v, model_verdict=mv or None, led_to=lt or None, led_default=led_def, why=j.get("why"), raw=t)
def vote(L, ex, it):
    GI = {g["id"]: g for g in TRAIN}; V_ = []; rng = random.Random(it)
    for l in L:
        if not live(l): continue
        own = [gid for gid in ex if any(h[1] == gid for h in l["hist"])]
        same = (lambda gid: GI[gid]["cat"] != l["cat"]) if scope(l) == "all_actions" else (lambda gid: GI[gid]["cat"] == l["cat"])
        oth = sorted(gid for gid in ex if same(gid) and gid not in own); rng.shuffle(oth)
        ok = 0
        for gid in own + oth[:3]:
            r = judge(l, GI[gid], ex[gid]["roll"]); V_.append(dict(no=l["no"], gid=gid, own=gid in own, **{k: v for k, v in r.items()}))
            if r["verdict"] == "contradict": l["score"] -= 1; l["hist"].append((it, gid, "VOTE_DOWN"))
            ok += r["verdict"] in ("agree", "contradict", "not_applicable")
        if ok: l["judged_it"] = it
    return V_
def apply_ops(L, ex, g, it):
    nxt = max([l["no"] for l in L], default=0) + 1; byno = {l["no"]: l for l in L}; log = []
    for op in ex["ops"]:
        if not isinstance(op, dict): continue
        o = str(op.get("op", "")).upper(); txt = str(op.get("text") or "").strip()
        try: n = int(op.get("no"))
        except Exception: n = None
        tgt = byno.get(n) if n is not None and n in ex["seen"] else None
        sc = str(op.get("scope") or "").strip().lower(); sc = sc if sc in ("this_action", "all_actions") else None
        if o == "ADD" and txt: l = dict(no=nxt, cat=g["cat"], text=txt, score=2, hist=[(it, g["id"], "ADD")], scope=sc or "this_action"); L.append(l); byno[nxt] = l; nxt += 1; log.append(("ADD", l["no"]))
        elif o == "EDIT" and tgt and txt:
            tgt["text"] = txt; tgt["score"] += 1; tgt["hist"].append((it, g["id"], "EDIT")); log.append(("EDIT", n))
            if sc: tgt["scope"] = sc
        elif o == "UPVOTE" and tgt: tgt["score"] += 1; tgt["hist"].append((it, g["id"], "UP")); log.append(("UP", n))
        elif o == "DOWNVOTE" and tgt: tgt["score"] -= 1; tgt["hist"].append((it, g["id"], "DOWN")); log.append(("DOWN", n))
        else: log.append(("SKIP", o))
    return log
# §28.B J1 · J2: 풀어 본 사례 (ExpeL §4.2 · §4.3, references X12). 지시문 문장 임베딩 = all-mpnet-base-v2 평균 풀링 · 정규화 (§21 과 같은 구현)
EMB = {}
if CASES and a.mode != "prompt":
    from transformers import AutoTokenizer, AutoModel
    etok = AutoTokenizer.from_pretrained("sentence-transformers/all-mpnet-base-v2"); emod = AutoModel.from_pretrained("sentence-transformers/all-mpnet-base-v2").eval()
    allq = {g["id"]: g["trps"] for g in EV + SC}; ks = sorted(allq)
    with torch.no_grad():
        for i in range(0, len(ks), 32):
            b = etok([allq[k] for k in ks[i:i + 32]], padding=True, truncation=True, return_tensors="pt"); h = emod(**b).last_hidden_state; mk = b["attention_mask"].unsqueeze(-1).float()
            e = (h * mk).sum(1) / mk.sum(1).clamp(min=1e-9); e = torch.nn.functional.normalize(e, dim=-1)
            for k, v in zip(ks[i:i + 32], e): EMB[k] = v
    del emod
def retrieve(gid, cases, excl):
    pool = [c for c in cases.values() if not (excl and c["id"] == gid)]
    pool.sort(key=lambda c: (-float(EMB[gid] @ EMB[c["id"]]), c["id"])); return pool[:NCASE]
def case_ctx(gid, cases, excl):
    if not CASES or not cases: return "", []
    cs = retrieve(gid, cases, excl)
    if not cs: return "", []
    t = "Solved examples from other images (text only; their photos are not shown). Each gives the instruction, the candidate table, the chosen region and the reason:\n" + "".join(
        f"Example {n + 1}:\nInstruction: {c['trps']}\n{HDR}\n{c['table']}\nChosen: {c['choice']}. Reason: {c['reason']}\n\n" for n, c in enumerate(cs)) + "Now the current image and instruction:\n"
    return t, [c["id"] for c in cs]
RSN = """Instruction: {instr}
{hdr}
{table}
The region that answers this instruction is {ch}. In one sentence (at most 25 words), say what in the photo or the table makes {ch} the region that answers the instruction."""
def make_cases(roll, cases):
    """롤아웃에서 IoU ≥ 0.5 인 고름이 있는 사진마다 사례 하나 (처음 맞은 실행의 표 · 번호), 이유는 탐욕 한 문장. 같은 사진은 새 회차 것으로 바꿈."""
    GI = {g["id"]: g for g in TRAIN}; new = 0
    for gid, rr in roll.items():
        ok = [r for r in rr if r["cid"] is not None and r["iou"] >= .5]
        if not ok: continue
        r = ok[0]; g = GI[gid]; tab = relabel(g, r["perm"]); ch = f"C{r['perm'].index(r['cid'])}"
        why = gen(RSN.format(instr=g["trps"], hdr=HDR, table=tab, ch=ch), 60, fit(Image.open(g["image"]).convert("RGB"))).strip().split("\n")[0][:300]
        cases[gid] = dict(id=gid, trps=g["trps"], table=tab, choice=ch, reason=why); new += 1
    return new
def lpstat(rr):  # 로그 확률 기록 점검: 찾은 비율, 유효 번호 확률 합 평균, 고른 번호 = 로그 확률 1 등 비율 (탐욕이면 1 이어야 함)
    ok = [r for r in rr if r.get("lp")]; top = [r for r in ok if r["cid"] is not None and max(r["lp"], key=lambda k: r["lp"][k]) == str(r["cid"])]
    return f"lp {len(ok)}/{len(rr)} {dict(collections.Counter(r.get('lp_how') for r in rr))} 합 {sum(r['lp_mass'] for r in ok) / max(1, len(ok)):.3f} 1등=고름 {len(top)}/{len(ok)}"
def dump(obj, f): json.dump(obj, open(f + ".tmp", "w"), indent=1, ensure_ascii=False); os.replace(f + ".tmp", f)
if a.mode == "prompt":  # 발표 그림용 (2026-11-23): 판단 모델에 넣는 글 원문만 sel_text 로 뽑음, 모델 안 부름. 회차 0 확인용 k = 0 과 같은 꼴 (원래 순서, 교훈 · 사례 없음)
    want = [x for x in a.ids.split(",") if x]; out = {}
    for g in EV + SC:
        if g["id"] in want: perm = sorted(c["cid"] for c in g["cands"]); out[g["id"]] = dict(text=sel_text(g, perm, []), hdr=HDR, table=relabel(g, perm), instr=g["trps"], cands=[{k_: c.get(k_) for k_ in ("cid", "srcs", "iou", "pool_idx", "name", "label", "cover", "npath", "default", "members")} for c in g["cands"]])
    dump(out, f"{R_}/prompt_{TB}.json"); print("TFZ_PROMPT", TB, list(out), flush=True); sys.exit(0)
F_ = f"{R_}/log.json"; t0 = time.time()
LOG = json.load(open(F_)) if os.path.exists(F_) else dict(cfg=dict(G=G_, temp=TEMP, top_p=1.0, top_k=0, data="tfz RAGNet", ids=[g["id"] for g in TRAIN], design="§28.3 (= §18.21 + 다수결 §18.23)", no_merge=True, K=K, Kp=KP, tell_default=True, diag_text=True, scope=True, retire0=True, cap=None), iters=[])
if a.mode == "val":
    k_ = a.it; L = json.load(open(f"{R_}/lessons_{k_}.json")) if k_ else []; FV = f"{R_}/val{'exp' if a.on == 'exp' else ''}_{k_}.json"; OUT = json.load(open(FV)) if os.path.exists(FV) else {}
    CS = json.load(open(f"{R_}/cases_{k_}.json")) if (CASES and k_) else {}
    for n, g in enumerate(SC):
        if g["id"] in OUT: continue
        if not g["cands"]: OUT[g["id"]] = dict(runs=[], pick=None, how="후보 없음", iou=PH[g["id"]]["empty_iou"], iou127=PH[g["id"]].get("empty_iou127"), is_default=False, agree=0.0, k0=None, k0_iou=PH[g["id"]]["empty_iou"], votes={}); continue
        tp0 = time.time(); im = fit(Image.open(g["image"]).convert("RGB")); rs0 = pick(L, g["cat"], lambda l: visible(l, k_)); cids = sorted(c["cid"] for c in g["cands"]); runs = []; ctx, cid_ = case_ctx(g["id"], CS, False)
        for k in range(NV):
            perm, rs = cids[:], rs0[:]
            if k: random.Random(f"{g['id']}|cand|{k}").shuffle(perm); random.Random(f"{g['id']}|les|{k}").shuffle(rs)
            x = select(g, L, im, perm, rs=rs, ctx=ctx); x.update(k=k, cases=cid_, nin=LAST_NIN); runs.append(x)
        C = {c["cid"]: c for c in g["cands"]}; dc = next((c["cid"] for c in g["cands"] if c.get("default")), None)
        cnt = collections.Counter(x["cid"] for x in runs if x["cid"] is not None); top = cnt.most_common()
        if top and top[0][1] >= NEED: pk_, how = top[0][0], "다수"
        elif dc is not None: pk_, how = dc, "갈림→기본"
        elif top and (len(top) == 1 or top[0][1] > top[1][1]): pk_, how = top[0][0], "갈림→최다(기본 없음)"
        else: pk_, how = runs[0]["cid"], "갈림→k0(기본 없음)"
        OUT[g["id"]] = dict(runs=runs, pick=pk_, how=how, iou=C[pk_]["iou"] if pk_ is not None else PH[g["id"]]["empty_iou"], iou127=(C[pk_].get("iou127") if pk_ is not None else PH[g["id"]].get("empty_iou127")), is_default=pk_ is not None and pk_ == dc, agree=(top[0][1] / NV) if top else 0.0,
                            k0=runs[0]["cid"], k0_iou=C[runs[0]["cid"]]["iou"] if runs[0]["cid"] is not None else 0.0, votes={str(c_): v for c_, v in cnt.items()}, sec=round(time.time() - tp0, 1), ncand=len(g["cands"]))
        if n % 10 == 0: dump(OUT, FV); print(f"val{k_} {n + 1}/{len(SC)} {time.time() - t0:.0f}s 교훈 {len(rs0)} 표 {dict(cnt)} → C{pk_} ({how})", flush=True)
    dump(OUT, FV); v = list(OUT.values())
    import numpy as np  # 회차 한 줄 요약 (2026-11-23 사용자): mIoU · v1 대비 (영상 묶음 붓스트랩 2000, seed 0) · 기본 선택 비율 · 잘 되던 사진 손실 → out/tfz/summary.txt
    ids = sorted(OUT); dd = {i: OUT[i]["iou"] - PH[i]["v1"] for i in ids}; GR = collections.defaultdict(list); [GR[PH[i]["group"]].append(i) for i in ids]; GK = sorted(GR); rng = np.random.default_rng(0)
    bs = [np.mean([dd[i] for gk in rng.choice(GK, len(GK)) for i in GR[gk]]) for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    hd = [i for i in ids if any(c.get("default") for c in next(g for g in SC if g["id"] == i)["cands"])]; good = [i for i in ids if PH[i]["v1"] >= .5]
    line = (f"{a.tag} {COND}{a.tbv} {'경험용' if a.on == 'exp' else '확인용'} 회차{k_} n {len(ids)} mIoU {np.mean([OUT[i]['iou'] for i in ids]):.3f} v1 {np.mean([PH[i]['v1'] for i in ids]):.3f} v1대비 {np.mean(list(dd.values())):+.3f} [{lo:+.3f}, {hi:+.3f}] "
            f"기본선택 {sum(OUT[i]['is_default'] for i in hd) / max(1, len(hd)):.1%} ({len(hd)}장 중) 잘되던사진손실 {sum(OUT[i]['iou'] < .5 for i in good)}/{len(good)} 고침 {sum(PH[i]['v1'] < .5 <= OUT[i]['iou'] for i in ids)} {time.strftime('%m-%d %H:%M')}")
    if all(OUT[i].get('iou127') is not None for i in ids) and all('v1_127' in PH[i] for i in ids): line += f" | 정답>127: mIoU {np.mean([OUT[i]['iou127'] for i in ids]):.3f} v1 {np.mean([PH[i]['v1_127'] for i in ids]):.3f}"  # 사용자 2026-11-24: 두 기준 다 저장
    open(f"{O}/summary{'_smoke' if a.limit else ''}.txt", "a").write(line + "\n"); print("TFZ_SUMMARY", line, flush=True)
    print(f"TFZ_VAL {k_} mIoU {sum(x['iou'] for x in v) / len(v):.3f} v1 {sum(PH[i]['v1'] for i in OUT) / len(v):.3f} 기본 {sum(x['is_default'] for x in v)}/{len(v)} 갈림 {sum(x['how'].startswith('갈림') for x in v)} "
          f"일관성 {sum(x['agree'] for x in v) / len(v):.2f} 실패 {sum(r['how'] == 'fail' for x in v for r in x['runs'])} {lpstat([r for x in v for r in x['runs']])} {time.time() - t0:.0f}s", flush=True); sys.exit(0)
it = a.it
if a.mode == "seed":  # J1: 회차 1 = J0 회차 1 (사례 없음) → 기록 · 교훈 복사, 그 롤아웃에서 사례
    assert COND == "J1" and it == 1
    J0L = json.load(open(f"{O}/run_J0/log.json")); assert len(J0L["iters"]) >= 1
    LOG = dict(cfg=dict(LOG["cfg"], seeded_from="run_J0 회차 1"), iters=[J0L["iters"][0]]); dump(LOG, F_); dump(J0L["iters"][0]["lessons"], f"{R_}/lessons_1.json")
    CS = {}; nn = make_cases(J0L["iters"][0]["roll"], CS); dump(CS, f"{R_}/cases_1.json"); print("TFZ_SEED J1 사례", nn, f"{time.time() - t0:.0f}s"); sys.exit(0)
if len(LOG["iters"]) >= it: print("이미 있음", it); sys.exit(0)
assert len(LOG["iters"]) == it - 1, (len(LOG["iters"]), it)
L = json.loads(json.dumps(LOG["iters"][-1]["lessons"])) if LOG["iters"] else []; CUR["it"] = it - 1
roll, ex, oplog, elig = {}, {}, {}, {}; L0 = json.loads(json.dumps(L))  # 회차 안 ℰ 고정
CS = json.load(open(f"{R_}/cases_{it - 1}.json")) if (CASES and it > 1) else {}
for n, g in enumerate(TRAIN):
    im = fit(Image.open(g["image"]).convert("RGB")); cids = sorted(c["cid"] for c in g["cands"]); rr = []; ctx, cid_ = case_ctx(g["id"], CS, True)
    for k in range(G_):
        perm = cids[:]; random.Random(f"{g['id']}|{it}|{k}").shuffle(perm); x = select(g, L0, im, perm, TEMP, seed=hash((it, k, n)) % 2**31, ctx=ctx); x["cases"] = cid_; rr.append(x)
    roll[g["id"]] = rr; ious = [r["iou"] for r in rr]; best = max(g["cands"], key=lambda c: c["iou"])
    if max(ious) >= .5 and min(ious) < .5: elig[g["id"]] = ("mixed", None)
    elif max(ious) < .5 and best["iou"] >= .5: elig[g["id"]] = ("allwrong", best["cid"])
    print(f"it{it} {n + 1}/{len(TRAIN)} {time.time() - t0:.0f}s {g['cat']} ious {[round(x, 2) for x in ious]} 기본 {sum(r['is_default'] for r in rr)}/5 {elig.get(g['id'], ('-',))[0]}", flush=True)
for g in TRAIN:  # 상한 없음 (§28.3)
    if g["id"] in elig: kd, ref = elig[g["id"]]; ex[g["id"]] = dict(kind=kd, roll=roll[g["id"]], **extract(g, roll[g["id"]], L0, ref=ref))
print(f"it{it} 추출 {len(ex)} {dict(collections.Counter(e['kind'] for e in ex.values()))} {time.time() - t0:.0f}s", flush=True)
for g in TRAIN:
    if g["id"] in ex: oplog[g["id"]] = apply_ops(L, ex[g["id"]], g, it)
pre = json.loads(json.dumps(L)); votes = vote(L, ex, it); CUR["it"] = it
rec = dict(it=it, roll=roll, eligible={k: v[0] for k, v in elig.items()}, votes=votes, extract={k: {kk: vv for kk, vv in e.items() if kk != "roll"} for k, e in ex.items()}, oplog=oplog,
           lessons_pre=pre, lessons=json.loads(json.dumps(L)), visible=[l["no"] for l in L if visible(l, it)])
if CASES: CS2 = json.loads(json.dumps(CS)); rec["new_cases"] = make_cases(roll, CS2); dump(CS2, f"{R_}/cases_{it}.json")
LOG["iters"].append(rec); dump(LOG, F_); dump(L, f"{R_}/lessons_{it}.json")
print(f"TFZ_ROUND it{it} 추출 {len(ex)} (섞인 {sum(e['kind'] == 'mixed' for e in ex.values())}, 모두 틀림 {sum(e['kind'] == 'allwrong' for e in ex.values())})/{len(TRAIN)} IoU 걸러짐 {sum(len(e['banned']) for e in ex.values())} "
      f"반대 표 {sum(v['verdict'] == 'contradict' for v in votes)}/{len(votes)} 읽기 실패 {sum(v['verdict'] == 'parse_fail' for v in votes)} 교훈 {len(L)} 살아있음 {sum(live(l) for l in L)} 정책에 보임 {len(rec['visible'])} "
      f"롤아웃 기본 {sum(r['is_default'] for v in roll.values() for r in v)}/{sum(len(v) for v in roll.values())} 실패 {sum(r['how'] == 'fail' for v in roll.values() for r in v)} {lpstat([r for v in roll.values() for r in v])} {time.time() - t0:.0f}s", flush=True)
print("TFZ_GPU_DONE")
