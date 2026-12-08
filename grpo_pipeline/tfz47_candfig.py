"""design_tfgrpo.md §47: 미팅 슬라이드 "후보 생성" — 방법별 과정 그림 (사용자 2026-11-30 저녁). 개발용만 (test 안 씀), 새 추론 없음 (저장된 풀 · 표 · 중간 파일만).
CPU, env ipeval, cwd $P/ipe, GPU 잡 뒤편 (SW_SIDE). 고르는 규칙은 결과 보기 전 고정 (§47):
  유형 A = 기본 후보 있음 · 기본 IoU < 0.5 · 풀 최고 IoU ≥ 0.7 · 줄인 5 개 (groups_val_J2k5 대표 마스크) 중 IoU ≥ 0.7 있음
  유형 B = 기본 후보 없음 · 풀 최고 ≥ 0.7 · 줄인 5 개 중 ≥ 0.7 있음 (수만 보고)
  계열 조건 = 이름 {3, 3u, E±, S, P, O} · 점 {13, SSpt, Z2-sam3} · 박스 {R, RP} · 조각 {Gsub, K1, K2, KU} 중 세 계열 이상에서
             계열마다 풀 마스크 하나씩 골라 서로 IoU < 0.5 가 되는 조합이 있음 (풀 마스크의 출처 srcs 로 계열을 정함; 합쳐진 마스크는 여러 계열에 속함)
  뽑기 = 유형 A ∧ 계열 조건, 벤치마크마다 id 정렬 → random.Random(0).shuffle → 앞에서부터. 3DOI 먼저 3 장, 모자라면 UMD → ReasonAff 순으로 채움.
그림 (사진마다): 1 원본 + 지시문 · 2 방법 칸 12 개 (위 = 방법 이름, 가운데 = 넣은 것, 아래 = 낸 마스크 최대 3 + "외 n 개") · 3 화살표 + 수 · 4 줄인 5 개 (이름 · 기본 · IoU) · 5 정답.
  넣은 것: 이름 = 글자 (dump concept_text · names5 · parts 이름 · 물체 이름), 점 = bench gen point, 확대 = axes zoom Z2_win, 예시 상자 = axes ex pos/neg,
           Rex 상자 = 저장 안 됨 (글자만), 하위 조각 = 기본 마스크 윤곽 (axes_gran: 기본 마스크 상자 안 조각), L4 조각 = 물체 상자 (pieces box), 같은 이름 합 = 그 이름 부위 마스크 윤곽.
  마스크 칸은 모두 같은 확대 영역 (정답 ∪ 줄인 5 개 마스크의 외접 상자, 25 % 여백, 최소 사진 35 %). 줄인 5 개에 남은 마스크는 방법 칸에서 주황 테두리 + 번호.
출력 figures/final/cand_process/<id>/ (combined.png ≤ 1.5 MB · 1_original · 2_methods · 2_cell_<key> · 3_arrow · 4_top5 · 4_top5_<k> · 5_gt), out/tfz47/candfig.json, T47 줄."""
import json, os, sys, glob, random, itertools, collections, textwrap, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "grpo_pipeline"); import viz as V, tfz_ds
P = os.environ.get("T36_P", os.environ["AFF_ROOT"]); OUTD = "figures/final/cand_process"; os.makedirs(f"{P}/out/tfz47", exist_ok=True)
TAGS = ["tfz2", "tfz4umd", "tfz3ra"]; NM = {"tfz2": "3DOI", "tfz4umd": "UMD", "tfz3ra": "ReasonAff"}; NPICK = 3
FAM = collections.OrderedDict([("이름", {"3", "3u", "E±", "S", "P", "O"}), ("점", {"13", "SSpt", "Z2-sam3"}), ("박스", {"R", "RP"}), ("조각", {"Gsub", "K1", "K2", "KU"})])
FCOL = {"이름": (0, 114, 178), "점": (0, 150, 110), "박스": (215, 120, 0), "조각": (150, 70, 160)}
SRCKO = {"3": "기본", "3u": "점수0.3", "E±": "예시상자", "S": "L1 재질의", "P": "L2 부위", "O": "L2 물체", "R": "L3 Rex", "RP": "L3 부위Rex", "13": "L0 점→SAM", "SSpt": "L0 점→SS",
         "Z2-sam3": "L0 확대", "Gsub": "L0 하위조각", "K1": "L4 조각", "K2": "L4 조각SS", "KU": "L4 조각합"}
CELLS = [("c3", "이름", "기본 후보: v1 이름→SAM3", ["3"]), ("c3v", "이름", "L0 같은 이름 변형→SAM3", ["3u", "E±"]), ("cS", "이름", "L1 이름 5회 재질의→SAM3", ["S"]),
         ("cPO", "이름", "L2 부위·물체 전체→SAM3", ["P", "O"]),
         ("c13", "점", "L0 점→SAM", ["13"]), ("cSS", "점", "L0 점→Semantic-SAM", ["SSpt"]), ("cZ", "점", "L0 확대 (2배)→SAM3", ["Z2-sam3"]), ("cR", "박스", "L3 Rex-Omni 상자→SAM2", ["R", "RP"]),
         ("cG", "조각", "L0 하위 조각", ["Gsub"]), ("cK", "조각", "L4 물체 상자 안 조각", ["K1", "K2"]), ("cKU", "조각", "L4 같은 부위 이름 조각 합", ["KU"])]
LEGEND = ["주황 테두리·번호 = ④에 남은 마스크 (순서)", "노랑 윤곽 = 그 방법이 낸 마스크", "마스크 칸 = ①의 흰 사각 영역", "빨강 십자 = Qwen 점", "하늘색 사각 = 확대 창 / 물체 상자",
          "파랑 · 빨강 사각 = 예시 상자 (양성 · 음성)"]
assert os.path.exists(V.FONT), V.FONT
def F(sz):
    f = V.font(sz); assert isinstance(f, ImageFont.FreeTypeFont), "한글 글꼴 못 읽음"; return f
ORANGE = (255, 140, 0); YEL = (255, 220, 0); GRN = (0, 210, 0)
J = lambda p: json.load(open(p))
def ld(p):
    try: return np.load(p, allow_pickle=False)
    except FileNotFoundError: return None
def rz(m, H, W): return m if m.shape == (H, W) else np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
def gt_of(tag, s, H, W):  # tfz_prep.gt 와 같음 (주 규약 > 0)
    if tfz_ds.cfg(tag)["rag"]: a = np.array(Image.open(s["gt"])); a = (a[..., 0] if a.ndim == 3 else a) > 0; return rz(a, H, W)
    return rz(tfz_ds.gt_raw(s, tag, 0), H, W)
def pair_iou(M):  # tfz_prep.pair_iou
    if not len(M): return np.zeros((0, 0))
    X = M.reshape(len(M), -1).astype(np.float32); I = X @ X.T; a = np.diag(I); U = a[:, None] + a[None, :] - I
    return np.where(U > 0, I / np.maximum(U, 1), 0.0)
def fam_ok(pool, PI):
    fi = {f: [i for i, q in enumerate(pool) if set(q["srcs"]) & S] for f, S in FAM.items()}; fams = [f for f in FAM if fi[f]]
    for k in (4, 3):
        for comb in itertools.combinations(fams, k):
            for pick in itertools.product(*[fi[f] for f in comb]):
                if len(set(pick)) == k and all(PI[a, b] < .5 for a, b in itertools.combinations(pick, 2)): return True, list(comb), [int(x) for x in pick]
    return False, [], []
# ---------- 1 셈: 유형 A · B · 계열 조건 (개발용) ----------
DATA = {}; CNT = {}; ELIG = {}
for tag in TAGS:
    O = f"{P}/out/{tag}"
    if not os.path.exists(f"{O}/photo.json"): print("T47 없음", tag, flush=True); continue
    PH = J(f"{O}/photo.json"); G5 = {g["id"]: g for g in J(f"{O}/groups_val_J2k5.json")}; ids = sorted(i for i in PH if PH[i]["split"] == "val")
    assert set(ids) == set(G5), (tag, len(ids), len(G5))
    A, B_ = [], []
    for sid in ids:
        pool = PH[sid]["pool"]; mx = max([q["iou"] for q in pool] or [0.0]); t5 = max([c["iou"] for c in G5[sid]["cands"]] or [0.0]); dfl = [q for q in pool if "3" in q["srcs"]]
        if dfl and dfl[0]["iou"] < .5 and mx >= .7 and t5 >= .7: A.append(sid)
        if not dfl and mx >= .7 and t5 >= .7: B_.append(sid)
    el = []; why = {}
    for sid in A:
        z = np.load(f"{O}/pool/{sid}.npz"); H, W = [int(v) for v in z["shape"]]; allm = V.unp(z["masks"], H, W)
        ok, comb, pick = fam_ok(PH[sid]["pool"], pair_iou(allm)); why[sid] = dict(ok=ok, fams=comb, pick=pick)
        if ok: el.append(sid)
    CNT[tag] = dict(n=len(ids), typeA=len(A), typeA_rate=round(len(A) / len(ids), 4), typeB=len(B_), typeB_rate=round(len(B_) / len(ids), 4), typeA_fam3=len(el), typeA_fam3_rate=round(len(el) / len(ids), 4),
                    n_with_default=sum(any("3" in q["srcs"] for q in PH[i]["pool"]) for i in ids))
    # 경로별 사진당 평균 후보 수 (사용자 2026-11-30 저녁 2): in = 그 출처가 든 풀 항목 수 (IoU ≥ 0.9 로 합친 뒤; 합쳐진 항목은 여러 출처에 셈), first = 그 출처가 처음 만든 항목 수 (srcs[0], 합이 풀 수)
    SR = ["3", "13", "SSpt", "Z2-sam3", "E±", "Gsub", "3u", "S", "P", "O", "R", "RP", "K1", "K2", "KU"]
    CNT[tag].update(pool_mean=round(float(np.mean([len(PH[i]["pool"]) for i in ids])), 3),
                    per_src_in={st: round(float(np.mean([sum(st in q["srcs"] for q in PH[i]["pool"]) for i in ids])), 3) for st in SR},
                    per_src_first={st: round(float(np.mean([sum(q["srcs"][0] == st for q in PH[i]["pool"]) for i in ids])), 3) for st in SR},
                    default_only=dict(ge50=round(sum(any("3" in q["srcs"] and q["iou"] >= .5 for q in PH[i]["pool"]) for i in ids) / len(ids), 4)))
    ELIG[tag] = el; DATA[tag] = dict(PH=PH, G5=G5, why=why); print("T47_COUNT", tag, json.dumps(CNT[tag], ensure_ascii=False), flush=True)
PICKS = []
for tag in TAGS:
    if len(PICKS) >= NPICK or tag not in ELIG: continue
    lst = sorted(ELIG[tag]); random.Random(0).shuffle(lst); PICKS += [(tag, s) for s in lst[:NPICK - len(PICKS)]]
print("T47_PICKS", PICKS, flush=True)
# ---------- 2 그림 ----------
def wrap(d, text, fnt, w, maxl):
    out = []
    for para in str(text).split("\n"):
        cur = ""
        for tok in para.split(" "):
            t2 = (cur + " " + tok).strip()
            if d.textlength(t2, font=fnt) <= w: cur = t2; continue
            if cur: out.append(cur)
            cur = tok
            while d.textlength(cur, font=fnt) > w and len(cur) > 1:
                k = len(cur)
                while k > 1 and d.textlength(cur[:k], font=fnt) > w: k -= 1
                out.append(cur[:k]); cur = cur[k:]
        if cur: out.append(cur)
    if len(out) > maxl: out = out[:maxl]; out[-1] = out[-1][:max(1, len(out[-1]) - 2)] + "…"
    return out
def text_block(d, xy, lines, fnt, fill=(0, 0, 0), lh=None):
    x, y = xy; lh = lh or int(fnt.size * 1.18)
    for t in lines: d.text((x, y), t, fill=fill, font=fnt); y += lh
    return y
def fit(im, w, h):
    sc = min(w / im.shape[1], h / im.shape[0]); return cv2.resize(im, (max(1, int(im.shape[1] * sc)), max(1, int(im.shape[0] * sc))), interpolation=cv2.INTER_AREA), sc
def dimmed(img, m, col=YEL, k=.35, th=2):
    v = img.astype(np.float32); v[~m] *= k; v = v.astype(np.uint8)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(v, cs, -1, col, th); return v
def roi_of(masks, H, W, pad=.25, mn=.35):
    u = np.logical_or.reduce([m for m in masks if m is not None and m.any()] or [np.ones((H, W), bool)]); ys, xs = np.nonzero(u)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w = max((x1 - x0) * (1 + 2 * pad), mn * W); h = max((y1 - y0) * (1 + 2 * pad), mn * H)
    x0, x1 = int(max(0, cx - w / 2)), int(min(W, cx + w / 2)); y0, y1 = int(max(0, cy - h / 2)), int(min(H, cy + h / 2)); return x0, x1, y0, y1
def thumb(img, m, R, box, col=YEL):
    x0, x1, y0, y1 = R; cr = dimmed(img[y0:y1, x0:x1], m[y0:y1, x0:x1], col, th=3); t, _ = fit(cr, box, box); return t, float(m[y0:y1, x0:x1].sum() / max(1, m.sum()))
def paste(c, arr, xy): c.paste(Image.fromarray(arr), (int(xy[0]), int(xy[1])))
def draw_input(img, key, info, w, h):
    """가운데 칸: 원본 위에 넣은 것. 반환 (그림, 글 줄들, 빠진 것)"""
    v, sc = fit(img.copy(), w, h); v = v.copy(); miss = []; lines = []
    S = lambda p: (int(p[0] * sc), int(p[1] * sc))
    def rect(b, col, t=2):  # b = x0, x1, y0, y1
        cv2.rectangle(v, S((b[0], b[2])), S((b[1], b[3])), col, t)
    def pt(p):
        x, y = S(p); cv2.circle(v, (x, y), 7, (255, 255, 255), -1); cv2.circle(v, (x, y), 7, (0, 0, 0), 2); cv2.drawMarker(v, (x, y), (230, 0, 0), cv2.MARKER_CROSS, 12, 2)
    def outline(m, col, t=2):
        mm = cv2.resize(m.astype(np.uint8), (v.shape[1], v.shape[0]), interpolation=cv2.INTER_NEAREST); cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(v, cs, -1, col, t)
    if key == "c3": lines = [f'"{info["text"]}"']
    elif key == "c3v":
        lines = [f'"{info["text"]}"', "점수 ≥ 0.3 합 / 예시 상자"]
        if info.get("pos") is not None: x0, y0, x1, y1 = info["pos"]; rect((x0, x1, y0, y1), (0, 120, 255), 2)
        else: miss.append("예시 상자")
        for b in info.get("neg", []): x0, y0, x1, y1 = b; rect((x0, x1, y0, y1), (230, 0, 0), 2)
    elif key == "cS":
        c = info.get("samples") or []
        if not c: miss.append("뽑은 이름")
        lines = [f'"{t}" ×{n}' for t, n in c[:3]] + ([f"외 {len(c) - 3}개"] if len(c) > 3 else [])
    elif key == "cPO":
        ps = info.get("parts") or []
        if not ps: miss.append("부위 목록")
        lines = [f"부위 {len(ps)}개: " + ", ".join(ps[:5]) + (" …" if len(ps) > 5 else ""), f'물체: "{info["obj"]}"']
    elif key == "cR":
        lines = [f'"{info["text"]}"'] + ([f"+ 부위 이름 {len(info['rp_names'])}개"] if info.get("rp_names") else []) + ["(상자 좌표 저장 안 됨)"]; miss.append("Rex 상자 좌표")
    elif key in ("c13", "cSS"):
        if info.get("point") is not None: pt(info["point"]); lines = ["Qwen 이 찍은 점"]
        else: miss.append("점"); lines = ["점 없음"]
    elif key == "cZ":
        if info.get("zwin") is not None: rect(info["zwin"], (0, 200, 255), 3); lines = ["2배 확대 창 + 이름"]
        else: miss.append("확대 창")
        if info.get("point") is not None: pt(info["point"])
    elif key == "cG":
        if info.get("default_mask") is not None: outline(info["default_mask"], YEL, 2); lines = ["노랑 = 기본 마스크 (조각의 출처)"]
        else: miss.append("기본 마스크"); lines = ["기본 마스크 없음"]
    elif key == "cK":
        if info.get("obj_box") is not None: rect(info["obj_box"], (0, 200, 255), 3); lines = ["하늘색 = 물체 상자 (조각의 출처)"]
        else: miss.append("물체 상자")
    elif key == "cKU":
        pm = info.get("ku_parts") or []
        for _, m in pm: outline(m, YEL, 2)
        lines = ["노랑 = 묶은 부위 마스크: " + ", ".join(n for n, _ in pm[:3])] if pm else ["(같은 이름 조각 없음)"]
    return v, lines, miss
def make(tag, sid):
    O = f"{P}/out/{tag}"; D = DATA[tag]; ph = D["PH"][sid]; g5 = D["G5"][sid]; bn = tfz_ds.cfg(tag)["bn"]; DS = f"{tag}ragnet"; BO = f"{P}/out/bench/{DS}"
    s = next(x for x in J(f"{P}/out/tfx/bundles/{bn}_val.json") if x["id"] == sid)
    z = np.load(f"{O}/pool/{sid}.npz"); H, W = [int(v) for v in z["shape"]]; allm = V.unp(z["masks"], H, W); pool = ph["pool"]
    img = np.array(Image.open(s["image"]).convert("RGB").resize((W, H))); g = gt_of(tag, s, H, W)
    t5 = [c["pool_idx"] for c in g5["cands"]]; pos5 = {pi: k + 1 for k, pi in enumerate(t5)}
    dmp = ld(f"{BO}/dump/{sid}.npz"); text = str(dmp["concept_text"]) if dmp is not None and "concept_text" in dmp.files else ph["text"]
    GEN = {}; [GEN.update(J(f)) for f in sorted(glob.glob(f"{BO}/gen_*.json"))]; gen = GEN.get(sid, {})
    info = dict(text=text, obj=ph["object"], point=gen.get("point")); have = {"이름 글자 (v1)": dmp is not None or bool(ph.get("text")), "점 (bench gen)": gen.get("point") is not None}
    ze = ld(f"{O}/axes/ex/{DS}__{sid}.npz")
    if ze is not None and "pos" in ze.files: info["pos"] = [float(x) for x in ze["pos"]]; info["neg"] = [[float(x) for x in b] for b in ze["neg"]] if "neg" in ze.files else []
    have["예시 상자 (axes ex)"] = "pos" in info
    zz = ld(f"{O}/axes/zoom/sam3/{DS}__{sid}.npz")
    if zz is not None and "Z2_win" in zz.files: info["zwin"] = [int(x) for x in zz["Z2_win"]]
    have["확대 창 (axes zoom Z2_win)"] = "zwin" in info
    n5 = J(f"{O}/names5.json").get(sid, []) if os.path.exists(f"{O}/names5.json") else []
    info["samples"] = sorted(collections.Counter(str(q["text"]) for q in n5).items(), key=lambda x: (-x[1], x[0])); have["뽑은 이름 5 개 (names5)"] = bool(n5)
    zp = ld(f"{O}/parts/{sid}.npz"); info["parts"] = [str(x) for x in zp["names"]] if zp is not None else []; have["부위 이름 목록 (parts)"] = bool(info["parts"])
    zrp = ld(f"{O}/rexp/{sid}.npz"); info["rp_names"] = [str(x) for x in zrp["names"]] if zrp is not None and "names" in zrp.files else []
    have["Rex 상자 좌표"] = False
    zk = ld(f"{O}/pieces/{sid}.npz")
    if zk is not None and "box" in zk.files and np.asarray(zk["box"]).any(): info["obj_box"] = [int(x) for x in zk["box"]]
    have["물체 상자 (pieces box)"] = "obj_box" in info
    di = next((i for i, q in enumerate(pool) if "3" in q["srcs"]), None); info["default_mask"] = allm[di] if di is not None else None
    ku_names = set(n for q in pool if "KU" in q["srcs"] for n in q["names"].get("KU", {})); info["ku_parts"] = [(nm, allm[i]) for i, q in enumerate(pool) if "P" in q["srcs"] for nm in q["names"].get("P", {}) if nm in ku_names]
    have["하위 조각의 출처 (= 기본 마스크, 코드 규칙)"] = di is not None
    R = roi_of([g] + [allm[i] for i in t5], H, W)
    # --- 크기 (100 px/cm 기준 23 × 8 cm = 2300 × 800) ---
    HH = 800; W1, W2, W3, W4, W5 = 330, 1110, 140, 540, 180; fT, fH, fN, fS = F(24), F(28), F(22), F(19)
    files = {}; od = f"{OUTD}/{sid}"; os.makedirs(od, exist_ok=True)
    # 1 원본 + 지시문
    c1 = Image.new("RGB", (W1, HH), "white"); d = ImageDraw.Draw(c1); d.text((8, 6), "① 원본 · 지시문", fill=(0, 0, 0), font=fH)
    v, sc = fit(img.copy(), W1 - 16, 330); v = v.copy(); x0, x1, y0, y1 = R; cv2.rectangle(v, (int(x0 * sc), int(y0 * sc)), (int(x1 * sc) - 1, int(y1 * sc) - 1), (255, 255, 255), 2)
    paste(c1, v, (8, 44)); y = 44 + v.shape[0] + 8; d.text((8, y), "흰 사각 = 아래 마스크 칸의 확대 영역", fill=(110, 110, 110), font=fS); y += 26
    y = text_block(d, (8, y), wrap(d, "지시문: " + s["trps"], fT, W1 - 16, 9), fT); d.text((8, HH - 26), f"{NM[tag]} 개발용 · {sid[:34]}", fill=(110, 110, 110), font=fS)
    # 2 방법 칸
    cw, chh = W2 // 4, (HH - 40) // 3; c2 = Image.new("RGB", (W2, HH), "white"); d2 = ImageDraw.Draw(c2); d2.text((8, 6), "② 방법별 후보 (넣은 것 → 낸 마스크)", fill=(0, 0, 0), font=fH)
    cells = {}; cnt = {}; missing = {}; fF = F(17)
    for n, (key, fam, title, srcs) in enumerate(CELLS):
        cx, cy = (n % 4) * cw, 40 + (n // 4) * chh; cc = Image.new("RGB", (cw - 6, chh - 6), (247, 247, 247)); dc = ImageDraw.Draw(cc)
        idx = [i for i, q in enumerate(pool) if set(q["srcs"]) & set(srcs)]; idx = sorted(idx, key=lambda i: (0 if i in pos5 else 1, pos5.get(i, 0), i)); cnt[key] = len(idx)
        dc.rectangle((0, 0, cw - 7, 22), fill=FCOL[fam]); dc.text((6, 0), f"{fam} 계열", fill=(255, 255, 255), font=fF)
        ct = f"마스크 {len(idx)}개" if idx else "마스크 없음"; dc.text((cw - 12 - dc.textlength(ct, font=fF), 0), ct, fill=(255, 255, 255), font=fF)
        dc.text((5, 24), wrap(dc, title, fN, cw - 14, 1)[0], fill=(0, 0, 0), font=fN)
        inp, lines, miss = draw_input(img, key, info, 128, 96); paste(cc, inp, (5, 54)); missing[key] = miss
        text_block(dc, (5 + inp.shape[1] + 6, 54), wrap(dc, " / ".join(lines), fS, cw - 14 - inp.shape[1] - 8, 5), fS, fill=(40, 40, 40), lh=20)
        tb = (cw - 14 - 8) // 3; yb = 54 + 96 + 6
        for k, i in enumerate(idx[:3]):
            t, frac = thumb(img, allm[i], R, tb - 6); bx = 5 + k * (tb + 4)
            if i in pos5: dc.rectangle((bx - 1, yb - 1, bx + t.shape[1] + 2, yb + t.shape[0] + 2), outline=ORANGE, width=4)
            paste(cc, t, (bx + 1, yb + 1))
            if i in pos5: dc.rectangle((bx + 1, yb + 1, bx + 22, yb + 23), fill=ORANGE); dc.text((bx + 6, yb), str(pos5[i]), fill=(0, 0, 0), font=fS)
            if frac < .05: dc.text((bx + 3, yb + t.shape[0] - 22), "영역 밖", fill=(255, 255, 255), font=fS)
        if len(idx) > 3: dc.text((cw - 70, yb + tb - 26), f"외 {len(idx) - 3}개", fill=(60, 60, 60), font=fS)
        c2.paste(cc, (cx + 3, cy + 3)); cells[key] = cc
    lg = Image.new("RGB", (cw - 6, chh - 6), "white"); dl = ImageDraw.Draw(lg); dl.text((5, 2), "읽는 법", fill=(0, 0, 0), font=fN); yy = 30
    for t in LEGEND: yy = text_block(dl, (5, yy), wrap(dl, "· " + t, fS, cw - 14, 2), fS, lh=21)
    c2.paste(lg, (3 * cw + 3, 40 + 2 * chh + 3))
    # 3 화살표
    c3 = Image.new("RGB", (W3, HH), "white"); d3 = ImageDraw.Draw(c3); ym = HH // 2
    d3.line((10, ym, W3 - 22, ym), fill=(60, 60, 60), width=8); d3.polygon([(W3 - 8, ym), (W3 - 34, ym - 22), (W3 - 34, ym + 22)], fill=(60, 60, 60))
    text_block(d3, (6, ym - 150), wrap(d3, f"후보 {len(pool)}개", fH, W3 - 10, 2), fH); text_block(d3, (6, ym + 34), wrap(d3, "중복 정리 (같은 마스크 합침 · 이름으로 묶음)", fS, W3 - 10, 5), fS, fill=(70, 70, 70))
    d3.text((6, ym + 170), "→ 5개", fill=(0, 0, 0), font=fH)
    # 4 줄인 5 개
    tw, th_ = W4 // 3, (HH - 40) // 2; c4 = Image.new("RGB", (W4, HH), "white"); d4 = ImageDraw.Draw(c4); d4.text((8, 6), "④ 판단에 넘기는 5개", fill=(0, 0, 0), font=fH); tiles5 = []
    for k, c in enumerate(g5["cands"]):
        tx, ty = (k % 3) * tw, 40 + (k // 3) * th_; tc = Image.new("RGB", (tw - 6, th_ - 6), "white"); dt = ImageDraw.Draw(tc); m = allm[c["pool_idx"]]
        t, _ = thumb(img, m, R, tw - 16); dfl = "3" in c["srcs"]
        if dfl: dt.rectangle((4, 4, 9 + t.shape[1], 9 + t.shape[0]), outline=(220, 30, 30), width=4)
        paste(tc, t, (7, 7)); yy = 12 + t.shape[0] + 4
        if dfl: dt.rectangle((5, yy, 5 + 56, yy + 28), fill=(220, 30, 30)); dt.text((11, yy + 1), "기본", fill=(255, 255, 255), font=fN); yy += 32
        yy = text_block(dt, (5, yy), wrap(dt, f"{k + 1}. {c['name']}", fN, tw - 16, 2), fN)
        dt.text((5, yy + 2), f"정답 IoU {c['iou']:.2f}", fill=(90, 90, 90), font=fS); c4.paste(tc, (tx + 3, ty + 3)); tiles5.append(tc)
    # 5 정답
    c5 = Image.new("RGB", (W5, HH), "white"); d5 = ImageDraw.Draw(c5); d5.text((8, 6), "⑤ 정답", fill=(0, 0, 0), font=fH)
    t, _ = thumb(img, g, R, W5 - 16, GRN); paste(c5, t, (8, 44)); d5.text((8, 44 + t.shape[0] + 6), "초록 = 정답 영역", fill=(90, 90, 90), font=fS)
    # 합치기 · 저장
    full = Image.new("RGB", (W1 + W2 + W3 + W4 + W5, HH), "white"); x = 0
    for c in (c1, c2, c3, c4, c5): full.paste(c, (x, 0)); x += c.width
    def save(im, name, lim=None):
        p = f"{od}/{name}"; im.save(p, optimize=True)
        if lim and os.path.getsize(p) > lim: im.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(p, optimize=True)
        sc_ = 1.0
        while lim and os.path.getsize(p) > lim and sc_ > .5: sc_ -= .1; im.resize((int(im.width * sc_), int(im.height * sc_)), Image.LANCZOS).quantize(colors=256).save(p, optimize=True)
        files[name] = os.path.getsize(p)
    save(full, "combined.png", 1_500_000); save(c1, "1_original.png"); save(c2, "2_methods.png"); save(c3, "3_arrow.png"); save(c4, "4_top5.png"); save(c5, "5_gt.png")
    for k, c in cells.items(): save(c, f"2_cell_{k}.png")
    for k, c in enumerate(tiles5): save(c, f"4_top5_{k + 1}.png")
    b = max(range(len(pool)), key=lambda i: pool[i]["iou"])
    rec = dict(bench=NM[tag], tag=tag, id=sid, instruction=s["trps"], v1_text=text, object=ph["object"], n_pool=len(pool), default_iou=pool[di]["iou"] if di is not None else None,
               best_iou=pool[b]["iou"], best_srcs=pool[b]["srcs"], best_paths=[SRCKO.get(x, x) for x in pool[b]["srcs"]], best_in_top5=pos5.get(b),
               per_cell_masks={k: cnt[k] for k, *_ in CELLS}, per_src_masks={st: sum(st in q["srcs"] for q in pool) for st in SRCKO},
               top5=[dict(pos=k + 1, name=c["name"], iou=round(c["iou"], 3), default="3" in c["srcs"], srcs=c["srcs"]) for k, c in enumerate(g5["cands"])],
               fam_check=D["why"][sid], have=have, missing={k: v for k, v in missing.items() if v}, roi=list(R), files=files, png_size=list(full.size))
    print("T47_FIG", json.dumps({k: rec[k] for k in ("bench", "id", "default_iou", "best_iou", "best_paths", "n_pool", "per_cell_masks", "top5", "missing")}, ensure_ascii=False), flush=True); return rec
FIGS = [make(t, s) for t, s in PICKS]
json.dump(dict(counts=CNT, picks=PICKS, figs=FIGS, rule="design_tfgrpo.md §47"), open(f"{P}/out/tfz47/candfig.json", "w"), ensure_ascii=False, indent=1); print("T47_END", flush=True)
