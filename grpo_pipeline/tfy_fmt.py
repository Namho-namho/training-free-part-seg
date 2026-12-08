"""design_tfgrpo.md §27 공용: RAGNet (EgoObjects easy) 지시문 형식 · 표 11 도구 묶음. 정답 미사용, 규칙 고정 (2026-11-23, 통계를 보기 전).
형식 (앞 규칙이 먼저):
  give  = 건네기 · 가져오기 (hand, bring, fetch, get, pass, give, grab, provide, retrieve, carry, take)
  find  = 찾기 · 위치 (find, locate, where, show, see, look for, looking for, search, spot)
  operate = 물체 조작 (open, close, shut, turn on/off, switch on/off, heat, preheat, warm up)
  need  = 필요 진술 (need, require, want) 만
  other = 나머지
도구 (RAGNet 표 11 EgoObjects 행, references AE5): box = ❷ 상자 → SAM2 (손잡이 없는 물체), handle = ❹ VLPart + SAM2 · ❺ 사람."""
import re
FMT_RE = [("give", r"\b(hand|bring|fetch|get|pass|give|grab|provide|retrieve|carry|take)\b"),
          ("find", r"\b(find|locate|where|show|see|look for|looking for|search|spot)\b"),
          ("operate", r"\b(open|close|shut|turn on|turn off|switch on|switch off|heat|preheat|warm up)\b"),
          ("need", r"\b(need|require|want)\b")]
FMT_DESC = {"give": "asks to hand over or bring an object", "find": "asks to find or locate an object", "operate": "asks to operate an object (open, turn on, heat, ...)",
            "need": "only states a need for an object", "other": "other wording"}
def fmt(q):
    t = q.lower()
    for k, r in FMT_RE:
        if re.search(r, t): return k
    return "other"
T2 = set("alarm clock, balloon, blanket, book, bottle, bowl, box, computer mouse, doll, envelope, eraser, flowerpot, flying disc, football, game controller/pad, glasses, glove, goggles, lipstick, necklace, paper, paper towel, pen, pencil, pencil case, perfume, phone charger, picture frame, pillow, plate, post-it, poster, pottery, remote control, ring, shirt, shorts, skateboard, soap, sock, stapler, sun hat, sunglasses, tablet computer, teddy bear, tennis ball, toothpaste, towel, umbrella, vase, wallet, watch".split(", "))
T4 = set("spoon, mug, screwdriver, knife, wrench".split(", "))
T5 = set("microwave oven, washing machine, wok, oven, drawer, teapot, toothbrush, wardrobe, door, jug, refrigerator, tap, tennis racket, spatula, fork, frying pan, scissors, hammer".split(", "))
def tool(obj): return "box" if obj in T2 else "handle" if obj in T4 | T5 else "unknown"
