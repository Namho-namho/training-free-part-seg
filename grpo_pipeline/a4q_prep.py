"""design_tfgrpo.md §30.18-5 A4-Agent (Thinker = Qwen3.5-27B, 장면 생성 없음) 입력 준비 — 새 RAGNet 확인용 200 (설계 묶음). CPU 1, env ipeval, cwd $P/ipe.
A4 공식 3DOI 읽기 코드 (dataset/threedoi_reader.py) 가 읽는 꼴로 옮김: <dir>/3doi_easy_reasoning_val.pkl, 항목 = frame_path · mask_path · task_object_class · question · answer.
  image → frame_path, gt → mask_path, object → task_object_class, trps → question, answer → answer (A4 3DOI 길은 question 만 Thinker 에 넣음). 스모크 = 묶음 순서 앞 20.
출력 폴더 이름 = 사진 파일 이름 (A4 규칙) → 묶음 사진 이름이 id 이고 겹치지 않는지 확인.
생각 끔 (baseline_changes.md §0): 모델 chat_template.jinja 앞에 `set enable_thinking = false` 한 줄을 붙인 틀을 vLLM --chat-template 으로 줌 (클라이언트 코드는 안 건드림).
python grpo_pipeline/a4q_prep.py → $P/a4/ragnet2val{,_smoke}/3doi_easy_reasoning_val.pkl, $P/a4/qwen35_nothink.jinja"""
import json, os, pickle, collections
P = os.environ["AFF_ROOT"]; D = f"{P}/a4"; VAL = json.load(open(f"{P}/out/tfx/bundles/ragnet2_val.json"))
bn = collections.Counter(os.path.basename(s["image"]).split(".")[0] for s in VAL); assert max(bn.values()) == 1, [k for k, v in bn.items() if v > 1][:5]
assert all(os.path.basename(s["image"]).split(".")[0] == s["id"] for s in VAL)
rows = [dict(frame_path=s["image"], mask_path=s["gt"], task_object_class=s["object"], question=s["trps"], answer=s.get("answer", "")) for s in VAL]
for name, rs in (("ragnet2val_smoke", rows[:20]), ("ragnet2val", rows)):
    os.makedirs(f"{D}/{name}", exist_ok=True); pickle.dump(rs, open(f"{D}/{name}/3doi_easy_reasoning_val.pkl", "wb"))
T = open(f"{P}/models/Qwen3.5-27B/chat_template.jinja").read(); assert "enable_thinking is defined and enable_thinking is false" in T
open(f"{D}/qwen35_nothink.jinja", "w").write("{%- set enable_thinking = false %}\n" + T)
print("A4Q_PREP n", len(rows), "smoke 20 missing_img", sum(not os.path.exists(s["image"]) for s in VAL), "missing_gt", sum(not os.path.exists(s["gt"]) for s in VAL),
      "tool", dict(collections.Counter(s.get("stratum") for s in VAL)), flush=True)
