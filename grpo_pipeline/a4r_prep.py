"""design_tfgrpo.md §37-3 (사용자 2026-11-27 "UMD · ReasonAff 결과 후속" 3): A4-Agent ReasonAff 개발용 200 입력 준비 — CPU, env ipeval, cwd $P/ipe. 개발용 (설계 묶음 ra_val) 이라 정답을 봐도 됨.
승인된 어댑터 (baseline_changes.md §3, 2026-11-26) 그대로: A4 공식 코드에 ReasonAff 읽기 길이 없어 3DOI 길로 실행, 바꾼 것은 데이터 읽기뿐.
  3DOI pkl 꼴 <dir>/3doi_easy_reasoning_val.pkl, 항목 = frame_path (사진) · mask_path (정답) · task_object_class ("" — 프롬프트에 안 쓰임) · question (Affordance-R1 problem 문장 = 묶음 trps) · answer (부위 이름 — 안 쓰임).
  출력 폴더 이름 = 사진 파일 이름 (A4 규칙) → 사진 이름이 id (ra_<n>) 이고 200 행에서 겹치지 않는지 확인 (겹치면 멈춤). 스모크 = 묶음 순서 앞 20.
python grpo_pipeline/a4r_prep.py → $P/a4/raval{,_smoke}/3doi_easy_reasoning_val.pkl, A4R_PREP 줄"""
import json, os, pickle, collections
P = os.environ["AFF_ROOT"]; D = f"{P}/a4"; VAL = json.load(open(f"{P}/out/tfx/bundles/ra_val.json"))
bn = collections.Counter(os.path.basename(s["image"]).split(".")[0] for s in VAL); assert max(bn.values()) == 1, [k for k, v in bn.items() if v > 1][:5]
assert all(os.path.basename(s["image"]).split(".")[0] == s["id"] for s in VAL) and len(VAL) == 200
rows = [dict(frame_path=s["image"], mask_path=s["gt"], task_object_class="", question=s["trps"], answer=s.get("part_name", "")) for s in VAL]
for name, rs in (("raval_smoke", rows[:20]), ("raval", rows)):
    os.makedirs(f"{D}/{name}", exist_ok=True); pickle.dump(rs, open(f"{D}/{name}/3doi_easy_reasoning_val.pkl", "wb"))
assert os.path.exists(f"{D}/qwen35_nothink.jinja")
print("A4R_PREP n", len(rows), "smoke 20 missing_img", sum(not os.path.exists(s["image"]) for s in VAL), "missing_gt", sum(not os.path.exists(s["gt"]) for s in VAL),
      "broken_name_hit", sum("EK_frame_0000040462.jpg" in s["image"] for s in VAL), flush=True)
