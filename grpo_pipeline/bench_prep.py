"""기준선 v1 벤치마크 — 평가 표본 목록 만들기 (CPU). 데이터는 $DATA_ROOT (references §W 규칙 그대로).
python bench_prep.py reasonaff|3doi|umd  → <B>/<ds>/<ds>_samples.json = [{id, image, trps, gt, ...}]
- reasonaff: Affordance-R1 test_new (load_from_disk(...)['test']). 사진·정답을 png 로 풀어 둠. 정답 = mask 0 아님 (evaluation_aff_r1.py L234).
- 3doi: RAGNet 3doi_easy_reasoning_val.pkl, 깨진 EK_frame_0000040462.jpg 제외 (reason_aff_dataset.py). 정답 = mask > 0.
- umd: Affordance-R1 zero_shot.py 규칙 — 파일 번호 % 30 == 1 인 rgb, 물체마다 {고유 행동, grasp}, 지시문 L359 그대로. 정답은 평가 때 label_rank.mat 로 만듦."""
import json, os, sys, pickle
B = os.environ["DATA_ROOT"]; ds = sys.argv[1]; out = []
if ds == "reasonaff":
    import numpy as np
    from PIL import Image
    from datasets import load_from_disk
    d = load_from_disk(f"{B}/reasonaff/test_new")["test"]; E = f"{B}/reasonaff/eval"; os.makedirs(f"{E}/images", exist_ok=True); os.makedirs(f"{E}/masks", exist_ok=True)
    print(d); n_hw = 0
    for i, x in enumerate(d):
        sid = str(x["id"]); im = x["image"].convert("RGB"); m = np.array(x["mask"]) != 0
        if m.shape != (x["img_height"], x["img_width"]): n_hw += 1
        ip, mp = f"{E}/images/{sid}.png", f"{E}/masks/{sid}.png"
        if not os.path.exists(ip): im.save(ip)
        if not os.path.exists(mp): Image.fromarray(m.astype(np.uint8) * 255).save(mp)
        out.append(dict(id=sid, image=ip, trps=x["problem"], gt=mp, img_hw=[x["img_height"], x["img_width"]], gt_hw=list(m.shape)))
        if i < 3: print(sid, im.size, m.shape, m.sum(), "|", x["problem"][:150])
    print("정답 크기 ≠ 사진 크기:", n_hw)
elif ds == "3doi":
    R = f"{B}/ragnet/3doi_val"; d = pickle.load(open(f"{R}/data/3doi_easy_reasoning_val.pkl", "rb")); miss = 0
    for i, x in enumerate(d):
        if "EK_frame_0000040462.jpg" in x["frame_path"]: continue
        ip, mp = os.path.join(R, x["frame_path"].lstrip("./")), os.path.join(R, x["mask_path"].lstrip("./"))
        if not (os.path.exists(ip) and os.path.exists(mp)): miss += 1; continue
        out.append(dict(id=f"{i:04d}_{os.path.basename(x['frame_path']).rsplit('.', 1)[0]}", image=ip, trps=x["question"], gt=mp, object=x.get("task_object_class"), answer=x.get("answer")))
    print("pkl", len(d), "사용", len(out), "파일 없음", miss)
elif ds == "umd":
    AM = {"knife": ["cut", "grasp"], "saw": ["cut", "grasp"], "scissors": ["cut", "grasp"], "shears": ["cut", "grasp"], "scoop": ["scoop", "grasp"], "spoon": ["scoop", "grasp"], "trowel": ["scoop", "grasp"],
          "bowl": ["contain", "grasp"], "cup": ["contain", "grasp"], "ladle": ["contain", "grasp"], "mug": ["contain", "grasp"], "pot": ["contain", "grasp"], "shovel": ["support", "grasp"], "turner": ["support", "grasp"],
          "hammer": ["pound", "grasp"], "mallet": ["pound", "grasp"], "tenderizer": ["pound", "grasp"]}
    NUM = {"grasp": 1, "cut": 2, "scoop": 3, "contain": 4, "pound": 5, "support": 6, "wrap-grasp": 7}
    for root, dirs, files in sorted(os.walk(f"{B}/umd/part-affordance-dataset/tools")):
        if any(os.path.isdir(os.path.join(root, d)) for d in dirs): continue
        cat = root.split("/")[-1].split("_")[0]
        for f in sorted(files):
            if not f.endswith(".jpg") or int(f.split("_")[-2]) % 30 != 1: continue
            for act in AM[cat]:
                out.append(dict(id=f"{f[:-8]}_{act}", image=os.path.join(root, f), trps=f"What part of the {cat} should we interact with in order to {act} it?", gt=os.path.join(root, f.replace("_rgb.jpg", "_label_rank.mat")), action=act, action_index=NUM[act] - 1, object=cat))
    print("프레임", len({x["image"] for x in out}), "쌍", len(out))
os.makedirs(f"{B}/{ds}", exist_ok=True); json.dump(out, open(f"{B}/{ds}/{ds}_samples.json", "w"), indent=0, ensure_ascii=False); print("BENCH_PREP_DONE", ds, len(out))
