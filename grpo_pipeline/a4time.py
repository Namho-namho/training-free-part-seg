"""design_tfgrpo.md §36.9 (사용자 2026-11-26 "A4 시간 나누기", 기존 기록만 · GPU 안 씀). CPU 1, env ipeval, cwd $P/ipe. 3DOI 확인용 (설계 묶음) 기록만 읽음 — 마스크 · 정답은 안 읽음 (파일 시각과 서버 · 에이전트 기록 글만).
사진마다 단계 시각 = 공식 inference/agent.py (cb83d39) 가 쓰는 출력 파일의 시각 (230–330 줄 순서):
  t0 original_image.png 복사 (사진 시작) → Thinker = Qwen 호출 → post_process 가 grounding_agent_output.json (t1)
  → Rex-Omni 검출 + 검출 그림 image_with_rex_grouding.png (t2) → SAM2 임베딩 · 예측 → mask.png (t3) → 마스크 그림 image_with_mask.png (t4) → 다음 표본 읽기 → 다음 t0.
  Qwen = t1 − t0 · Rex-Omni (+ 검출 그림 저장) = t2 − t1 · SAM2 = t3 − t2 · 마스크 그림 저장 = t4 − t3 · 사진 사이 (다음 표본 읽기 · 복사) = 다음 t0 − t4 · 프로세스 시작 → 첫 t0 = 모델 올리기 (Rex-Omni · SAM2) + 자료 읽기.
Qwen 토큰 · 속도: vLLM 서버 기록의 10 s 통계 줄 (Avg prompt / generation throughput × 10 s, Running · Waiting reqs) 을 프로세스 구간에서 더함 → 호출당 평균 (호출 수 = 에이전트 기록의 POST 줄). 요청별 토큰 기록은 없음 (평균만).
--s3q <out 폴더> <잡> : SAM3 Agent 스모크 (s3q.sh) 의 같은 나누기 — summary.json 의 llm_sec · sam_sec (s3q_run.py 가 잼) + 같은 서버 통계.
python grpo_pipeline/a4time.py → out/a4/time_split.json, A4TIME 줄"""
import json, os, re, sys, glob, datetime as dt, collections, numpy as np
P = os.environ.get("A4T_P", os.environ["AFF_ROOT"]); LG = f"{P}/logs"; R = f"{P}/ext/A4-Agent/output/3DOI"; M = "gpt-qwen3.5-27b"
VL = re.compile(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[loggers\.py:\d+\] Engine 000: Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs")
def ts(s, y=2026): return dt.datetime.strptime(f"{y}-{s}", "%Y-%m-%d %H:%M:%S").timestamp()
def vstats(log):
    out = []
    for l in open(log, errors="replace"):
        m = VL.search(l)
        if m: out.append(dict(t=ts(m[1]), p=float(m[2]), g=float(m[3]), run=int(m[4]), wait=int(m[5])))
    return out
def st(xs):
    xs = [x for x in xs if x is not None]
    return dict(n=len(xs), mean=round(float(np.mean(xs)), 2), med=round(float(np.median(xs)), 2), p90=round(float(np.percentile(xs, 90)), 2), sum=round(float(np.sum(xs)), 1)) if xs else dict(n=0)
def server(V, a, b, calls):
    w = [x for x in V if a - 1 <= x["t"] <= b + 11]; pin = sum(x["p"] for x in w) * 10; gout = sum(x["g"] for x in w) * 10
    dec1 = [x["g"] for x in w if x["run"] == 1 and x["p"] == 0 and x["g"] > 0]; dec2 = [x["g"] for x in w if x["run"] == 2 and x["p"] == 0 and x["g"] > 0]
    busy = sum(10 for x in w if x["run"] > 0)
    return dict(calls=calls, prompt_tok=round(pin), gen_tok=round(gout), prompt_per_call=round(pin / calls) if calls else None, gen_per_call=round(gout / calls) if calls else None,
                gen_tps_1req_med=round(float(np.median(dec1)), 1) if dec1 else None, gen_tps_2req_med=round(float(np.median(dec2)), 1) if dec2 else None, n_lines=len(w),
                running_hist=dict(sorted(collections.Counter(x["run"] for x in w).items())), waiting_max=max([x["wait"] for x in w] or [0]), server_busy_sec_approx=busy)
def mt(d, f):
    p = f"{d}/{f}"; return os.path.getmtime(p) if os.path.exists(p) else None
def photos(d, a, b):
    rows = []
    for x in sorted(glob.glob(f"{d}/*/")):
        t0 = mt(x, "original_image.png")
        if t0 is None or not (a - 2 <= t0 <= b + 2): continue
        rows.append(dict(id=os.path.basename(x.rstrip("/")), t0=t0, t1=mt(x, "grounding_agent_output.json"), t2=mt(x, "image_with_rex_grouding.png"), t3=mt(x, "mask.png"), t4=mt(x, "image_with_mask.png"), failed=os.path.exists(f"{x}/FAILED.txt")))
    rows.sort(key=lambda r: r["t0"])
    for k, r in enumerate(rows):
        g = lambda u, v: (r[v] - r[u]) if r[u] is not None and r[v] is not None and r[v] >= r[u] else None
        r.update(qwen=g("t0", "t1"), rex=g("t1", "t2"), sam2=g("t2", "t3"), viz=g("t3", "t4"), gap=(rows[k + 1]["t0"] - r["t4"]) if k + 1 < len(rows) and r["t4"] else None)
    return rows
def posts(logs):
    n = rt = 0
    for f in logs:
        for l in open(f, errors="replace"): n += "HTTP Request: POST" in l; rt += "Retrying request" in l
    return n, rt
def proc(name, d, a, b, V, logs, approx_start=False):
    rows = photos(d, a, b); n, rt = posts(logs); ok = [r for r in rows if r["t4"]]
    first, last = (rows[0]["t0"], max(r["t4"] or r["t0"] for r in rows)) if rows else (None, None)
    return dict(name=name, dir=os.path.basename(d), start=dt.datetime.fromtimestamp(a).strftime("%m-%d %T"), end=dt.datetime.fromtimestamp(b).strftime("%m-%d %T"), start_approx=approx_start,
                n_photos=len(rows), n_full_files=len(ok), n_failed=sum(r["failed"] for r in rows), wall_sec=round(b - a), startup_sec=round(first - a, 1) if first else None,
                per_photo_wall=round((last - first) / len(rows), 2) if rows else None, seg={k: st([r[k] for r in rows]) for k in ("qwen", "rex", "sam2", "viz", "gap")},
                posts=n, retries=rt, server=server(V, a, b, n))
def jobout(j, pre):
    L = open(f"{LG}/{pre}_{j}.out", errors="replace").read(); y = int(re.search(r"start=\w+ \w+ +\d+ [\d:]+ \w+ (\d{4})", L)[1]); d0 = re.search(r"start=\w+ (\w+) +(\d+) ", L)
    day = dt.datetime.strptime(f"{y} {d0[1]} {d0[2]}", "%Y %b %d").strftime("%m-%d"); return L, day, y
OUT = {}
if len(sys.argv) > 1 and sys.argv[1] == "--s3q":
    O, J = sys.argv[2], sys.argv[3]; S = json.load(open(f"{O}/summary.json")); V = vstats(f"{O}/vllm_{J}.log"); xs = list(S.values())
    a = min(r["t_start"] for r in xs if r.get("t_start")); b = max(r["t_start"] + r["sec"] for r in xs if r.get("t_start"))
    calls = sum(r.get("llm_n") or 0 for r in xs)
    OUT = dict(n=len(xs), sec=st([r["sec"] for r in xs]), llm_sec=st([r.get("llm_sec") for r in xs]), sam_sec=st([r.get("sam_sec") for r in xs]),
               other_sec=st([r["sec"] - (r.get("llm_sec") or 0) - (r.get("sam_sec") or 0) for r in xs]), llm_calls=st([r.get("llm_n") for r in xs]), sam_calls=st([r.get("sam_n") for r in xs]),
               load_sec=json.load(open(f"{O}/load_sec.json")) if os.path.exists(f"{O}/load_sec.json") else None, server=server(V, a, b, calls))
    json.dump(OUT, open(f"{O}/time_split.json", "w"), ensure_ascii=False, indent=1); print("S3QTIME", json.dumps(OUT, ensure_ascii=False), flush=True); sys.exit()
# 1) 잡 502468 (a4q.sh, 3DOI 확인용 200 장: 스모크 20 → 나머지 180, 같은 출력 폴더, --resume)
L, day, y = jobout(502468, "a4q"); V = vstats(f"{LG}/a4q_vllm_502468.log")
tt = lambda hms: ts(f"{day} {hms}", y)
e_s = tt(re.search(r"RUN smoke try \d+ rc=0 ([\d:]+)", L)[1]); s_s = e_s - int(re.search(r"SMOKE_SEC (\d+)", L)[1])
e_f = tt(re.search(r"RUN full try \d+ rc=0 ([\d:]+)", L)[1]); s_f = e_f - int(re.search(r"FULL_SEC (\d+)", L)[1])
OUT["502468_smoke"] = proc("502468 스모크 20", f"{R}/{M}", s_s, e_s, V, glob.glob(f"{LG}/a4q_agent_502468_smoke_*.log"))
OUT["502468_full"] = proc("502468 나머지 180", f"{R}/{M}", s_f, e_f, V, glob.glob(f"{LG}/a4q_agent_502468_full_*.log"))
OUT["502468_vllm_ready_sec"] = int(re.search(r"VLLM ready after (\d+) s", L)[1])
# 2) 잡 503845 (a4u.sh 대조 10 장: 하나씩 → 두 갈래 동시)
L, day, y = jobout(503845, "a4u"); V = vstats(f"{LG}/a4u_vllm_503845.log"); tt = lambda hms: ts(f"{day} {hms}", y)
js = tt(re.search(r"start=\w+ \w+ +\d+ ([\d:]+)", L)[1]); rdy = int(re.search(r"VLLM ready after (\d+) s", L)[1])
hello = [x["t"] for x in V if x["p"] > 0]; s_s = (hello[0] if hello else js + rdy)  # 하나씩 시작 ≈ hello 요청 통계 줄 (±10 s, 추측)
e_s = tt(re.search(r"RUN chk_s try \d+ rc=0 ([\d:]+)", L)[1])
OUT["503845_serial"] = proc("503845 하나씩 10", f"{R}/{M}-s1", s_s, e_s, V, glob.glob(f"{LG}/a4u_agent_503845_chk_s_*.log"), approx_start=True)
for k in (1, 2):
    e_b = tt(re.search(rf"RUN chk_par_b{k} try \d+ rc=0 ([\d:]+)", L)[1])
    OUT[f"503845_b{k}"] = proc(f"503845 갈래 {k} (5 장)", f"{R}/{M}-b{k}", e_s, e_b, V, glob.glob(f"{LG}/a4u_agent_503845_chk_par_b{k}_*.log"))
e_p = max(tt(re.search(rf"RUN chk_par_b{k} try \d+ rc=0 ([\d:]+)", L)[1]) for k in (1, 2))
OUT["503845_par_server"] = server(V, e_s, e_p, OUT["503845_b1"]["posts"] + OUT["503845_b2"]["posts"]); OUT["503845_par_wall_sec"] = round(e_p - e_s)
OUT["503845_vllm_ready_sec"] = rdy
mem = [int(x) for x in open(f"{LG}/a4u_mem_503845.txt").read().split() if x.isdigit()]; OUT["503845_gpu_mem_peak_mib"] = max(mem) if mem else None
# 3) test 세 곳 A6000 시간 (하나씩, 502468 나머지 180 장의 사진당 벽시계 기준; 잡마다 vLLM 올리기 + 에이전트 올리기)
pp = OUT["502468_full"]["per_photo_wall"]; up = OUT["502468_full"]["startup_sec"] or 0; vr = [OUT["502468_vllm_ready_sec"], OUT["503845_vllm_ready_sec"]]
N = {"3DOI test": 1012, "UMD 표준 쌍": 2004, "ReasonAff test": 600}; JOB_H = 7.5
est = {}
for k, n in N.items():
    h = n * pp / 3600; nj = int(np.ceil(h / JOB_H)); est[k] = dict(n=n, photo_h=round(h, 2), jobs=nj, overhead_h=[round(nj * (v + up) / 3600, 2) for v in vr], total_h=[round(h + nj * (v + up) / 3600, 2) for v in vr])
est["합계"] = dict(photo_h=round(sum(e["photo_h"] for e in est.values()), 2), total_h=[round(sum(e["total_h"][i] for e in est.values() if "total_h" in e), 2) for i in (0, 1)])
OUT["test_estimate"] = dict(per_photo_wall=pp, agent_startup_sec=up, vllm_ready_sec=vr, job_hours=JOB_H, rows=est, note="UMD · ReasonAff 사진당 시간은 3DOI 와 같다고 둠 (추측). 공식 agent.py 는 ReasonAff 자료 읽기가 없음 (dataset-type 선택지에는 있으나 else 에서 ValueError) — 확인 필요.")
json.dump(OUT, open(f"{P}/out/a4/time_split.json", "w"), ensure_ascii=False, indent=1)
for k, v in OUT.items(): print("A4TIME", k, json.dumps(v, ensure_ascii=False), flush=True)
