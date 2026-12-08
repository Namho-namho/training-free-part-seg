"""design_tfgrpo.md §30.19-5 · §30.18-6: 후보 풀 파이프라인 (tfz_pool · tfz_parts · tfz_ss · tfz_prep · tfz3_report) 의 데이터셋 표 — TFZ_TAG 하나로 고름.
tfz = 어제 RAGNet 묶음 (ragnet_*), tfz2 = 새 RAGNet 묶음 (ragnet2_*) — 둘 다 예전 그대로 (그 밖의 태그도 예전처럼 ragnet2 로 떨어짐).
tfz3umd = UMD 설계 묶음 (umd_exp · umd_val), tfz3ra = ReasonAff 설계 묶음 (ra_exp · ra_val).
정답 (gt) 은 IoU · 진단 · 통계 · 그림에만. 층 (stratum) 은 보고에만 — 어떤 모델 입력에도 안 씀.
  UMD 층 = 묶음의 action (grasp · cut · scoop · contain · pound · support · wrap-grasp), 굵은 층: grasp-type = {grasp, wrap-grasp}, function = {cut, scoop, contain, pound, support}.
  ReasonAff 층 = 묶음의 aff_name 값 그대로, 굵은 층 (행동 낱말만 보고 정함, 결과 보기 전 고정): hold-type = {hold, grasp, grip, pick up, drag, throw, put}, use-type = 그 밖 전부.
UMD 정답 = label_rank.mat 의 gt_label[:, :, action_index] == 1 (rank 1, bench_umd_rank1.py 와 같음; A4 의 정답 규칙). ReasonAff 정답 = png > th (RAGNet 과 같은 읽기)."""
import numpy as np
from PIL import Image
DSET = {"tfz": dict(bn="ragnet", name="RAGNet", gt="img", rag=True), "tfz2": dict(bn="ragnet2", name="RAGNet", gt="img", rag=True),
        "tfz3umd": dict(bn="umd", name="UMD", gt="umd_rank1", rag=False), "tfz3ra": dict(bn="ra", name="ReasonAff", gt="img", rag=False),
        "tfz4umd": dict(bn="umd4", name="UMD", gt="umd_rank1", rag=False)}  # 2026-11-26 사용자: UMD 지시문 = A4 틀 (umd4_* 묶음, 예전 tfz3umd = 종류 이름 든 지시문)
def cfg(tag): return DSET.get(tag, DSET["tfz2"])  # 예전: tfz 가 아니면 ragnet2
UMD_COARSE = {"grasp": "grasp-type", "wrap-grasp": "grasp-type", "cut": "function", "scoop": "function", "contain": "function", "pound": "function", "support": "function"}
RA_HOLD = {"hold", "grasp", "grip", "pick up", "drag", "throw", "put"}
def stratum(s, tag):
    """(층, 굵은 층) — 보고용. RAGNet 은 (None, None) (RAGNet 층은 tfy_fmt.tool 을 씀)."""
    bn = cfg(tag)["bn"]
    if bn in ("umd", "umd4"): a = s["action"]; return a, UMD_COARSE.get(a, "other")
    if bn == "ra": a = s["aff_name"]; return a, ("hold-type" if a in RA_HOLD else "use-type")
    return None, None
def gt_raw(s, tag, th=0):
    """정답 마스크 (원래 크기). UMD: rank == 1 (th 는 안 씀 — 정답 > 127 값은 > 0 값과 같음). 그 밖: 그림 > th (첫 채널)."""
    if cfg(tag)["gt"] == "umd_rank1":
        import scipy.io
        return scipy.io.loadmat(s["gt"])["gt_label"][:, :, int(s["action_index"])] == 1
    a = np.array(Image.open(s["gt"])); return (a[..., 0] if a.ndim == 3 else a) > th
