"""why2.md §8.47 공용 설정 (생성 스크립트 axes_ex/gran/zoom/ss 가 씀).
AXES_XE=1   : AED·EgoAfford 전체 2,592 만 돌고 판단 집합에 필요한 단계만 만든다 (분석 전용).
AXES_OUT    : 출력 뿌리 (기본 out/axes). 로컬–세라프 비교는 다른 폴더에.
AXES_ITEMS  : 표본 목록 json (기본 out/comb/rows2_xe.json), 점은 "point"
AXES_KEYS   : 키 목록 json 경로 — 그 키만 돈다.
SAM_CKPT, SEMSAM_REPO, SEMSAM_CKPT : 체크포인트·저장소 경로 (기본 = 로컬 경로).
AXES_LOWMEM=1 : (로컬 3070 전용) SAM fp16 자동 혼합 + 큰 조각 축소. 기본 꺼짐 = dev 와 같은 설정."""
import json, os
XE = bool(os.environ.get("AXES_XE")); LOWMEM = bool(os.environ.get("AXES_LOWMEM")); OUT = os.environ.get("AXES_OUT", "out/axes")
SAM_CKPT = os.environ.get("SAM_CKPT", "models/sam/sam_vit_h_4b8939.pth")
SEMSAM_REPO = os.environ.get("SEMSAM_REPO", "ext/Semantic-SAM")
SEMSAM_CKPT = os.environ.get("SEMSAM_CKPT", "ext/ckpt/swinl_only_sam_many2many.pth")
ITEMS = os.environ.get("AXES_ITEMS", "out/comb/rows2_xe.json")  # §13 벤치마크: 같은 꼴의 목록 (+ point) 을 넣으면 그 표본만
def items():
    return {x["key"]: dict(key=x["key"], ds=x["split"], id=x["key"].split("__", 1)[1], img=x["img"], npz=x["npz"], gt=x["gt"], trps=x["trps"]) for x in json.load(open(ITEMS))}
def rows():
    """AXES_ITEMS 의 Qwen 점 (out/ns/rows.json 에 없는 표본용)"""
    if "AXES_ITEMS" not in os.environ: return {}
    return {x["key"]: dict(point=x.get("point")) for x in json.load(open(ITEMS))}
def subset(IT):
    if not os.environ.get("AXES_KEYS"): return IT
    ks = set(json.load(open(os.environ["AXES_KEYS"]))); return {k: v for k, v in IT.items() if k in ks}
