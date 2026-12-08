"""why2.md §8.32 합친 구성의 CPU 부분 (서버·로컬 공용, numpy 만). 단계 0 (3) / 1 빈 출력 대신하기 / 2 2b / 3 1a 상자."""
import numpy as np
NARROW = ("support", "grasp", "press", "pull")
def unp(x, H, W): return np.unpackbits(x, axis=-1)[..., :W].astype(bool) if x.size else np.zeros((0, H, W), bool)
def iou(a, b): u = np.logical_or(a, b).sum(); return float(np.logical_and(a, b).sum() / u) if u else 0.0
def instances(om, os_):
    idx = [i for i in range(len(os_)) if os_[i] >= .5] or ([0] if len(os_) else []); keep = []
    for i in idx:
        if all(iou(om[i], om[j]) < .8 for j in keep): keep.append(i)
    return keep
def base(z):
    """반환: H, W, 개념 마스크, 점수, (3) ua, 물체 합, 인스턴스 수"""
    H, W = [int(v) for v in z["shape"]]; cm = unp(z["concept"], H, W); cs = np.asarray(z["concept_scores"]); om = unp(z["obj"], H, W); inst = instances(om, z["obj_scores"])
    hi = [i for i in range(len(cs)) if cs[i] >= .5]; ua = np.logical_or.reduce(cm[hi or [0]]) if len(cs) else np.zeros((H, W), bool)
    O = np.logical_or.reduce(om[inst]) if inst else np.zeros((H, W), bool); return H, W, cm, cs, ua, O, len(inst)
def fill2b(cm, cs, ua, O, count):
    """2 단계: 기대 개수 > 찾은 수일 때만 면적 조건 2b. 반환: (마스크, 적용 여부, 더한 수)"""
    hi = [i for i in range(len(cs)) if cs[i] >= .5]
    found = sum(1 for i in hi if O.any() and np.logical_and(cm[i], O).sum() >= .8 * max(1, cm[i].sum()))
    if not (isinstance(count, int) and count > found) or not hi or not O.any(): return ua, False, 0
    fa = cm[hi[0]].sum(); add = [i for i in range(len(cs)) if .3 <= cs[i] < .5 and np.logical_and(cm[i], O).sum() >= .8 * max(1, cm[i].sum()) and .5 * fa <= cm[i].sum() <= 2 * fa]
    return (np.logical_or.reduce([ua] + [cm[i] for i in add]) if add else ua), bool(add), len(add)
def bbox(m, pad=.15):
    ys, xs = np.nonzero(m)
    if not len(xs): return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); px, py = (x1 - x0) * pad + 8, (y1 - y0) * pad + 8
    return int(max(0, x0 - px)), int(min(m.shape[1], x1 + px + 1)), int(max(0, y0 - py)), int(min(m.shape[0], y1 + py + 1))
