"""design_tfgrpo.md §58 공용: 묶음 단위 부트스트랩 (tfz46_score.py 78–111 줄과 같은 방식: 묶음을 뽑아 사진 가중치) · 판정 규칙 (§58-A1).
판정: 기준값 v0 · 폭 d — "있다" = 구간이 v0 를 안 품고 점추정이 v0 ± d 밖, "없다" = 구간 전체가 v0 ± d 안, 그 밖 "판단 못 함"."""
import numpy as np, collections

NDRAW = 2000


def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


class Boot:
    """items = [(key, group)] → W[draw, item] = 그 항목의 묶음이 뽑힌 횟수."""
    def __init__(self, groups, seed=0):
        gk = sorted(set(groups)); gi = {g: n for n, g in enumerate(gk)}; rng = np.random.default_rng(seed)
        draws = [rng.choice(len(gk), len(gk)) for _ in range(NDRAW)]
        idx = np.array([gi[g] for g in groups], dtype=int)
        self.W = np.stack([np.bincount(d, minlength=len(gk)) for d in draws])[:, idx].astype(np.float64) if len(groups) else np.zeros((NDRAW, 0))
        self.n = len(groups); self.ng = len(gk)

    def mean(self, x, m=None):
        """x 의 가중 평균 (m = 쓸 항목). → (점추정, [lo, hi])"""
        x = np.asarray(x, np.float64); m = np.ones(len(x), bool) if m is None else np.asarray(m, bool); m = m & np.isfinite(x)
        if not m.any(): return None, None
        w = self.W[:, m]; den = w.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"): v = np.where(den > 0, (w @ x[m]) / den, np.nan)
        v = v[np.isfinite(v)]; return float(np.mean(x[m])), ([float(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) else None)

    def ratio(self, num, den, m=None):
        """Σnum / Σden (가중). → (점추정, 구간)"""
        num = np.asarray(num, np.float64); den = np.asarray(den, np.float64); m = np.ones(len(num), bool) if m is None else np.asarray(m, bool)
        if not m.any() or den[m].sum() <= 0: return None, None
        w = self.W[:, m]; a = w @ num[m]; b = w @ den[m]
        with np.errstate(invalid="ignore", divide="ignore"): v = np.where(b > 0, a / b, np.nan)
        v = v[np.isfinite(v)]; return float(num[m].sum() / den[m].sum()), ([float(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) else None)

    def ratio_combo(self, pairs, m=None):
        """(12-04 더함, 표 2 · 표 1 cIoU 짝 차) Σ coef · (ΣI / ΣU) — 같은 재표집에서 여러 cIoU 의 선형 결합 (예: [(1, I_a, U_a), (-1, I_b, U_b)] = cIoU_a − cIoU_b). → (점추정, 구간)"""
        n = len(pairs[0][1]); m = np.ones(n, bool) if m is None else np.asarray(m, bool)
        if not m.any(): return None, None
        w = self.W[:, m]; est = 0.0; v = np.zeros(w.shape[0])
        for c, I, U in pairs:
            I = np.asarray(I, np.float64)[m]; U = np.asarray(U, np.float64)[m]
            if U.sum() <= 0: return None, None
            est += c * I.sum() / U.sum(); b = w @ U
            with np.errstate(invalid="ignore", divide="ignore"): v = v + c * np.where(b > 0, (w @ I) / b, np.nan)
        v = v[np.isfinite(v)]; return float(est), ([float(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) else None)

    def diff_mean(self, x, y, mx=None, my=None):
        """두 부분집합 평균의 차 (x 평균 − y 평균, 같은 재표집). → (점추정, 구간)"""
        x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
        mx = (np.ones(len(x), bool) if mx is None else np.asarray(mx, bool)) & np.isfinite(x); my = (np.ones(len(y), bool) if my is None else np.asarray(my, bool)) & np.isfinite(y)
        if not mx.any() or not my.any(): return None, None
        wx, wy = self.W[:, mx], self.W[:, my]; dx, dy = wx.sum(1), wy.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"): v = np.where((dx > 0) & (dy > 0), (wx @ x[mx]) / dx - (wy @ y[my]) / dy, np.nan)
        v = v[np.isfinite(v)]; return float(np.mean(x[mx]) - np.mean(y[my])), ([float(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) else None)

    def log_ratio_rates(self, a, b, m=None):
        """log(Σa / Σb) — 관측 / 기대 배수. → (점추정, 구간) (log 값)"""
        a = np.asarray(a, np.float64); b = np.asarray(b, np.float64); m = np.ones(len(a), bool) if m is None else np.asarray(m, bool)
        if not m.any() or a[m].sum() <= 0 or b[m].sum() <= 0: return None, None
        w = self.W[:, m]; A = w @ a[m]; Bv = w @ b[m]
        with np.errstate(invalid="ignore", divide="ignore"): v = np.where((A > 0) & (Bv > 0), np.log(A / Bv), np.nan)
        v = v[np.isfinite(v)]; return float(np.log(a[m].sum() / b[m].sum())), ([float(q) for q in np.percentile(v, [2.5, 97.5])] if len(v) else None)


def verdict(est, ci, v0, d):
    if est is None or ci is None: return "판단 못 함"
    lo, hi = ci
    if (lo > v0 or hi < v0) and abs(est - v0) > d: return "있다"
    if lo >= v0 - d and hi <= v0 + d: return "없다"
    return "판단 못 함"


def pack(est, ci, v0=None, d=None, n=None, **kw):
    o = dict(est=r4(est), ci=[r4(c) for c in ci] if ci else None)
    if v0 is not None: o.update(v0=v0, d=round(d, 4), verdict=verdict(est, ci, v0, d))
    if n is not None: o["n"] = n
    o.update(kw); return o


def chisq(obs, exp):
    """적합도 카이제곱 (기대 > 0 칸만). → (통계량, 자유도, p)"""
    from scipy.stats import chi2
    obs = np.asarray(obs, np.float64); exp = np.asarray(exp, np.float64); k = exp > 0
    if k.sum() < 2: return None, 0, None
    s = float(((obs[k] - exp[k]) ** 2 / exp[k]).sum()); df = int(k.sum() - 1); return s, df, float(chi2.sf(s, df))
