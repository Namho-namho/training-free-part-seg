# 시각 비교 공용 그리기: 정답 = 초록 윤곽, 예측 = 빨강 채움(여러 마스크는 색 구분), 칸마다 제목·IoU
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import os; FONT = os.environ.get("VIZ_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
def font(sz):
    try: return ImageFont.truetype(FONT, sz)
    except Exception: return ImageFont.load_default()
PALETTE = [(230, 25, 75), (0, 130, 200), (255, 225, 25), (145, 30, 180), (245, 130, 48), (70, 240, 240), (240, 50, 230), (128, 128, 0), (0, 128, 128), (170, 110, 40)]
def unp(a, H, W): return np.unpackbits(a, axis=-1)[..., :W].astype(bool) if a.size else np.zeros((0, H, W), bool)
def iou(a, b): u = np.logical_or(a, b).sum(); return float(np.logical_and(a, b).sum() / u) if u else 0.0
def gtm(p, shape=None):
    g = cv2.imread(p, 0); g = (g > 127) if g.max() > 1 else (g > 0)
    if shape is not None and g.shape != tuple(shape): g = cv2.resize(g.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    return g
def load_rgb(p, shape=None):
    im = cv2.imread(p, cv2.IMREAD_COLOR)[:, :, ::-1]
    if shape is not None and im.shape[:2] != tuple(shape): im = cv2.resize(im, (shape[1], shape[0]))
    return im
def panel(im, gt, masks=(), colors=None, point=None, size=300, alpha=.5, labels=None):
    """im RGB, gt bool, masks list of bool. 반환: size 긴 변으로 축소한 RGB."""
    v = im.astype(np.float32).copy()
    for k, m in enumerate(masks):
        c = np.array(colors[k] if colors else (230, 25, 75), np.float32); v[m] = (1 - alpha) * v[m] + alpha * c
    v = v.astype(np.uint8); sc = size / max(v.shape[:2]); W, H = max(1, int(v.shape[1] * sc)), max(1, int(v.shape[0] * sc)); v = cv2.resize(v, (W, H))
    if gt is not None:
        g = cv2.resize(gt.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST); cnt, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(v, cnt, -1, (0, 220, 0), 2)
    if point is not None:
        x, y = int(point[0] * sc), int(point[1] * sc); cv2.circle(v, (x, y), 6, (255, 255, 255), -1); cv2.circle(v, (x, y), 6, (0, 0, 0), 2); cv2.drawMarker(v, (x, y), (255, 0, 0), cv2.MARKER_CROSS, 10, 2)
    if labels:
        for k, (m, t) in enumerate(labels):
            if m is None or not m.any(): continue
            ys, xs = np.nonzero(cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST))
            if len(xs): cv2.putText(v, t, (int(xs.mean()) - 10, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 3); cv2.putText(v, t, (int(xs.mean()) - 10, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, .45, tuple(int(c) for c in (colors[k] if colors else (0, 0, 0))), 1)
    return v
def card(img, title, sub="", size=300, th=46, fs=14):
    """제목·부제를 아래에 붙인 고정 크기 칸."""
    h = img.shape[0]; c = Image.new("RGB", (size, h + th), "white"); c.paste(Image.fromarray(img), (0, 0)); d = ImageDraw.Draw(c)
    d.text((4, h + 2), title[:44], fill="black", font=font(fs)); d.text((4, h + 2 + fs + 4), sub[:52], fill=(90, 90, 90), font=font(fs - 2))
    return c
def row(cards, gap=6):
    W = sum(c.width for c in cards) + gap * (len(cards) - 1); H = max(c.height for c in cards); r = Image.new("RGB", (W, H), "white"); x = 0
    for c in cards: r.paste(c, (x, 0)); x += c.width + gap
    return r
def stack(rows, header=None, gap=10, fs=18):
    W = max(r.width for r in rows); hh = (fs + 14) if header else 0; H = sum(r.height for r in rows) + gap * (len(rows) - 1) + hh; s = Image.new("RGB", (W, H), "white"); y = hh
    if header: ImageDraw.Draw(s).text((6, 4), header, fill="black", font=font(fs))
    for r in rows: s.paste(r, (0, y)); y += r.height + gap
    return s
def label_strip(text, w, h=34, fs=15):
    c = Image.new("RGB", (w, h), (245, 245, 245)); ImageDraw.Draw(c).text((6, 8), text[:int(w / 7.5)], fill="black", font=font(fs)); return c
