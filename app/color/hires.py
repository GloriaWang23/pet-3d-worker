"""把重画的正脸特写贴回正面图，出两张：原尺寸（对齐、取色用）和 2.5 倍高清（脸部贴图用）"""
import cv2, numpy as np; from PIL import Image
K = 2.5
def headbox(im):
    a = np.array(im.getchannel(3)) > 128; ys, xs = np.nonzero(a); y0, H = ys.min(), ys.max() - ys.min(); s = .56 * H; cx = np.median(xs[ys < y0 + .4 * H]); x, y = cx - s / 2, y0 - .04 * H; return [int(round(v)) for v in (x, y, x + s, y + s)]
def paste(o, c, d, box, k):
    """o：正面图 RGBA；c：对齐好的特写；box：头部方框（o 的坐标 / k）"""
    x0, y0, s = (int(round(v * k)) for v in (box[0], box[1], box[2] - box[0])); c = cv2.resize(c, (s, s), interpolation=cv2.INTER_AREA if s < c.shape[0] else cv2.INTER_CUBIC).astype(float); y, x = np.mgrid[:s, :s] / s - .5; m = np.clip((.40 - np.hypot(x, y + .04)) / .12, 0, 1)[..., None]
    X, Y = max(0, x0), max(0, y0); t = o[Y:y0 + s, X:x0 + s]; h, w = t.shape[:2]; c, m = (v[Y - y0:Y - y0 + h, X - x0:X - x0 + w] for v in (c, m))
    if d is None: q = (t[..., 3:] > 200) & (m > .05) & (m < .6); d = (t[..., :3].astype(float) - c)[q[..., 0]].mean(0) if q.any() else np.zeros(3)  # 接缝一圈的平均色差，消掉整体偏色
    t[..., :3] = np.clip(t[..., :3] * (1 - m) + (c + d) * m, 0, 255); return o, d
def make(front, face, low=None, high=None):
    im = Image.open(front).convert('RGBA'); b = headbox(im); g = Image.new('RGB', im.size, (205, 205, 205)); g.paste(im, mask=im.getchannel(3)); a = np.array(g.crop(b).resize((1024, 1024), Image.LANCZOS)); c = np.array(Image.open(face).convert('RGB').resize((1024, 1024), Image.LANCZOS))
    G = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (0, 0), 3).astype(np.float32); M = np.eye(2, 3, dtype=np.float32); cc = 0
    try: cc, M = cv2.findTransformECC(G(a), G(c), M, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)
    except cv2.error: pass
    if cc < .9: M = np.eye(2, 3, dtype=np.float32)
    c = cv2.warpAffine(c, M, (1024, 1024), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); o, d = paste(np.array(im), c, None, b, 1)
    if low: Image.fromarray(o).save(low)
    if high: h = np.array(im.resize((int(im.width * K), int(im.height * K)), Image.LANCZOS)); Image.fromarray(paste(h, c, d, b, K)[0][..., :3]).save(high)
    return round(float(cc), 3)
