"""上色里最慢的两块搬到显卡：大半径模糊、大范围找对应。数值和 OpenCV 版一致"""
import numpy as np, torch, torch.nn.functional as Fn, cv2, functools
DEV = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
@functools.lru_cache(64)
def ker(s): k = int(round(s * 8 + 1)) | 1; return torch.from_numpy(cv2.getGaussianKernel(k, s, cv2.CV_32F).ravel()).to(DEV)
def blur(x, s, border='reflect'):
    """x: (N,H,W)。边界处理同 OpenCV 默认"""
    k = ker(float(s)); r = len(k) // 2; x = x[:, None]; n, _, h, w = x.shape
    def idx(m): i = torch.arange(-r, m + r, device=x.device).abs() % (2 * m - 2); return torch.where(i >= m, 2 * m - 2 - i, i)
    x = Fn.conv2d(x[..., idx(w)], k[None, None, None]); return Fn.conv2d(x[:, :, idx(h)], k[None, None, :, None])[:, 0]
T = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(DEV)
def loct(g, m, s):
    """g: (C,H,W)，m: (H,W) 0/1"""
    w = blur(m[None], s) + 1e-3; mu = blur(g * m, s) / w; sd = torch.sqrt(blur((g - mu) ** 2 * m, s) / w) + 6; return torch.clip((g - mu) / sd, -2.5, 2.5) * m
def loc(g, m, s=24): return loct(T(g)[None], T(m), s)[0].cpu().numpy()
def lab3(im, q, s=40, sm=3):
    """三个通道一次算：局部归一后再轻微模糊"""
    x = loct(T(cv2.cvtColor(im, cv2.COLOR_RGB2LAB)).permute(2, 0, 1), T(q), s); return blur(x, sm).permute(1, 2, 0).cpu().numpy()
def coarse(R, q, S, k, D=6, rad=14):
    A = k > 0; H, W = q.shape; h, w = H // D + 1, W // D + 1
    def ft(im, mk):
        m = T(mk); x = blur(loct(T(cv2.cvtColor(im, cv2.COLOR_RGB2LAB)).permute(2, 0, 1), m, 40), 2.5) * torch.tensor([1., .8, .8], device=DEV)[:, None, None]
        return area(torch.cat([x, m[None] * 4]))
    def area(x): return Fn.avg_pool2d(Fn.pad(x[None], (0, w * D - W, 0, h * D - H), mode='replicate'), D)[0]
    a, b = ft(R, q), Fn.pad(ft(S, A), (rad,) * 4); n = 2 * rad + 1
    C = torch.stack([(a - b[:, i:i + h, j:j + w]).abs().sum(0) for i in range(n) for j in range(n)]).clamp(max=5); C = blur(C, 2.2)
    g = torch.arange(-rad, rad + 1, device=DEV, dtype=torch.float32); y, x = [t.reshape(-1, 1, 1) for t in torch.meshgrid(g, g, indexing='ij')]; m = area(T(q)[None])[0] + 1e-3
    C = C + .0015 * (x * x + y * y); s = C[::7].sort(0).values; med = (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2; cf = (med - C.min(0).values).clamp(min=.02) * m; f = None; bc = blur(cf[None], 2.) + 1e-6
    for lam in (0, .004, .01, .025, .06, .15, .3):
        E = C if f is None else C + lam * ((x - f[0]) ** 2 + (y - f[1]) ** 2); w_ = torch.softmax(-E / .04, 0); u = torch.stack([(w_ * x).sum(0), (w_ * y).sum(0)]); f = blur(u * cf, 2.) / bc
    f = f.permute(1, 2, 0).cpu().numpy(); return (cv2.resize(f, (w * D, h * D), interpolation=cv2.INTER_CUBIC)[:H, :W] * D).astype(np.float32)
