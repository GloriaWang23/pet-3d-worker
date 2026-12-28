"""BLIP-3D 常驻程序：四面图 → 形状 + 表面颜色点（颜色只用来定五官位置）。

权重固定在内存里，要用哪一份才复制到显卡。加载时不碰显存，所以可以一边画图一边加载。
BLIP_LOAD=cuda 时改用测试时的方式（先整个加载到显卡再放回内存），主程序会等它加载完才开始画图。
"""
import os, sys, time

T0 = time.time()
BLIP, MODELS, IPC = os.environ["BLIP_DIR"], os.environ["MODELS_DIR"], os.environ["IPC_DIR"]
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), BLIP]
os.chdir(BLIP)
from ipc import serve  # noqa: E402

QWEN = ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203", "qwen3-vl-2b")
DINO = ("camenduru/dinov3-vitl16-pretrain-lvd1689m", "3c276edd87d6f6e569ff0c4400e086807d0f3881", "dinov3-vitl16")


def write_paths():
    """BLIP-3D 按 HuggingFace 缓存目录找依赖。用软链搭一个同样的目录，指向我们自己的模型仓库，不联网。"""
    import yaml
    cache = "/work/blip-cache"
    for repo, rev, folder in (QWEN, DINO):
        d = f"{cache}/hub/models--{repo.replace('/', '--')}/snapshots"
        os.makedirs(d, exist_ok=True)
        if not os.path.islink(f"{d}/{rev}"):
            os.symlink(f"{MODELS}/blip/{folder}", f"{d}/{rev}")
    f = "/work/blip-paths.yaml"
    with open(f, "w") as fh:
        yaml.safe_dump({
            "data_root": "/tmp", "manifests": "/tmp", "runs": "/tmp", "hf_cache": cache,
            "encoders": {"qwen": f"{QWEN[0]}@{QWEN[1]}", "dino": f"{DINO[0]}@{DINO[1]}"},
            "trellis2_ckpt": f"{MODELS}/blip/trellis2", "ss_decoder": f"{MODELS}/blip/trellis2/ckpts/ss_dec_conv3d_16l8_fp16",
            "uni3d_ckpt": None, "voxel_table": None,
        }, fh)
    os.environ["BLIP3D_PATHS"] = f


write_paths()
import numpy as np  # noqa: E402
import torch  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from PIL import Image  # noqa: E402
from blip3d.utils import backend  # noqa: E402

backend.setup("eval")  # 要在导入模型代码之前选好注意力后端
import cumesh  # noqa: E402
import blip3d.infer.cascade as cascade  # noqa: E402
import blip3d.train.ckpt as ckpt  # noqa: E402
from blip3d.cond import prep as P  # noqa: E402
from blip3d.infer.export import decode  # noqa: E402
import blip3d.infer.pipeline as pipeline  # noqa: E402
from blip3d.infer.presets import preset_for  # noqa: E402

print(f"imports {time.time() - T0:.1f}s", flush=True)


def load_needed(ckpt_dir, use_ema=True, require_ema=True):
    """只读用得上的权重。形状模型的文件里有 6 GB 是训练时带进去的旧解码器，原来的代码读完就扔。"""
    from safetensors import safe_open
    with safe_open(f"{ckpt_dir}/model.safetensors", "pt") as f:
        return {k: f.get_tensor(k) for k in f.keys() if not k.startswith(ckpt.V12_DEAD_PREFIXES)}


ckpt.load_state = load_needed


def load_tower(*args, **kwargs):
    """建模型时不生成随机初始值：马上就会被真权重盖掉，却要花几十秒。有权重没读到时，原来的代码会报错。"""
    init, names = torch.nn.init, ("uniform_", "normal_", "constant_", "ones_", "zeros_", "trunc_normal_", "xavier_uniform_", "xavier_normal_", "kaiming_uniform_", "kaiming_normal_")
    old = {n: getattr(init, n) for n in names}
    try:
        for n in names:
            setattr(init, n, lambda tensor, *a, **k: tensor)
        return _load_tower(*args, **kwargs)
    finally:
        for n, f in old.items():
            setattr(init, n, f)


_load_tower, pipeline.load_tower = pipeline.load_tower, load_tower
ON_CPU = os.environ.get("BLIP_LOAD", "cpu") == "cpu"
STEPS, TEX_STEPS, SEED = 12, 6, 42
SHAPE_512 = replace(cascade.CASCADE_1024_SHAPE_512, steps=STEPS)


def hold(m):
    """内存里固定存一份权重；上显卡就复制过去，下显卡直接丢掉，不往回搬。"""
    if getattr(m, "_held", None) is None:
        m._held = [(t, t.data.cpu().pin_memory()) for t in [*m.parameters(), *m.buffers()]]
        for t, c in m._held:
            t.data = c
    return m._held


def put(m, device):
    h = hold(m)
    if device == "cpu":
        for t, c in h:
            t.data = c
    elif h and h[0][0].device.type != "cuda":
        for t, c in h:
            t.data = c.cuda(non_blocking=True)
        torch.cuda.synchronize()


def move(tower, device):
    for a in ("flow", "connector", "views"):
        m = getattr(tower, a, None)
        if m is not None:
            put(m, device)


class OneAtATime(dict):
    """取哪个模型就只让哪个在显卡上。"""
    def __getitem__(self, k):
        for j, t in self.items():
            if j != k and t is not None:
                move(t, "cpu")
        t = dict.get(self, k)
        move(t, "cuda")
        return t

    def park(self):
        for t in self.values():
            move(t, "cpu")
        torch.cuda.empty_cache()


t = time.time()
w = f"{MODELS}/blip"
PIPE = pipeline.Pipeline.cascade_1024(f"{w}/ss_ema", f"{w}/shape_ema", f"{w}/shape_1024_ema", f"{w}/tex_1024_ema", device="cpu" if ON_CPU else "cuda")
print(f"weights read {time.time() - t:.1f}s", flush=True)


def encoders(device):
    put(PIPE.encoder.qwen, device)
    put(PIPE.encoder.dino.model, device)
    if device == "cpu":
        torch.cuda.empty_cache()


t = time.time()
with ThreadPoolExecutor(6) as pool:  # 几个模型同时固定到内存
    list(pool.map(lambda m: put(m, "cpu"), [m for x in PIPE.towers.values() for m in (x.flow, x.connector, x.views) if m is not None] + [PIPE.encoder.qwen, PIPE.encoder.dino.model]))
PIPE.towers = OneAtATime(PIPE.towers)
if not ON_CPU:
    torch.cuda.empty_cache()
print(f"weights pinned {time.time() - t:.1f}s", flush=True)
_on_gpu = not ON_CPU


def activate():
    """第一次任务时才把常驻显卡的小部件（解码器等约 2 GB）放上去。"""
    global _on_gpu
    if _on_gpu:
        return
    e = PIPE.encoder
    PIPE.device = e.device = "cuda"
    for k in ("structural", "_mean", "_std"):
        setattr(e, k, getattr(e, k).cuda())
    PIPE.stats = PIPE.stats.to("cuda")
    for d in (PIPE.dec.ss, PIPE.dec.shape, PIPE.dec.tex):
        d.cuda()
    _on_gpu = True


AHEAD = {}  # 提前处理好的图，只留最近一只的


def prepare(req):
    """四面图 → 模型要的输入。只用 CPU，所以可以在画正脸时先做。"""
    views = [frame(req["views"][v]) for v in ("front", "right", "back", "left")]
    return [P.prep_renders(views, qwen_path=PIPE.qwen, dino_size=size) for size in (512, 1024)]


@torch.no_grad()
def make(req):
    if req.get("only_prepare"):
        AHEAD.clear()
        AHEAD[req["out"]] = prepare(req)
        return {}
    try:
        return _make(req)
    finally:
        PIPE.towers.park()
        encoders("cpu")


def frame(path):
    """主体居中放进正方形画布，长边占 55%：和模型训练时的取景一致。输入已经抠好图。"""
    img = Image.open(path).convert("RGBA")
    if max(img.size) > 1024:
        k = 1024 / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.Resampling.LANCZOS)
    ys, xs = np.nonzero(np.array(img)[..., 3] > 0.8 * 255)
    if len(xs) == 0:
        raise RuntimeError("a view is empty after background removal")
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) / 0.55)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(img.crop((x0, y0, x1 + 1, y1 + 1)), (side // 2 - ((x0 + x1) // 2 - x0), side // 2 - ((y0 + y1) // 2 - y0)))
    return canvas.resize((1024, 1024), Image.Resampling.LANCZOS)


def _make(req):
    t = time.time()
    activate()
    a, b = AHEAD.pop(req["out"], None) or prepare(req)
    encoders("cuda")
    ra, rb = PIPE.encoder.encode([a])[0], PIPE.encoder.encode([b])[0]
    encoders("cpu")
    pr = preset_for(a["modality"])
    pr = replace(pr, ss=replace(pr.ss, steps=STEPS), shape=replace(pr.shape, steps=STEPS), tex=replace(pr.tex, steps=TEX_STEPS))
    cascade.CASCADE_1024_SHAPE_512 = SHAPE_512
    t1 = time.time()
    lat = cascade.run_cascade_1024(PIPE.towers, PIPE.dec, PIPE.stats, ra, rb, pr, seed=SEED, resolution=1024)
    if lat.coords.shape[0] == 0:
        raise RuntimeError("the model returned an empty shape")
    PIPE.towers.park()
    torch.cuda.synchronize()
    t2 = time.time()
    mw = decode(PIPE.dec.shape, PIPE.dec.tex, lat)
    n = int(mw.faces.shape[0])
    m = cumesh.CuMesh()
    m.init(mw.vertices.cuda(), mw.faces.cuda())
    m.fill_holes(max_hole_perimeter=3e-2)
    V, F = m.read()
    r = int(lat.resolution)
    m.init(*cumesh.remeshing.remesh_narrow_band_dc(V, F, center=torch.zeros(3, device="cuda"), scale=(r + 3) / r, resolution=r, band=1, project_back=0, verbose=False, bvh=cumesh.cuBVH(V, F)))
    m.simplify(400000, verbose=False)
    V, F = m.read()
    q = mw.vertices.cuda()
    q = q[torch.randperm(len(q), device="cuda")[:400000]].float()
    C = (mw.query_attrs(q)[:, :3].clamp(0, 1) * 255).round().byte()
    np.savez(req["out"], V=V.float().cpu().numpy(), F=F.int().cpu().numpy(), CV=q.cpu().numpy(), C=C.cpu().numpy())
    return {"encode": round(t1 - t, 2), "sample": round(t2 - t1, 2), "decode": round(time.time() - t2, 2), "raw_faces": n, "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}


print(f"BLIP_READY {time.time() - T0:.1f}s", flush=True)
serve(IPC, make)
