"""一次任务：一张照片 → 带骨骼的 3D 宠物。每一步都是固定参数，不逐只调整。"""
import glob, io, os, shutil, time, uuid
from concurrent.futures import ThreadPoolExecutor, wait

import cv2
import numpy as np
from PIL import Image, ImageOps

import bake2 as bake
import comfy
import hires
import lib
import prompts
import skin

try:  # iPhone 默认格式
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

Image.MAX_IMAGE_PIXELS = 120_000_000
MAX_SIDE = 3072  # 超大照片先缩小；后面只裁宠物附近并缩到 1024
GRAY = (205, 205, 205)
POOL = ThreadPoolExecutor(1)  # 骨骼
SIDE = ThreadPoolExecutor(3)  # 显卡忙着的时候，顺手把后面要用的先算好


class JobError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def open_photo(data):
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception as e:
        raise JobError("bad_photo", f"cannot read the photo: {type(e).__name__}")
    if min(im.size) < 200:
        raise JobError("bad_photo", f"photo too small: {im.width}x{im.height}")
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return im


def largest_part(cut):
    """抠图结果只留最大的一块，用来定位宠物。"""
    a = np.array(cut.convert("RGBA"))
    _, lab, st, _ = cv2.connectedComponentsWithStats((a[..., 3] > 100).astype(np.uint8))
    if len(st) < 2 or st[1:, 4].max() < 0.005 * lab.size:
        raise JobError("no_pet", "no animal found in the photo")
    k = 1 + st[1:, 4].argmax()
    a[..., 3] = np.where(cv2.dilate((lab == k).astype(np.uint8), np.ones((9, 9))) > 0, a[..., 3], 0)
    return Image.fromarray(a)


def crop_photo(photo, cut):
    """原照片裁到宠物附近，保留背景和全部细节；尽量不出画面，出了才补灰边。"""
    x0, y0, x1, y1 = cut.getchannel(3).point(lambda v: 255 * (v > 25)).getbbox()
    s = round(max(x1 - x0, y1 - y0) * 1.2)
    pos = lambda lo, hi, full: (full - s) // 2 if s >= full else min(max((lo + hi - s) // 2, 0), full - s)
    bg = Image.new("RGB", (s, s), GRAY)
    bg.paste(photo, (-pos(x0, x1, photo.width), -pos(y0, y1, photo.height)))
    return bg.resize((1024, 1024), Image.LANCZOS)


def paste_face(front, face_in, face):
    """重画的正脸对齐后贴回正面图，接缝处消掉整体偏色。"""
    im, b = front, hires.headbox(front)
    a, c = np.array(face_in), np.array(face.resize((1024, 1024), Image.LANCZOS))
    gray = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (0, 0), 3).astype(np.float32)
    M = np.eye(2, 3, dtype=np.float32)
    try:
        _, M = cv2.findTransformECC(gray(a), gray(c), M, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)
    except cv2.error:
        pass
    c = cv2.warpAffine(c, M, (1024, 1024), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    s = b[2] - b[0]
    c = cv2.resize(c, (s, s), interpolation=cv2.INTER_AREA)
    y, x = np.mgrid[:s, :s] / s - 0.5
    m = np.clip((0.40 - np.hypot(x, y + 0.04)) / 0.12, 0, 1)[..., None]
    o, X, Y = np.array(im), b[0], b[1]
    y0, x0 = max(0, Y), max(0, X)
    t = o[y0:Y + s, x0:X + s]
    c, m = (v[y0 - Y:y0 - Y + t.shape[0], x0 - X:x0 - X + t.shape[1]] for v in (c, m))
    q = (t[..., 3:] > 200) & (m > 0.05) & (m < 0.6)
    d = (t[..., :3].astype(float) - c)[q[..., 0]].mean(0) if q.any() else 0
    t[..., :3] = np.clip(t[..., :3] * (1 - m) + (c + d) * m, 0, 255)
    return Image.fromarray(o)


def y_up(V):
    return np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1)


class Job:
    def __init__(self, photo_bytes, species, blip, rig, root="/work/jobs"):
        self.photo_bytes, self.species, self.blip_worker, self.rig_worker = photo_bytes, species, blip, rig
        self.key = "j" + uuid.uuid4().hex[:10]
        self.dir = f"{root}/{self.key}"
        os.makedirs(self.dir)
        os.makedirs(f"{comfy.IN}/3d", exist_ok=True)
        self.timings = {}
        self.before_shape = lambda: None  # 冷启动时在这里等 BLIP-3D 加载完

    def path(self, name):
        return f"{self.dir}/{name}"

    def _put(self, im, name):
        """放进 ComfyUI 输入目录。文件名带任务号，不会误用上一次的缓存。"""
        fn = f"{self.key}-{name}.png"
        im.save(f"{comfy.IN}/{fn}", compress_level=1)
        return fn

    def _draw(self, images, prompt, res, name):
        prefix = f"{self.key}-{name}"
        comfy.run(comfy.draw_graph(images, prompt, res, prefix))
        shutil.move(comfy.output(prefix), self.path(name + ".png"))
        return Image.open(self.path(name + ".png")).convert("RGB")

    def _cut(self, files):
        prefixes = {f"{self.key}-c{name}": fn for name, fn in files.items()}
        comfy.run(comfy.cut_graph(prefixes))
        return {name: Image.open(comfy.output(f"{self.key}-c{name}")).convert("RGBA") for name in files}

    # ── 步骤 ──
    def crop(self):
        photo = open_photo(self.photo_bytes)
        cut = largest_part(self._cut({"photo": self._put(photo, "photo")})["photo"])
        self.ref = self._put(crop_photo(photo, cut), "ref")

    def sheet(self):
        im = self._draw([self.ref], prompts.sheet(self.species), 2048, "sheet")
        h = im.width // 2
        files = {v: self._put(im.crop((i % 2 * h, i // 2 * h, (i % 2 + 1) * h, (i // 2 + 1) * h)), "v" + v) for i, v in enumerate(comfy.VIEWS)}
        self.views = self._cut(files)
        for v, im in self.views.items():
            if im.getchannel(3).point(lambda a: 255 * (a > 128)).getbbox() is None:
                raise JobError("internal", f"the {v} view came out empty")
            im.save(self.path(f"s1-{v}.png"), compress_level=1)
        self.shape_req = {"views": {v: self.path(f"s1-{v}.png") for v in comfy.VIEWS}, "out": self.path("shape.npz")}
        self.ahead = SIDE.submit(self._ahead)
        self.webp = SIDE.submit(lambda: Image.open(self.path("sheet.png")).convert("RGB").save(self.path("views.webp"), quality=90))

    def _ahead(self):
        """画正脸时，建模程序先把四面图处理好（只用 CPU）。没做成也没关系，建模时会自己再做。"""
        try:
            self.blip_worker.call(self.key + "-a", dict(self.shape_req, only_prepare=True), 300)
        except Exception as e:
            print(f"prepare ahead failed: {type(e).__name__}: {e}", flush=True)

    def face(self):
        front = self.views["front"]
        bg = Image.new("RGB", front.size, GRAY)
        bg.paste(front, mask=front.getchannel(3))
        face_in = bg.crop(hires.headbox(front)).resize((1024, 1024), Image.LANCZOS)
        face = self._draw([self.ref, self._put(face_in, "face-in")], prompts.face(self.species), 1024, "face")
        paste_face(front, face_in, face).save(self.path("f1-front.png"), compress_level=1)
        for v in ("left", "back", "right"):
            shutil.copy(self.path(f"s1-{v}.png"), self.path(f"f1-{v}.png"))
        self.hi = SIDE.submit(hires.make, self.path("s1-front.png"), self.path("face.png"), None, self.path("hi.png"))

    def shape(self):
        t = time.time()
        self.before_shape()
        self.timings["wait_blip"] = round(time.time() - t, 2)
        comfy.free()
        self.ahead.result()
        self.blip_info = self.blip_worker.call(self.key, self.shape_req, 150)

    def shell(self):
        z = np.load(self.path("shape.npz"))
        self.donor = dict(V=y_up(z["CV"].astype(np.float64)), F=None, T=None, U=None, C=z["C"].astype(np.float64))
        fn, prefix = f"3d/{self.key}-shape.glb", f"3d/{self.key}-shell"
        lib.geom(f"{comfy.IN}/{fn}", y_up(z["V"].astype(np.float64)), z["F"].astype(np.int64))
        comfy.run(comfy.shell_graph(fn, prefix), 120)
        shutil.move(comfy.output(prefix), self.path("shell.glb"))

    def color(self):
        self.hi.result()
        m = bake.main(self.path("shell.glb"), self.path("f1"), self.path("pet.glb"), unwrap=comfy.unwrap, hires=self.path("hi.png"), donor=self.donor, calm_it=30, on_mesh=self._start_rig)
        self.info = dict(faces=int(m["faces"]), cover=m["cover"], color_steps=m["time"])

    def _start_rig(self, V, F):
        """形状定下来就开始装骨骼，和上色同时进行。骨骼只看形状，不看颜色。"""
        lib.geom(self.path("mesh.glb"), V, F)
        self._rig = POOL.submit(self.rig_worker.call, self.key, {"src": self.path("mesh.glb"), "out": self.path("rig.glb")}, 90)

    def bones(self):
        """骨骼失败不算整单失败，交付不带骨骼的模型。"""
        try:
            self._rig.result()
            skin.go(self.path("rig.glb"), self.path("pet.glb"), self.path("pet-rigged.glb"))
            os.replace(self.path("pet-rigged.glb"), self.path("pet.glb"))
            self.info["rigged"] = True
        except Exception as e:
            print(f"rig failed: {type(e).__name__}: {e}", flush=True)
            self.info.update(rigged=False, rig_error=f"{type(e).__name__}: {e}"[:300])

    def run(self):
        for name in ("crop", "sheet", "face", "shape", "shell", "color", "bones"):
            t = time.time()
            try:
                getattr(self, name)()
            finally:
                self.timings[name] = round(time.time() - t, 2)
                print(f"step {name} {self.timings[name]}s", flush=True)
        self.webp.result()
        return dict(self.info, mb=round(os.path.getsize(self.path("pet.glb")) / 1e6, 2), shape_steps=self.blip_info)

    def clean(self):
        for f in (getattr(self, n, None) for n in ("ahead", "webp", "hi", "_rig")):
            if f:
                wait([f], 5)  # 中途失败时，别在它们还在写文件时删目录
        shutil.rmtree(self.dir, ignore_errors=True)
        for d in (comfy.IN, f"{comfy.IN}/3d", comfy.OUT, f"{comfy.OUT}/3d"):
            for f in glob.glob(f"{d}/{self.key}-*"):
                os.remove(f)
