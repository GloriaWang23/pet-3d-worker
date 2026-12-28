"""不用显卡的整条流程检查：ComfyUI、BLIP-3D、骨骼用假程序代替，直接给出以前存下的结果；其余（裁图、贴脸、上色、换骨骼、上传、报错）都是真代码。

用法：python tests/test_flow.py <存有 sheet-18.png 等文件的目录> <照片> <骨骼结果.glb>
"""
import asyncio, base64, glob, io, json, os, shutil, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
DATA, PHOTO, RIG = sys.argv[1:4]
N = sys.argv[4] if len(sys.argv) > 4 else "18"
TMP = tempfile.mkdtemp()
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app")
os.environ.update(no_proxy="*", COMFY_ROOT=TMP + "/comfy", IMAGE_TAG="test")
sys.path[:0] = [APP, APP + "/color"]
for d in ("input", "output/3d", "jobs"):
    os.makedirs(f"{TMP}/comfy/{d}", exist_ok=True)
import numpy as np
from PIL import Image

HIST, UP, STATE, FREED, ASKED = {}, {}, {"oom": False, "fail_put": 1, "stuck": False}, [], []


def fake_run(graph):
    save = [n for n in graph.values() if n["class_type"] in ("SaveImage", "SaveGLB")]
    for s in save:
        p = s["inputs"]["filename_prefix"]
        if s["class_type"] == "SaveGLB":
            dst = f"{TMP}/comfy/output/{p}_00001_.glb"
            if p.endswith("-shell"):
                shutil.copy(f"{DATA}/raw-BS-{N}.glb", dst)
            else:  # 贴图展开：显卡上是 ComfyUI 做，这里用 xatlas 代替
                import lib, xatlas
                m = lib.load(f"{TMP}/comfy/input/{p}.glb")
                vm, F, U = xatlas.parametrize(m["V"].astype(np.float32), m["F"].astype(np.uint32))
                lib.geom(dst, m["V"][vm], F.astype(np.int64), U)
            continue
        kind = p.split("-", 1)[1]
        src = {"sheet": f"sheet-{N}.png", "face": f"face-{N}.png"}.get(kind) or f"v-{N}-s1-{kind[1:]}.png"
        dst = f"{TMP}/comfy/output/{p}_00001_.png"
        if kind == "cphoto":  # 照片的抠图用一个居中的椭圆代替
            im = Image.open(PHOTO).convert("RGB")
            y, x = np.mgrid[:im.height, :im.width]
            a = ((x / im.width - .5) ** 2 / .1 + (y / im.height - .5) ** 2 / .16 < 1) * 255 * (not STATE.get("empty"))
            im.putalpha(Image.fromarray(a.astype(np.uint8)))
            im.save(dst)
        else:
            shutil.copy(f"{DATA}/{src}", dst)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body=b"{}"):
        self.send_response(code); self.send_header("content-length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/photo": return self._send(200, open(PHOTO, "rb").read())
        if self.path == "/missing": return self._send(404)
        if self.path == "/system_stats":  # stuck：只清显存不管用，要彻底清空才腾得出来
            ok = FREED and (FREED[-1]["free_memory"] or not STATE["stuck"])
            return self._send(200, json.dumps({"devices": [{"vram_free": 30e9 if ok else 9e9, "torch_vram_free": 1e9}]}).encode())
        i = self.path.rsplit("/", 1)[-1]
        self._send(200, json.dumps({i: HIST[i]} if i in HIST else {}).encode())
    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/free": FREED.append(d)
        if self.path != "/prompt": return self._send(200)
        i = str(len(HIST))
        if STATE["oom"]:
            HIST[i] = {"status": {"status_str": "error", "messages": [["execution_error", {"node_type": "KSampler", "exception_type": "torch.OutOfMemoryError", "exception_message": "Allocation on device"}]]}}
        else:
            fake_run(d["prompt"]); HIST[i] = {"status": {"completed": True}}
        self._send(200, json.dumps({"prompt_id": i}).encode())
    def do_PUT(self):
        b = self.rfile.read(int(self.headers["content-length"]))
        if STATE["fail_put"]:  # 第一次上传故意失败，检查会不会重试
            STATE["fail_put"] -= 1; return self._send(503)
        UP[self.path] = (self.headers["content-type"], b); self._send(200)


srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_port}"
os.environ["COMFY_URL"] = URL
import handler, pipeline, service
from ipc import Client, serve, WorkerDied


class Alive:
    returncode = None
    def poll(self): return self.returncode


def worker(name, fn):
    d = f"{TMP}/ipc-{name}"; os.makedirs(d)
    threading.Thread(target=serve, args=(d, fn), daemon=True).start()
    return Client(name, d, Alive())


def rig(req):
    if STATE.get("rig_fail"): raise RuntimeError("no bones")
    shutil.copy(RIG, req["out"])


def blip(req):
    ASKED.append(bool(req.get("only_prepare")))
    assert all(os.path.isfile(f) for f in req["views"].values())
    if req.get("only_prepare"): return {}
    shutil.copy(f"{DATA}/B7-{N}.npz", req["out"])
    return {"raw_faces": 1}


class Svc:
    blip = worker("blip", blip)
    rig = worker("rig", rig)
    def wait_loaded(self): self.blip.wait_ready(10)
    def check(self): pass
    def dead(self): return []


handler.SVC = Svc()
service.memory = lambda: {}
J = pipeline.Job.__init__
pipeline.Job.__init__ = lambda self, *a: J(self, *a, root=TMP + "/comfy/jobs")
run = lambda **k: asyncio.run(handler.handler({"id": "t", "input": k}))
code = lambda r: json.loads(r["error"])["code"]
service.Service._warm()  # 和线上一样：上色用独立进程
base = dict(species="cat", photo_url=URL + "/photo", upload={"model": URL + "/up/m", "views": URL + "/up/v"})

t = time.time()
r = run(**base)
assert r.get("ok"), r
print("成品", {k: r[k] for k in ("faces", "mb", "rigged", "timings")}, "用时", round(time.time() - t, 1))
assert ASKED == [True, False], ASKED  # 先提前处理，再正式建模
assert FREED == [{"unload_models": True, "free_memory": False}], FREED
kind, glb = UP["/up/m"]
assert kind == "model/gltf-binary" and glb[:4] == b"glTF" and r["rigged"]
g = json.loads(glb[20:20 + int.from_bytes(glb[12:16], "little")])
assert g["skins"] and "JOINTS_0" in g["meshes"][0]["primitives"][0]["attributes"]
assert Image.open(io.BytesIO(UP["/up/v"][1])).size == (2048, 2048)
if len(sys.argv) > 5: open(sys.argv[5], "wb").write(glb)
left = [f for f in glob.glob(f"{TMP}/comfy/**/*", recursive=True) if os.path.isfile(f)]
assert not left, left

STATE["stuck"] = True
import comfy
comfy.free()
assert [f["free_memory"] for f in FREED[1:]] == [False, True], FREED
STATE["stuck"] = False

assert code(run(**{**base, "species": "fish"})) == "bad_input"
assert code(run(**{**base, "upload": {}})) == "bad_input"
assert code(run(**{**base, "photo_url": URL + "/missing"})) == "bad_photo"
assert code(run(species="cat", photo_b64=base64.b64encode(b"nope").decode(), inline=True)) == "bad_photo"
STATE["empty"] = True
assert code(run(**base)) == "no_pet"
STATE["empty"] = False; STATE["oom"] = True
r = run(**base)
assert code(r) == "busy_retry" and r["refresh_worker"], r
assert URL not in json.dumps(r)
STATE["oom"] = False
Svc.blip.proc.returncode = 1
try: Svc.blip.call("x", {}, 5); raise SystemExit("应该报错")
except WorkerDied: pass
import solo, numpy as np
bad = solo.IDLE.queue[0]; bad.p.kill(); bad.p.wait()  # 独立进程意外退出：这次照样算完，并补上新的
V, F = np.eye(3), np.array([[0, 1, 2]])
assert all(np.allclose(solo.submit("normals", V, F).result(), solo.normals(V, F)) for _ in range(12))
print("报错处理都对")
shutil.rmtree(TMP)
