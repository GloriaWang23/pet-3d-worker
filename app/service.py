"""启动并看管三个常驻程序：ComfyUI、BLIP-3D、骨骼。"""
import json, os, subprocess, threading, time

import comfy
import lib
import solo
from ipc import Client, WorkerDied

APP = os.path.dirname(os.path.abspath(__file__))
WORK = "/work"
T0 = time.time()
MIN_VRAM_MB = 31000


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def find_models():
    """Runpod 提前缓存好的模型目录。这里从不联网下载：启动后下载是要计费的。"""
    local = os.environ.get("MODELS_DIR")
    if local:
        return local
    repo, sha = os.environ["MODEL_REPO"], os.environ["MODEL_SHA"]
    d = f"/runpod-volume/huggingface-cache/hub/models--{repo.replace('/', '--')}/snapshots/{sha}"
    for _ in range(60):
        if not missing(d):
            return d
        time.sleep(2)
    raise RuntimeError(f"model cache incomplete at {d}: {missing(d)[:3]}")


def missing(root):
    with open(f"{APP}/models.json") as f:
        want = json.load(f)
    return [m["path"] for m in want if not os.path.isfile(f"{root}/{m['path']}") or os.path.getsize(f"{root}/{m['path']}") != m["size"]]


def gpu():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"], text=True, timeout=20)
    name, total, used, driver = [x.strip() for x in out.splitlines()[0].split(",")]
    return dict(name=name, total_mb=int(total), used_mb=int(used), driver=driver)


def memory():
    """容器真正能用的内存（不是整台机器的）。"""
    def read(p):
        try:
            return int(open(p).read())
        except (OSError, ValueError):
            return None
    limit = read("/sys/fs/cgroup/memory.max") or read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    used = read("/sys/fs/cgroup/memory.current") or read("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    peak = read("/sys/fs/cgroup/memory.peak") or read("/sys/fs/cgroup/memory/memory.max_usage_in_bytes")
    gb = lambda v: round(v / 1e9, 1) if v and v < 1 << 60 else None
    anon = None
    try:  # 真正占着的部分；其余是读文件的缓存，内存紧张时系统会自动收回
        anon = int(next(x.split()[1] for x in open("/sys/fs/cgroup/memory.stat") if x.startswith("anon ")))
    except (OSError, StopIteration, ValueError):
        pass
    return dict(limit_gb=gb(limit), used_gb=gb(used), peak_gb=gb(peak), held_gb=gb(anon))


def cpu():
    """容器真正分到几个 CPU（机器显示的核数常常大得多），以及因为用超被系统暂停的累计秒数。"""
    def read(p):
        try:
            return open(p).read().split()
        except OSError:
            return []
    def stat(p, key, unit):
        w = read(p)
        return round(int(w[w.index(key) + 1]) / unit, 1) if key in w else None
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    quota, period = (read("/sys/fs/cgroup/cpu.max") or read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") + read("/sys/fs/cgroup/cpu/cpu.cfs_period_us") or ["max", "1"])[:2]
    if quota not in ("max", "-1"):
        n = min(n, round(int(quota) / int(period), 1))
    if os.environ.get("RUNPOD_CPU_COUNT", "").isdigit():
        n = min(n, int(os.environ["RUNPOD_CPU_COUNT"]))
    paused = stat("/sys/fs/cgroup/cpu.stat", "throttled_usec", 1e6)
    return dict(cpus=n, paused_s=stat("/sys/fs/cgroup/cpu/cpu.stat", "throttled_time", 1e9) if paused is None else paused)


class Service:
    def __init__(self):
        self.models = find_models()
        log(f"models at {self.models}")
        g = gpu()
        log(f"gpu {g} memory {memory()} cpu {cpu()}")
        if g["total_mb"] < MIN_VRAM_MB:
            raise RuntimeError(f"needs a 32 GB GPU, got {g}")
        for sub in ("diffusion_models", "text_encoders", "vae", "background_removal"):
            os.makedirs(f"{comfy.ROOT}/models/{sub}", exist_ok=True)
            for f in os.listdir(f"{self.models}/comfy/{sub}"):
                link = f"{comfy.ROOT}/models/{sub}/{f}"
                if not os.path.lexists(link):
                    os.symlink(f"{self.models}/comfy/{sub}/{f}", link)
        lib.WORKERS = max(1, min(12, int(cpu()["cpus"])))
        port = comfy.URL.rsplit(":", 1)[1]
        self.comfy = self._spawn("comfy", ["/opt/ea/bin/python", "main.py", "--listen", "127.0.0.1", "--port", port, *comfy.LEAN], comfy.ROOT)
        self.blip = self._worker("blip", "/opt/eb/bin/python")
        self.rig = self._worker("rig", "/opt/ec/bin/python")
        threading.Thread(target=self._warm, daemon=True).start()

    def _spawn(self, name, cmd, cwd, **env):
        p = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, "MODELS_DIR": self.models, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", **env}, stdin=subprocess.DEVNULL)
        log(f"started {name} pid={p.pid}")
        return p

    def _worker(self, name, python):
        folder = f"{WORK}/ipc/{name}"
        os.makedirs(folder, exist_ok=True)
        for f in os.listdir(folder):
            os.remove(f"{folder}/{f}")
        return Client(name, folder, self._spawn(name, [python, "-u", f"{APP}/{name}_worker.py"], APP, IPC_DIR=folder))

    @staticmethod
    def _warm():
        """上色要用的编译结果和独立进程先备好，不占第一单的时间。"""
        lib.warm()
        solo.start(max(1, min(9, int(cpu()["cpus"]) // 2)))

    def wait(self, limit=600):
        """ComfyUI 好了就可以接任务画图；BLIP-3D 继续在后台加载，用到时再等。"""
        end = time.time() + limit
        while not comfy.up():
            if self.comfy.poll() is not None or time.time() > end:
                raise RuntimeError("ComfyUI did not start")
            time.sleep(0.2)
        log("comfy ready")
        if os.environ.get("BLIP_LOAD", "cpu") != "cpu":
            self.blip.wait_ready(limit)
            log("blip ready")

    def wait_loaded(self):
        self.blip.wait_ready(300)

    def dead(self):
        return [n for n, p in (("comfy", self.comfy), ("blip", self.blip.proc), ("rig", self.rig.proc)) if p.poll() is not None]

    def check(self):
        bad = [n for n in self.dead() if n != "rig"]
        if bad:
            raise WorkerDied(f"not running: {', '.join(bad)}")
