"""主程序和建模、骨骼两个常驻程序之间的通信：写一个请求文件，等一个结果文件。只用标准库，三套环境共用。"""
import json, os, time, traceback


class WorkerDied(RuntimeError):
    """常驻程序退出、没响应或启动失败，需要换新 worker。"""


class WorkerError(RuntimeError):
    """这一次任务失败，常驻程序还活着。"""


def _write(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def serve(folder, fn, poll=0.03):
    """常驻程序一侧：先写 ready，再一个个处理请求。"""
    _write(f"{folder}/ready", {"pid": os.getpid()})
    while True:
        for name in sorted(n for n in os.listdir(folder) if n.endswith(".req")):
            path, key = f"{folder}/{name}", name[:-4]
            with open(path) as f:
                req = json.load(f)
            os.remove(path)
            t = time.time()
            try:
                out = {"ok": True, "result": fn(req)}
            except Exception as e:
                traceback.print_exc()
                out = {"ok": False, "error": f"{type(e).__name__}: {e}"[:800]}
            _write(f"{folder}/{key}.done", {**out, "seconds": round(time.time() - t, 2)})
        time.sleep(poll)


class Client:
    def __init__(self, name, folder, proc):
        self.name, self.folder, self.proc = name, folder, proc

    def _wait(self, path, limit, what):
        end = time.time() + limit
        while not os.path.exists(path):
            if self.proc.poll() is not None:
                raise WorkerDied(f"{self.name} exited with code {self.proc.returncode} ({what})")
            if time.time() > end:
                raise WorkerDied(f"{self.name} did not answer within {limit}s ({what})")
            time.sleep(0.03)

    def wait_ready(self, limit):
        self._wait(f"{self.folder}/ready", limit, "loading")

    def call(self, key, req, limit):
        _write(f"{self.folder}/{key}.req", req)
        done = f"{self.folder}/{key}.done"
        self._wait(done, limit, "running")
        with open(done) as f:
            out = json.load(f)
        os.remove(done)
        if not out["ok"]:
            raise WorkerError(f"{self.name}: {out['error']}")
        return out["result"]
