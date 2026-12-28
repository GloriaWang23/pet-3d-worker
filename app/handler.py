"""Runpod 任务入口。请求和返回格式见 README。"""
import asyncio, base64, json, os, sys, time, traceback, urllib.error, urllib.request

APP = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [APP, f"{APP}/color"]
IMAGE = os.environ.get("IMAGE_TAG", "dev")
print(f"image={IMAGE}", flush=True)

import prompts  # noqa: E402
import service  # noqa: E402
from ipc import WorkerDied  # noqa: E402
from pipeline import Job, JobError  # noqa: E402

MAX_PHOTO = 30 * 1024 * 1024
TYPES = {"model": ("pet.glb", "model/gltf-binary"), "views": ("views.webp", "image/webp")}
SVC = None
DONE = 0


def _http(what, req, attempts, timeout, read=None):
    """网络操作统一重试。链接带签名，报错和日志里都不出现链接。"""
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read(read) if read else r.read()
        except urllib.error.HTTPError as e:
            err, final = f"HTTP {e.code}", 400 <= e.code < 500 and e.code not in (408, 429)
        except Exception as e:
            err, final = type(e).__name__, False
        if final or i == attempts - 1:
            raise RuntimeError(f"{what} failed: {err}")
        print(f"{what} failed ({err}), retrying", flush=True)
        time.sleep(2 ** i)


def _url(value, name):
    if not isinstance(value, str) or not value.startswith(("https://", "http://")):
        raise JobError("bad_input", f"{name} must be an http(s) URL")
    return value


def parse(inp):
    if not isinstance(inp, dict):
        raise JobError("bad_input", "input must be an object")
    if inp.get("species") not in prompts.SPECIES:
        raise JobError("bad_input", f"species must be one of {', '.join(prompts.SPECIES)}")
    if bool(inp.get("photo_url")) == bool(inp.get("photo_b64")):
        raise JobError("bad_input", "give exactly one of photo_url or photo_b64")
    if inp.get("photo_url"):
        _url(inp["photo_url"], "photo_url")
    up = inp.get("upload") or {}
    if not isinstance(up, dict) or set(up) - set(TYPES):
        raise JobError("bad_input", f"upload may only contain {', '.join(TYPES)}")
    for k, v in up.items():
        _url(v, f"upload.{k}")
    if "model" not in up and not inp.get("inline"):
        raise JobError("bad_input", "upload.model is required (or inline=true for tests)")
    return up


def photo(inp):
    try:
        if inp.get("photo_b64"):
            data = base64.b64decode(inp["photo_b64"], validate=True)
        else:
            data = _http("photo download", urllib.request.Request(inp["photo_url"], headers={"User-Agent": "pet-3d/1"}), 3, 30, MAX_PHOTO + 1)
    except Exception as e:
        raise JobError("bad_photo", str(e)[:200])
    if len(data) > MAX_PHOTO:
        raise JobError("bad_photo", "photo is larger than 30 MB")
    return data


def deliver(job, up, inline):
    out = {}
    for k, (name, kind) in TYPES.items():
        if k not in up and not inline:
            continue
        with open(job.path(name), "rb") as f:
            data = f.read()
        if k in up:
            _http(f"{k} upload", urllib.request.Request(up[k], data, {"Content-Type": kind, "User-Agent": "pet-3d/1"}, method="PUT"), 4, 60)
        else:
            out[k + "_b64"] = base64.b64encode(data).decode()
    return out


def diagnostics():
    """只给部署测试用：机器情况，以及 BLIP-3D 的调优结果（存进镜像后，新机器就不用再调一遍）。"""
    path = os.environ.get("FLEX_GEMM_AUTOTUNE_CACHE_PATH", "")
    tune = json.load(open(path)) if os.path.isfile(path) else None
    return dict(ok=True, image=IMAGE, gpu=service.gpu(), memory=service.memory(), cpu=service.cpu(), uptime=round(time.time() - service.T0), jobs_done=DONE, dead=SVC.dead(), autotune=tune)


def fail(code, message, timings, refresh):
    print(f"job failed [{code}] {message}", flush=True)
    out = {"error": json.dumps({"code": code, "message": message[:500], "image": IMAGE, "timings": timings})}
    if refresh:
        out["refresh_worker"] = True
    return out


def work(event):
    """做一只宠物，从头到尾 1 分钟左右，全程占着这个线程。"""
    global DONE
    t0, job, timings = time.time(), None, {}
    try:
        inp = event.get("input")
        if isinstance(inp, dict) and inp.get("task") == "diagnostics":
            return diagnostics()
        up = parse(inp)
        SVC.check()
        data = photo(inp)
        timings["download"] = round(time.time() - t0, 2)
        job = Job(data, inp["species"], SVC.blip, SVC.rig)
        job.before_shape = SVC.wait_loaded
        info = job.run()
        t = time.time()
        files = deliver(job, up, inp.get("inline"))
        timings.update(job.timings, upload=round(time.time() - t, 2), total=round(time.time() - t0, 2))
        DONE += 1
        print(f"job done {json.dumps(timings)}", flush=True)
        return dict(ok=True, image=IMAGE, uptime=round(t0 - service.T0), job_number=DONE, timings=timings, memory=service.memory(), cpu=service.cpu(), **info, **files)
    except JobError as e:
        return fail(e.code, str(e), timings | (job.timings if job else {}), False)
    except Exception as e:
        traceback.print_exc()
        msg = f"{type(e).__name__}: {e}"
        # 常驻程序死了、超时、显存不够：换一台干净的 worker，网站可以重试
        broken = isinstance(e, (WorkerDied, TimeoutError)) or any(s in msg.lower() for s in ("out of memory", "outofmemory", "allocation on device")) or bool(SVC.dead())
        return fail("busy_retry" if broken else "internal", msg, timings | (job.timings if job else {}), broken)
    finally:
        if job:
            job.clean()


ONE = asyncio.Lock()


async def handler(event):
    """活放到另一个线程里干，主线程留给 Runpod 组件收发。

    组件做完一只就马上领下一只，同时在后台把上一只的结果发出去。如果在主线程里干活，结果会一直卡到下一只做完，
    超过时限后还会被当成丢失、整只重跑。"""
    async with ONE:  # 显卡一次只做一只
        return await asyncio.to_thread(work, event)


if __name__ == "__main__":
    import runpod
    SVC = service.Service()
    SVC.wait()
    service.log("taking jobs")
    runpod.serverless.start({"handler": handler})
