"""连续来单时，每只的结果必须做完就送到，不能等下一只做完。用真的 Runpod 组件和真的入口，只把"做一只"换成 5 秒的假活。

用法：python tests/test_delivery.py（环境里要有 runpod、aiohttp、numpy、opencv 等 handler.py 要用的库）
"""
import asyncio, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(os.path.dirname(HERE), "app")
WORK_S, N = 5, 3

if len(sys.argv) > 1 and sys.argv[1] == "worker":
    sys.path[:0] = [APP]
    import types
    for name in ("service", "pipeline"):  # 这两个要显卡环境，本测试用不到
        sys.modules[name] = types.ModuleType(name)
    sys.modules["pipeline"].Job, sys.modules["pipeline"].JobError = object, type("JobError", (Exception,), {})
    import handler
    busy = []

    def fake(event):
        assert not busy, "two pets at the same time"
        busy.append(1)
        time.sleep(WORK_S)  # 和真的一样占着不放
        busy.clear()
        return {"n": event["input"]["n"], "blob": "x" * 3_900_000}

    handler.work = fake
    import runpod
    sys.argv = sys.argv[:1]
    runpod.serverless.start({"handler": handler.handler})
    sys.exit()

from aiohttp import web

jobs, got, T = [{"id": f"job{i}", "input": {"n": i}} for i in range(1, N + 1)], {}, {}


async def take(r):
    if jobs:
        j = jobs.pop(0)
        T[j["id"]] = time.time()
        return web.json_response(j)
    await asyncio.sleep(1)
    return web.Response(status=204)


async def done(r):
    while await r.content.read(65536):
        await asyncio.sleep(.02)  # 上传限速，模拟真实网络
    got[r.match_info["id"].split("&")[0]] = time.time()
    return web.Response(text="ok")


async def main():
    app = web.Application(client_max_size=1 << 30)
    app.router.add_get("/take", take)
    app.router.add_get("/ping", lambda r: web.Response(text="ok"))
    app.router.add_post("/done/{id}", done)
    run = web.AppRunner(app)
    await run.setup()
    site = web.TCPSite(run, "127.0.0.1", 0)
    await site.start()
    u = f"http://127.0.0.1:{run.addresses[0][1]}"
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    env.update(RUNPOD_WEBHOOK_GET_JOB=u + "/take?w=1", RUNPOD_WEBHOOK_POST_OUTPUT=u + "/done/$ID", RUNPOD_WEBHOOK_PING=u + "/ping?w=1", RUNPOD_AI_API_KEY="test", RUNPOD_POD_ID="test")
    log = tempfile.TemporaryFile("w+")
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "worker"], env=env, stdout=log, stderr=subprocess.STDOUT)
    end = time.time() + WORK_S * N + 25
    while len(got) < N and time.time() < end and p.poll() is None:
        await asyncio.sleep(.1)
    died = p.poll()
    p.kill()
    waits = {k: round(got[k] - T[k], 1) if k in got else None for k in sorted(T)}
    print("从接到任务到结果送达（秒）:", waits)
    if died is not None or not got:
        log.seek(0)
        print(log.read()[-2500:])
    ok = len(got) == N and all(w and w < WORK_S * 1.9 for w in waits.values())
    print("通过" if ok else "没通过：有结果被下一只拖住或没送到")
    sys.exit(not ok)


asyncio.run(main())
