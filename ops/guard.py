"""ops/run.sh guard <起始余额> <上限美元> <名字=端点ID>…：每 20 秒看一次花费和状态，只在有变化或异常时输出；超支就把端点关到 0 台。"""
import json, os, subprocess, sys, time, urllib.request

start, cap, eps = float(sys.argv[1]), float(sys.argv[2]), dict(a.split("=") for a in sys.argv[3:])
op = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
H = {"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"], "User-Agent": "pet-3d/1"}
ctl = lambda *a: subprocess.run(["runpodctl", *a], capture_output=True, text=True, timeout=60)
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
last, since, told, step, bad = {}, {}, set(), 0.0, 0
while True:
    try:
        spent = start - json.loads(ctl("user").stdout)["clientBalance"]
        if spent >= cap:
            for n, e in eps.items():
                r = ctl("serverless", "update", e, "--workers-max", "0", "--workers-min", "0")
                say("超过上限，已关停", n, "成功" if r.returncode == 0 else "失败！" + r.stderr[:200])
            break
        if spent >= step + 0.1:
            step = spent
            say(f"已花 ${spent:.3f}")
        for n, e in eps.items():
            d = json.load(op(urllib.request.Request(f"https://api.runpod.ai/v2/{e}/health", headers=H), timeout=20))
            w, j = d["workers"], d["jobs"]
            s = "初始化" if w["initializing"] else "干活" if j["inProgress"] else "开着没活" if w["running"] else "没有显卡" if w["throttled"] and j["inQueue"] else "出错" if w["unhealthy"] else "停着"
            if j["inQueue"] and s != "干活":
                s += "+有任务排队"
            if s != last.get(n):
                say(n, s, f"花费 ${spent:.3f}", f"失败 {j['failed']}" if j["failed"] else ""); last[n], since[n] = s, time.time(); told.discard(n)
            t = time.time() - since[n]
            limit = {"干活": 330, "开着没活": 90, "初始化": 1500, "初始化+有任务排队": 1500, "停着": 1e9}.get(s, 150)
            if t > limit and n not in told:
                told.add(n); say(f"异常：{n} “{s}”已经 {t:.0f} 秒，花费 ${spent:.3f}")
        bad = 0
    except Exception as x:
        bad += 1
        if bad in (3, 15):
            say("看门狗连续查询失败", type(x).__name__)
    time.sleep(20)
