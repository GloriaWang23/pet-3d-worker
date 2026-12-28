"""ops/run.sh send <端点ID> <输出目录> <标签> <种类:照片>…
同时提交一只或多只，盯到结束。每 5 秒查一次，把排队、计费时间、每步用时和文件存下来。超过 LIMIT_S（默认 900 秒）就取消。"""
import base64, json, os, sys, time, urllib.request

ep, out, label, *pets = sys.argv[1:]
KEY = os.environ["RUNPOD_API_KEY"]
op = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
os.makedirs(out, exist_ok=True)


def api(path, data=None):
    for i in range(4):
        try:
            r = urllib.request.Request(f"https://api.runpod.ai/v2/{ep}/{path}", json.dumps(data).encode() if data is not None else None,
                                       {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "User-Agent": "pet-3d/1"})
            return json.load(op(r, timeout=60))
        except Exception as e:
            if data is not None or i == 3:  # 提交不重试，避免重复花钱
                raise SystemExit(f"{path.split('/')[0]} 请求失败：{type(e).__name__} {getattr(e, 'code', '')}")
            time.sleep(3)


jobs = {}
for p in pets:
    kind, _, path = p.partition(":")
    inp = {"task": "diagnostics"} if kind == "diagnostics" else {"species": kind, "inline": True, "photo_b64": base64.b64encode(open(path, "rb").read()).decode()}
    jobs[api("run", {"input": inp})["id"]] = (kind, os.path.basename(path).split("-")[0].split(".")[0] or kind)
t0, last, rows = time.time(), None, []
while jobs:
    if time.time() - t0 > float(os.environ.get("LIMIT_S", 900)):
        for j in jobs:
            api(f"cancel/{j}", {})
        print("超时，已取消", list(jobs)); break
    h = api("health")
    state = f"worker {({k: v for k, v in h['workers'].items() if v})} 任务 {({k: v for k, v in h['jobs'].items() if v and k in ('inProgress', 'inQueue')})}"
    if state != last:
        print(f"[{time.time() - t0:5.0f}s] {state}", flush=True); last = state
    for j in list(jobs):
        r = api(f"status/{j}")
        if r["status"] in ("IN_QUEUE", "IN_PROGRESS"):
            continue
        kind, name = jobs.pop(j)
        o = r.get("output") or {}
        for k, ext in (("model_b64", "glb"), ("views_b64", "webp")):
            if isinstance(o, dict) and o.get(k):
                open(f"{out}/{label}-{name}.{ext}", "wb").write(base64.b64decode(o.pop(k)))
        row = dict(label=label, pet=name, status=r["status"], wall=round(time.time() - t0), queue_s=round(r.get("delayTime", 0) / 1000, 1), run_s=round(r.get("executionTime", 0) / 1000, 1),
                   worker=r.get("workerId"), output=o, error=r.get("error"))
        rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
    time.sleep(5)
with open(f"{out}/runs.jsonl", "a") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
