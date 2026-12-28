"""构建镜像时跑（没有显卡）：用正式的启动参数打开 ComfyUI，确认我们用到的节点都在。"""
import json, re, subprocess, sys, time, urllib.request

sys.path[:0] = ["/app", "/app/color"]
import comfy

need = set(re.findall(r'node\("(\w+)"', open("/app/comfy.py").read()))
p = subprocess.Popen([sys.executable, "main.py", "--cpu", "--listen", "127.0.0.1", "--port", "18188", *comfy.LEAN], cwd=comfy.ROOT)
try:
    for _ in range(240):
        if p.poll() is not None:
            sys.exit("ComfyUI exited during start-up")
        if comfy.up():
            break
        time.sleep(0.5)
    have = set(json.load(urllib.request.urlopen(comfy.URL + "/object_info", timeout=60)))
    if need - have:
        sys.exit(f"missing nodes: {sorted(need - have)}")
    print(f"ComfyUI ok, {len(need)} nodes used, all present")
finally:
    p.kill()
