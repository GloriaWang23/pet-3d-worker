"""构建镜像时跑（没有显卡）：用正式的启动参数打开 ComfyUI，确认我们用到的节点都在；真的展开一次贴图，把编译结果存进镜像。"""
import glob, os, re, subprocess, sys, time

sys.path[:0] = ["/app", "/app/color"]
import comfy
import numpy as np

need = set(re.findall(r'node\("(\w+)"', open("/app/comfy.py").read()))
p = subprocess.Popen([sys.executable, "main.py", "--cpu", "--listen", "127.0.0.1", "--port", "18188", *comfy.LEAN], cwd=comfy.ROOT)
try:
    for _ in range(240):
        if p.poll() is not None:
            sys.exit("ComfyUI exited during start-up")
        if comfy.up():
            break
        time.sleep(0.5)
    have = set(comfy.http("/object_info", timeout=60))
    if need - have:
        sys.exit(f"missing nodes: {sorted(need - have)}")
    a, b = np.meshgrid(np.linspace(0, np.pi, 60), np.linspace(0, 2 * np.pi, 120, endpoint=False), indexing="ij")
    r = 1 + 0.2 * np.sin(5 * b)
    V = np.stack([np.sin(a) * np.cos(b) * r, np.cos(a), np.sin(a) * np.sin(b)], -1).reshape(-1, 3)
    i, j = [x.ravel() for x in np.mgrid[:59, :120]]
    k, up = (j + 1) % 120, i + 1
    F = np.concatenate([np.stack([i * 120 + j, up * 120 + j, i * 120 + k], 1), np.stack([i * 120 + k, up * 120 + j, up * 120 + k], 1)])
    os.makedirs(f"{comfy.IN}/3d", exist_ok=True)
    t = []
    for _ in range(2):
        t0 = time.time()
        comfy.unwrap(V, F)
        t.append(round(time.time() - t0, 1))
    saved = glob.glob(f"{comfy.ROOT}/comfy_extras/mesh3d/uv_unwrap/__pycache__/pack.*.nbi")
    if len(saved) != 3:
        sys.exit(f"compiled unwrap code was not saved: {saved}")
    print(f"ComfyUI ok, {len(need)} nodes used, all present; unwrap {t[0]}s then {t[1]}s")
finally:
    p.kill()
