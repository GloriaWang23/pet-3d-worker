"""ComfyUI 工作流：抠图、画图、重建外壳、贴图展开。参数和测试时一致。"""
import glob, itertools, json, os, time, urllib.error, urllib.request, uuid

import lib

URL = os.environ.get("COMFY_URL", "http://127.0.0.1:18188")
ROOT = os.environ.get("COMFY_ROOT", "/opt/ComfyUI")
IN, OUT = f"{ROOT}/input", f"{ROOT}/output"
LEAN = ("--disable-auto-launch", "--front-end-root", "/app/noweb", "--disable-partner-nodes", "--disable-all-custom-nodes", "--disable-assets",  # 只当后台用：不带网页、付费节点和插件
        "--cache-lru", "100")  # 默认会在每次换工作流时扔掉画图模型；改成留最近 100 个节点的结果（一只约 60 个）
SEED = 42
VIEWS = ("front", "left", "back", "right")
TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"  # 官方 8 步时间表
_n = itertools.count(1)
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def http(path, data=None, timeout=30):
    req = urllib.request.Request(URL + path, json.dumps(data).encode() if data is not None else None, {"content-type": "application/json"})
    try:
        with _open(req, timeout=timeout) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError("ComfyUI rejected the workflow: " + e.read().decode(errors="replace")[:1500])
    return json.loads(body) if body else None


def up():
    try:
        http("/system_stats", timeout=2)
        return True
    except Exception:
        return False


FREE_GB = 24  # 建模前显卡至少要空出这么多


def vram_free():
    d = http("/system_stats")["devices"][0]
    return (d["vram_free"] - d["torch_vram_free"]) / 1e9


def free():
    """建模前让画图模型离开显卡，权重留在内存里（见 scripts/patch_comfy.py）。腾不够就彻底清空。"""
    for full in (False, True):
        http("/free", {"unload_models": True, "free_memory": full})
        end = time.time() + (3 if full else 1.5)
        while time.time() < end:
            time.sleep(0.05)
            got = vram_free()
            if got >= FREE_GB:
                print(f"vram free {got:.1f} GB{' after full unload' if full else ''}", flush=True)
                return
    print(f"vram free only {got:.1f} GB", flush=True)


def run(graph, limit=300):
    pid = http("/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})["prompt_id"]
    end = time.time() + limit
    while time.time() < end:
        h = (http("/history/" + pid) or {}).get(pid)
        if h and h["status"].get("completed"):
            return
        if h and h["status"].get("status_str") == "error":
            errs = [m[1] for m in h["status"]["messages"] if m[0] == "execution_error"]
            e = errs[0] if errs else {}
            raise RuntimeError(f"ComfyUI {e.get('node_type')}: {e.get('exception_type')}: {str(e.get('exception_message'))[:500]}")
        time.sleep(0.1)
    http("/interrupt", {})
    raise TimeoutError(f"ComfyUI step took more than {limit}s")


def output(prefix):
    """这次任务写出的文件。前缀每次都不同，不会拿到别的任务的结果。"""
    fs = glob.glob(f"{OUT}/{prefix}_*")
    if not fs:
        raise RuntimeError(f"ComfyUI wrote no file for {prefix.split('/')[-1].split('-', 1)[-1]}")
    return max(fs, key=os.path.getmtime)


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def cut_graph(images):
    """images：{名字: 输入文件}。每张抠图后存成 {前缀}。"""
    g = {"bg": node("LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors")}
    for prefix, file in images.items():
        p = prefix.rsplit("-", 1)[-1]
        g[p + "0"] = node("LoadImage", image=file)
        g[p + "1"] = node("RemoveBackground", image=[p + "0", 0], bg_removal_model=["bg", 0], resolution=1024)
        g[p + "2"] = node("InvertMask", mask=[p + "1", 0])
        g[p + "3"] = node("JoinImageWithAlpha", image=[p + "0", 0], alpha=[p + "2", 0])
        g[p + "4"] = node("SaveImage", images=[p + "3", 0], filename_prefix=prefix)
    return g


def draw_graph(images, prompt, res, prefix, seed=SEED):
    """Qwen-Image-2.1 Turbo，8 步，按参考图画一张新图。"""
    g = {
        "1": node("UNETLoader", unet_name="qwen_image_2.1_turbo_int8_convrot.safetensors", weight_dtype="default"),
        "2": node("CLIPLoader", clip_name="qwen3vl_8b_int8_convrot.safetensors", type="qwen_image", device="default"),
        "3": node("VAELoader", vae_name="qwen_image_2.1_vae_bf16.safetensors"),
        "5": node("QwenImage21Cache", model=["1", 0], device="auto", dtype="default"),
    }
    enc = node("TextEncodeQwenImage21", clip=["2", 0], vae=["3", 0], prompt=prompt, negative_prompt="", resolution=1024)
    for i, file in enumerate(images):
        g[f"2{i}"] = node("LoadImage", image=file)
        enc["inputs"][f"images.image_{i + 1}"] = [f"2{i}", 0]
    g["6"] = enc
    latent = ["6", 2]
    if res != 1024:
        g["7"] = node("EmptyLatentImage", width=res, height=res, batch_size=1)
        latent = ["7", 0]
    g.update({
        "8": node("ManualSigmas", sigmas=TURBO_SIGMAS),
        "9": node("KSamplerSelect", sampler_name="euler"),
        "10": node("RandomNoise", noise_seed=seed),
        "11": node("CFGGuider", model=["5", 0], positive=["6", 0], negative=["6", 1], cfg=1),
        "12": node("SamplerCustomAdvanced", noise=["10", 0], guider=["11", 0], sampler=["9", 0], sigmas=["8", 0], latent_image=latent),
        "13": node("VAEDecode", samples=["12", 0], vae=["3", 0]),
        "60": node("SaveImage", images=["13", 0], filename_prefix=prefix),
    })
    return g


def _load3d(file):
    return {"l1": node("Load3DAdvanced", model_file=file, viewport_state="", width=1024, height=1024), "l2": node("Get3DComponents", model_3d=["l1", 0])}


def shell_graph(file, prefix):
    """重建外壳：封洞、去碎片、平滑，40 万面。"""
    return {
        **_load3d(file),
        "rr": node("RemeshMesh", mesh=["l2", 0], resolution=768, sign_mode="solid", **{"sign_mode.fill": 20, "sign_mode.qef": False}, band=2.5, project_back=0, fix_poles=False, smooth_iters=4, drop_small_components=0.01, precluster_max_verts=20000000),
        "rd": node("DecimateMesh", mesh=["rr", 0], target_face_count=400000, placement_mode="midpoint"),
        "rs": node("MeshSmoothNormals", mesh=["rd", 0], crease_angle=180),
        "zz": node("SaveGLB", mesh=["rs", 0], filename_prefix=prefix),
    }


def unwrap(V, F, res=2048):
    """贴图展开（显卡）。交给上色程序调用。"""
    key = f"3d/u{uuid.uuid4().hex[:8]}x{next(_n)}"
    lib.geom(f"{IN}/{key}.glb", V, F)
    try:
        run({
            **_load3d(f"{key}.glb"),
            "u": node("UnwrapMesh", mesh=["l2", 0], segmenter="pec", resolution=res, padding=3, weld_distance=0),
            "zz": node("SaveGLB", mesh=["u", 0], filename_prefix=key),
        })
        out = output(key)
        m = lib.load(out)
        os.remove(out)
    finally:
        os.remove(f"{IN}/{key}.glb")
    return m["V"], m["F"], m["U"]
