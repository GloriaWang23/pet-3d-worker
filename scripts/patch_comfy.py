"""构建镜像时改 ComfyUI 一处：只收到 unload_models 时，把显存腾出来，但内存里的权重留着，下次直接用。

原来的做法会连内存里的一起丢，下一张图又要从文件重新搬 16 GB。同时带 free_memory 时仍是原来的彻底清空。
"""
import sys

path = f"{sys.argv[1]}/main.py"
old = '''            if flags.get("unload_models", free_memory):
                comfy.model_management.unload_all_models()
'''
new = '''            if flags.get("unload_models", free_memory):
                try:
                    if free_memory:
                        raise RuntimeError("full unload requested")
                    keep = [m for m in comfy.model_management.current_loaded_models if m.model is not None and m.model.is_dynamic()]
                    for m in keep:
                        m.model.partially_unload(None, 1e32)
                    for d in comfy.model_management.get_all_torch_devices():
                        comfy.model_management.free_memory(1e30, d, keep_loaded=keep)
                except Exception as ex:
                    logging.info(f"unloading all models: {ex}")
                    comfy.model_management.unload_all_models()
'''
s = open(path).read()
if s.count(old) != 1:
    sys.exit("ComfyUI main.py changed, patch does not apply")
open(path, "w").write(s.replace(old, new))
print("ComfyUI patched")
