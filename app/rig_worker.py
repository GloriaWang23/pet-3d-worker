"""SkinTokens 常驻程序：给成品装骨骼。平时模型在内存里，用的时候才上显卡。"""
import os, sys, time
from pathlib import Path

T0 = time.time()
SKIN, MODELS, IPC = os.environ["SKIN_DIR"], os.environ["MODELS_DIR"], os.environ["IPC_DIR"]
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), SKIN]
os.chdir(SKIN)
from ipc import serve  # noqa: E402

# 程序按固定的相对路径找模型
for name, src in (("experiments", f"{MODELS}/skin/experiments"), ("models/Qwen3-0.6B", f"{MODELS}/skin/qwen3-0.6b")):
    if not os.path.lexists(name):
        os.makedirs(os.path.dirname(name) or ".", exist_ok=True)
        os.symlink(src, name)

import torch  # noqa: E402
import demo  # noqa: E402

CKPT = demo.MODEL_CKPTS[0]
demo.start_bpy_server()
demo.model = demo.get_model(CKPT, hf_path=None, device="cpu")
demo.tokenizer = demo.get_tokenizer(**demo.model.tokenizer_config)
demo.transform = demo.Transform.parse(**demo.model.transform_config["predict_transform"])
demo.CURRENT_MODEL_CKPT, demo.CURRENT_HF_PATH = CKPT, None
demo.wait_for_bpy_server(timeout=180)


def make(req):
    torch.manual_seed(42)
    out = Path(req["out"])
    try:
        demo.model.to("cuda")
        demo.run_rig([Path(req["src"])], 5, 0.95, 1.0, 2.0, 10, False, True, False, [out], CKPT, None)
    finally:
        demo.model.to("cpu")
        torch.cuda.empty_cache()
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError("no rigged file was written")
    return {}


print(f"RIG_READY {time.time() - T0:.1f}s", flush=True)
serve(IPC, make)
