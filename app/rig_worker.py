"""SkinTokens 常驻程序：给成品装骨骼。平时模型在内存里，用的时候才上显卡。

生成步骤和参数照它自带的 demo.py（--use_transfer，其余默认），去掉了网页和联网下载。
"""
import os, sys, time

T0 = time.time()
SKIN, IPC = os.environ["SKIN_DIR"], os.environ["IPC_DIR"]
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), SKIN]
os.chdir(SKIN)
from src.server import spec  # noqa: E402

spec.BPY_IPC_STARTUP_TIMEOUT = 150  # 冷启动时几个程序一起读盘，默认 30 秒可能不够
_blender = None


def blender():
    """Blender 在单独的进程里，出错后会自己退出，下次用之前重新打开。"""
    global _blender
    if _blender is None or not _blender.is_alive():
        _blender = spec.BpyClient.launch()
    return _blender


def main():
    # 程序按固定的相对路径找模型
    models = os.environ["MODELS_DIR"]
    for name, src in (("experiments", f"{models}/skin/experiments"), ("models/Qwen3-0.6B", f"{models}/skin/qwen3-0.6b")):
        if not os.path.lexists(name):
            os.makedirs(os.path.dirname(name) or ".", exist_ok=True)
            os.symlink(src, name)
    import torch
    from ipc import serve
    from src.data.dataset import DatasetConfig, RigDatasetModule
    from src.data.transform import Transform
    from src.tokenizer.parse import get_tokenizer

    model = spec.get_model("experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt", device="cpu")
    tokenizer = get_tokenizer(**model.tokenizer_config)
    transform = Transform.parse(**model.transform_config["predict_transform"])
    blender()

    def make(req):
        torch.manual_seed(42)
        blender()
        data = DatasetConfig.parse(shuffle=False, batch_size=1, num_workers=0, pin_memory=False, persistent_workers=False,
                                   datapath={"data_name": None, "loader": "bpy_server", "filepaths": {"articulation": [req["src"]]}}).split_by_cls()
        batch = next(iter(RigDatasetModule(predict_dataset_config=data, predict_transform=transform, tokenizer=tokenizer,
                                           process_fn=model._process_fn).predict_dataloader()["articulation"]))
        try:
            model.to("cuda")
            batch = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in batch.items() if k not in ("skeleton_tokens", "skeleton_mask")}
            batch["generate_kwargs"] = dict(max_length=2048, top_k=5, top_p=0.95, temperature=1.0, repetition_penalty=2.0,
                                            num_return_sequences=1, num_beams=10, do_sample=True)
            asset = model.predict_step(batch, skeleton_tokens=None, make_asset=True)["results"][0].asset
        finally:
            model.to("cpu")
            torch.cuda.empty_cache()
        done = spec.bpy_server_request("transfer", dict(source_asset=asset, target_path=asset.path, export_path=req["out"], group_per_vertex=4))
        if done != "ok" or not os.path.isfile(req["out"]) or os.path.getsize(req["out"]) == 0:
            raise RuntimeError(f"no rigged file was written: {done}")
        return {}

    print(f"RIG_READY {time.time() - T0:.1f}s", flush=True)
    serve(IPC, make)


if __name__ == "__main__":
    main()
