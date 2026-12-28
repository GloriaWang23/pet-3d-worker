"""构建镜像时跑（没有显卡）：打开骨骼程序的 Blender 进程，让它真的读一个 GLB。"""
import os, sys

os.environ.setdefault("IPC_DIR", "/tmp/none")
sys.path.insert(0, "/app")
import rig_worker, torch, trimesh  # noqa: E401
from src.data.dataset import DatasetConfig, RigDatasetModule  # noqa: F401
from src.data.transform import Transform  # noqa: F401
from src.tokenizer.parse import get_tokenizer  # noqa: F401
import flash_attn  # noqa: F401

trimesh.creation.icosphere(3).export("/tmp/ball.glb")
c = rig_worker.blender()
a = c.request("load", "/tmp/ball.glb")
c.shutdown()
os.remove("/tmp/ball.glb")
print("ec", torch.__version__, "blender ok, vertices", len(a.vertices))
