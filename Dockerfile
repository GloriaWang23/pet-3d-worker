# 3D 宠物生成 worker：画图和上色（ea）、建模（eb）、骨骼（ec）三套互相隔离的 Python 环境。模型不在镜像里。
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_INDEX_STRATEGY=unsafe-best-match UV_HTTP_TIMEOUT=120 UV_LINK_MODE=hardlink
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends ca-certificates curl git python3.12 python3.12-venv python3.12-dev build-essential \
      libgl1 libegl1 libglib2.0-0t64 libgomp1 libxrender1 libxi6 libxkbcommon0 libsm6 libxext6 libxxf86vm1 libxfixes3 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
COPY locks /build/locks

# 画图、外壳、上色、任务入口
RUN uv venv -q --python /usr/bin/python3.12 /opt/ea \
 && uv pip install -q -p /opt/ea --no-cache --index https://download.pytorch.org/whl/cu132 -r /build/locks/a.txt \
 && git clone -q --depth 1 -b v0.50.0 https://github.com/Comfy-Org/ComfyUI /opt/ComfyUI && cd /opt/ComfyUI && rm -rf .git .github tests tests-unit blueprints

# 建模和骨骼放在同一层装：两边相同的 CUDA 库只占一份空间
ARG BLIP_REV=fb80153f757c7e39546b278db789f4a27092e913
ARG SKIN_REV=1f4445ba2afc15adec83eb4108f893066dc2f61b
RUN set -e; export UV_CACHE_DIR=/opt/uvcache; FA=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3; mkdir -p /build/wb /build/wc; \
    uv venv -q --python /usr/bin/python3.12 /opt/eb; uv venv -q --python /usr/bin/python3.12 /opt/ec; \
    uv pip install -q -p /opt/eb --index https://download.pytorch.org/whl/cu128 -r /build/locks/b.txt; \
    uv pip install -q -p /opt/ec --index https://download.pytorch.org/whl/cu128 -r /build/locks/c.txt; \
    for w in cumesh-0.0.1 flex_gemm-1.0.0 nvdiffrast-0.4.0 o_voxel-0.0.1; do f=$w-cp312-cp312-linux_x86_64.whl; curl -fsSL --retry 4 -o /build/wb/$f https://huggingface.co/spaces/weikaih/BLIP-3D/resolve/$BLIP_REV/wheels/$f; done; \
    f=flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl; curl -fsSL --retry 4 -o /build/wb/$f $FA/$f; \
    f=flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl; curl -fsSL --retry 4 -o /build/wc/$f $FA/$f; \
    f=bpy-4.5.4rc0-cp312-cp312-manylinux_2_39_x86_64.whl; curl -fsSL --retry 4 -o /build/wc/$f https://huggingface.co/spaces/VAST-AI/SkinTokens/resolve/$SKIN_REV/$f; \
    uv pip install -q -p /opt/eb --no-deps /build/wb/*.whl; uv pip install -q -p /opt/ec --no-deps /build/wc/*.whl; \
    rm -rf /build/wb /build/wc /opt/uvcache

RUN set -e; get(){ git init -q "$1"; git -C "$1" remote add origin "$2"; git -C "$1" fetch -q --depth 1 origin "$3"; git -C "$1" checkout -q FETCH_HEAD; rm -rf "$1/.git" "$1"/*.whl "$1/wheels" "$1/examples"; }; \
    get /opt/blip https://huggingface.co/spaces/weikaih/BLIP-3D $BLIP_REV; get /opt/skin https://huggingface.co/spaces/VAST-AI/SkinTokens $SKIN_REV; rm -rf /opt/skin/assets

COPY app /app
COPY models.json /app/models.json
# NUMBA_CPU_*：编译结果按通用 CPU 存进镜像，任何机器都能直接用，不用第一单现场编译
# NUMPY_MADVISE_HUGEPAGE=0：有的机器上 numpy 申请大页会让上色慢 8 倍
ENV COMFY_ROOT=/opt/ComfyUI COMFY_URL=http://127.0.0.1:18188 BLIP_DIR=/opt/blip SKIN_DIR=/opt/skin HF_HOME=/work/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 NUMBA_CPU_NAME=x86-64-v3 NUMBA_CPU_FEATURES=+avx2,+fma,+bmi,+bmi2,+popcnt NUMPY_MADVISE_HUGEPAGE=0 TRITON_CACHE_DIR=/work/triton FLEX_GEMM_AUTOTUNE_CACHE_PATH=/app/tuning/autotune.json XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 OPENCV_IO_ENABLE_OPENEXR=1
RUN mkdir -p /work/jobs /work/ipc /app/tuning /app/noweb

# 没有显卡也能查的问题在这里就让构建失败，不带到线上（建模库导入时会问显卡型号，自检时给个假的）
# touch：编译结果按源文件时间核对，而镜像里的时间只存到整秒，先对齐
COPY scripts/patch_comfy.py scripts/selfcheck.py scripts/selfcheck_rig.py /build/
RUN set -e; /opt/ea/bin/python /build/patch_comfy.py /opt/ComfyUI; \
    touch -d @$(date +%s) /app/color/lib.py /opt/ComfyUI/comfy_extras/mesh3d/uv_unwrap/pack.py; \
    /opt/ea/bin/python /build/selfcheck.py > /tmp/c.log 2>&1 || { tail -60 /tmp/c.log; exit 1; }; tail -1 /tmp/c.log; rm -rf /tmp/c.log; \
    cd /app; PYTHONPATH=/app:/app/color /opt/ea/bin/python -c "import runpod, pipeline, service, solo; solo.lib.warm(); solo.start(1); print('ea', runpod.__version__, solo.submit('normals', solo.np.eye(3), solo.np.array([[0, 1, 2]])).result().shape)"; \
    cd /opt/blip; FLEX_GEMM_USE_AUTOTUNE_CACHE=0 /opt/eb/bin/python -c "from blip3d.utils import backend; backend.setup('eval'); import torch; torch.cuda.get_device_name = lambda *a: 'A100'; import flash_attn, cumesh, o_voxel, nvdiffrast.torch; import blip3d.infer.cascade, blip3d.infer.export, blip3d.infer.pipeline, blip3d.infer.presets, blip3d.cond.prep; print('eb', torch.__version__)"; \
    /opt/ec/bin/python /build/selfcheck_rig.py

ARG IMAGE_TAG=dev
ENV IMAGE_TAG=$IMAGE_TAG
WORKDIR /app
CMD ["/opt/ea/bin/python", "/app/handler.py"]
