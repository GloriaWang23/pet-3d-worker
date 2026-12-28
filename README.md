# pet-3d-worker

一张宠物照片 → 带骨骼的 3D 文件（GLB，约 3 MB）。Runpod Serverless，一次请求一只，32 GB 显卡。

## 请求
```json
{"input": {"photo_url": "https://…", "species": "cat", "upload": {"model": "https://…", "views": "https://…"}}}
```
- `species`：cat / dog / rabbit / hamster / parrot
- `upload`：一次性上传地址（PUT）。`model` 必填，类型 `model/gltf-binary`；`views` 是四面图，可不填，类型 `image/webp`
- 测试时可用 `photo_b64` 代替 `photo_url`，用 `inline: true` 让结果直接返回
- `{"input": {"task": "diagnostics"}}`：看机器情况，不生成

## 返回
成功：`ok, rigged, faces, mb, timings, memory…`。骨骼没装上时 `rigged=false`，文件仍可用。
失败：`error` 是 JSON，`code` 为 `bad_input` / `bad_photo` / `no_pet` / `busy_retry`（可重试，会换新 worker）/ `internal`。

## 结构
- `app/handler.py` 入口；`service.py` 启动和看管常驻程序；`pipeline.py` 一次任务的 7 步
- `app/blip_worker.py` 建模；`rig_worker.py` 骨骼；`comfy.py` 画图和外壳；`color/` 上色
- `scripts/selfcheck.py` 构建镜像时的自检；`scripts/sync_models.py` 复制模型
- `models.json` 模型清单，锁定来源版本；`locks/` 三套环境的依赖版本

## 发布（都是手动触发）
1. 模型有变：运行 `sync models`，记下 `MODEL_SHA`
2. 程序有变：运行 `build image`，标签是 `sha-<提交号>`

## 测试
`python tests/test_flow.py <中间结果目录> <照片> <骨骼结果.glb>`：不用显卡，走完整流程和各种报错。
