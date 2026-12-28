#!/bin/bash
# 首次部署：ops/create.sh <镜像标签 sha-…> <MODEL_SHA>。建模板和端点，平时 0 台、最多 1 台。
set -euo pipefail
cd "$(dirname "$0")"; . ./rp.sh
TAG=$1 SHA=$2 REPO=GloriaWang23/pet-3d-runtime
[[ ${TAG} == sha-* && ${#SHA} == 40 ]] || { echo "参数不对" >&2; exit 1; }
[ "$(runpodctl serverless list | python3 -c 'import json,sys; print(sum(e["name"].startswith("pet-3d") for e in json.load(sys.stdin) or []))')" = 0 ] || { echo "pet-3d 端点已存在" >&2; exit 1; }
TPL=$(runpodctl template create --serverless --name pet-3d --image "ghcr.io/gloriawang23/pet-3d-worker:${TAG}" --container-disk-in-gb 40 \
  --env "{\"MODEL_REPO\":\"${REPO}\",\"MODEL_SHA\":\"${SHA}\",\"RUNPOD_INIT_TIMEOUT\":\"900\"}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
echo "模板 ${TPL}"
runpodctl serverless create --name pet-3d --template-id "${TPL}" --gpu-id "NVIDIA GeForce RTX 5090" --model-reference "https://huggingface.co/${REPO}:${SHA}" \
  --workers-min 0 --workers-max 1 --idle-timeout 15 --execution-timeout 600 --min-cuda-version 13.2 --flash-boot --scale-by delay --scale-threshold 4
