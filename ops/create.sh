#!/bin/bash
# ops/create.sh <端点名> <显卡 id> <镜像标签 sha-…> <MODEL_SHA>。平时 0 台、最多 1 台。同名的已存在就停。
# 两张卡共用一个模板 pet-3d。
set -euo pipefail
cd "$(dirname "$0")"; . ./rp.sh
NAME=$1 GPU=$2 TAG=$3 SHA=$4 REPO=GloriaWang23/pet-3d-runtime
[[ ${NAME} == pet-3d* && ${TAG} == sha-* && ${#SHA} == 40 ]] || { echo "参数不对" >&2; exit 1; }
find_id(){ python3 -c 'import json,sys; print(next((x["id"] for x in json.load(sys.stdin) or [] if x["name"].split(" -fb")[0]==sys.argv[1]),""))' "$1"; }
[ -z "$(runpodctl serverless list | find_id "${NAME}")" ] || { echo "端点 ${NAME} 已存在" >&2; exit 1; }
TPL=$(runpodctl template list --type user | find_id pet-3d)
[ -n "${TPL}" ] || TPL=$(runpodctl template create --serverless --name pet-3d --image "ghcr.io/gloriawang23/pet-3d-worker:${TAG}" --container-disk-in-gb 40 \
  --env "{\"MODEL_REPO\":\"${REPO}\",\"MODEL_SHA\":\"${SHA}\",\"RUNPOD_INIT_TIMEOUT\":\"900\"}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
echo "模板 ${TPL}"
runpodctl serverless create --name "${NAME}" --template-id "${TPL}" --gpu-id "${GPU}" --model-reference "https://huggingface.co/${REPO}:${SHA}" \
  --workers-min 0 --workers-max 1 --idle-timeout 15 --execution-timeout 600 --min-cuda-version 13.2 --flash-boot --scale-by delay --scale-threshold 4
