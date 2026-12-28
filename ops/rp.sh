# 所有 Runpod 操作都走这里：只用这个项目自己的账号，不碰 ~/.runpod/config.toml 里的另一个账号。
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export RUNPOD_API_KEY=$(security find-generic-password -a pet-3d -s runpod-pet-3d -w)
ACCOUNT=$(security find-generic-password -a pet-3d -s runpod-pet-3d-account -w)
who=$(runpodctl user | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])') || exit 1
[ "${who}" = "${ACCOUNT}" ] || { echo "账号不对，停止" >&2; exit 1; }
