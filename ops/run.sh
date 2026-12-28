#!/bin/bash
# ops/run.sh balance | send … | <任意 runpodctl 参数>。都先核对账号。
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); . "${D}/rp.sh"
case "${1:-}" in
  balance) runpodctl user | python3 -c 'import json,sys; d=json.load(sys.stdin); print("余额", round(d["clientBalance"],4), "每小时花费", d["currentSpendPerHr"])';;
  send) shift; exec python3 "${D}/send.py" "$@";;
  guard) shift; exec python3 -u "${D}/guard.py" "$@";;
  *) exec runpodctl "$@";;
esac
