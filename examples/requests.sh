#!/usr/bin/env bash
# Runnable API examples for the two-station narrowband registration trial.
#
# Usage:
#   ./examples/requests.sh                 # against http://localhost:8000
#   BASE_URL=http://127.0.0.1:8000 ./examples/requests.sh
#
# Prerequisites: the stack is up (`docker compose up --build`) or the local
# topology (`./scripts/run_local.sh`).  `curl` and `python3` are used for
# pretty-printing; both are available in the project image and on a normal
# dev machine.

set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
PY="${PYTHON:-python3}"

pp() { "$PY" -m json.tool 2>/dev/null || cat; }

section() {
  printf '\n\033[1;36m======================================================================\n'
  printf ' %s\n' "$1"
  printf '======================================================================\033[0m\n'
  printf '$ %s\n' "$2"
}

section "01 健康检查" "curl -sS $BASE_URL/health"
curl -sS "$BASE_URL/health" | pp

section "02 默认配置 / 线格式 / 内置样本" "curl -sS $BASE_URL/api/config"
curl -sS "$BASE_URL/api/config" | pp

section "03 头条实验：不同字节上限下的验证损失扫描（默认 6 档 cap）" \
  "curl -sS -X POST $BASE_URL/api/sweep -H 'Content-Type: application/json' -d '{}'"
curl -sS -X POST "$BASE_URL/api/sweep" \
  -H 'Content-Type: application/json' -d '{}' | pp

section "04 小报文试跑：每侧每步 14B（仅 1 个坐标），12 步" \
  "curl -sS -X POST $BASE_URL/api/trial -d '{\"steps\":12,\"max_bytes\":14}'"
curl -sS -X POST "$BASE_URL/api/trial" \
  -H 'Content-Type: application/json' \
  -d '{"steps": 12, "lr": 0.12, "max_bytes": 14}' | pp

section "05 故障注入：A 侧第 3 步 ACK 丢失 1 次 -> 同报文重发" \
  "curl -sS -X POST $BASE_URL/api/trial -d '{\"steps\":12,\"max_bytes\":26,\"fault\":{\"side\":\"A\",\"step\":3,\"drops\":1}}'"
curl -sS -X POST "$BASE_URL/api/trial" \
  -H 'Content-Type: application/json' \
  -d '{"steps": 12, "lr": 0.12, "max_bytes": 26,
       "fault": {"side": "A", "step": 3, "drops": 1}}' | pp

section "06 无故障 vs 故障对照：权重/余量/验证损失必须逐拍一致" \
  "curl -sS -X POST $BASE_URL/api/compare -d '{\"steps\":16,\"max_bytes\":38,\"fault\":{\"side\":\"B\",\"step\":4,\"drops\":1}}'"
curl -sS -X POST "$BASE_URL/api/compare" \
  -H 'Content-Type: application/json' \
  -d '{"steps": 16, "lr": 0.12, "max_bytes": 38,
       "fault": {"side": "B", "step": 4, "drops": 1}}' | pp

section "07 服务端内置关键流程自检（线格式/梯度/故障奇偶/扫描方向）" \
  "curl -sS $BASE_URL/api/selftest"
curl -sS "$BASE_URL/api/selftest" | pp

printf '\nDone. Interactive dashboard: %s/ui/\n' "$BASE_URL"
