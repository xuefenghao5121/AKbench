#!/usr/bin/env bash
# akbench 一键评测（workplan I5 T5.7）：validate→translate→execute→collect→score→report。
# 用法：scripts/run_evaluation.sh <plan.json> --workload moe-offload [--mock]
# 报告落 reports/（gitignore，不入库）。真机 adapter M1 接入后去掉 --mock 分支。
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -x .venv/bin/akb ]]; then
  AKB=.venv/bin/akb
else
  AKB=akb
fi

exec "$AKB" run "$@"
