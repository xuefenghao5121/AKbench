#!/usr/bin/env bash
# akbench 测试入口：ruff 静态检查 + pytest 单测，全绿退出 0（workplan I0 验收项）。
# 优先使用 .venv（本地开发），不存在时回退到系统命令（CI / Docker）。
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
  [[ -x .venv/bin/ruff ]] && RUFF=.venv/bin/ruff || RUFF=ruff
else
  PY=python3
  RUFF=ruff
fi

echo "== ruff check =="
"$RUFF" check src tests

echo "== pytest =="
"$PY" -m pytest -q

echo "== all green =="
