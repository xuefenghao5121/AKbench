#!/usr/bin/env bash
# 第三方复现（docs/reproduce.md）：重跑 host-sim 基线、审核结果包，
# 并对 akb-agentic 做正确性审核。墙钟不与已提交的参考值对比。
# 用法：bash scripts/reproduce.sh [输出目录]
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -x .venv/bin/akb ]]; then AKB=(.venv/bin/akb); else AKB=(python3 -m akbench); fi
OUT="${1:-$(mktemp -d -t akb-reproduce-XXXXXX)}"
mkdir -p "$OUT"
fail=0

echo "== host-sim 套件分 vs regression/，并审核结果包 =="
for baseline in regression/*.host-sim.json; do
  name="$(basename "$baseline" .host-sim.json)"
  suite="${name%@*}"
  machine="${name#*@}"
  echo "-- $suite @ $machine"
  if ! "${AKB[@]}" suite run "$suite" --backend host-sim --machine "$machine" \
      --no-fingerprint -o "$OUT/suites/$name" > "$OUT/$name.log"; then
    echo "FAIL run     : $name"
    fail=1
    continue
  fi
  result="$(find "$OUT/suites/$name" -name result.json | head -1)"
  if ! "${AKB[@]}" suite compare "$baseline" "$result"; then fail=1; fi
  if ! "${AKB[@]}" audit "$result"; then fail=1; fi
done

echo "== akb-agentic 正确性 + 审核（不比较墙钟）=="
if ! "${AKB[@]}" suite run akb-agentic --backend cpu-native --machine ci-x86_4c \
    --repeats 1 --no-fingerprint -o "$OUT/agentic" > "$OUT/akb-agentic.log"; then
  echo "FAIL agentic : 运行失败（见 $OUT/akb-agentic.log）"
  fail=1
else
  result="$(find "$OUT/agentic" -name result.json | head -1)"
  if "${AKB[@]}" audit "$result"; then
    echo "ok   agentic : audit PASS"
  else
    fail=1
  fi
fi

echo "artifacts   : $OUT"
if [[ $fail -ne 0 ]]; then echo "== reproduce FAILED =="; exit 1; fi
echo "== reproduce PASS =="
