#!/usr/bin/env bash
# 批量回归（S3）：仿真套件分对比已提交基线 + 方案正/反例批量校验 + 外部调度器两轮闭环
# + 纯 CPU 套件的正确性冒烟。全部通过退出 0。
# 用法：bash scripts/regress.sh [输出目录]；更新基线：AKB_REGRESS_UPDATE=1 bash scripts/regress.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -x .venv/bin/akb ]]; then AKB=.venv/bin/akb; else AKB="python3 -m akbench"; fi
OUT="${1:-$(mktemp -d -t akb-regress-XXXXXX)}"
mkdir -p "$OUT"
fail=0

echo "== 1/4 仿真套件分与逐 case 主指标 vs regression/ 基线 =="
# 基线文件名：<suite>@<machine>.host-sim.json
for baseline in regression/*.host-sim.json; do
  name="$(basename "$baseline" .host-sim.json)"
  suite="${name%@*}"; machine="${name#*@}"
  $AKB suite run "$suite" --backend host-sim --machine "$machine" --no-fingerprint \
    -o "$OUT/suites/$name" > "$OUT/$name.log"
  result="$(ls -td "$OUT"/suites/"$name"/* | head -1)/result.json"
  echo "-- $suite @ $machine"
  if [[ "${AKB_REGRESS_UPDATE:-0}" == "1" ]]; then
    cp "$result" "$baseline"
    echo "updated     : $baseline"
  elif ! $AKB suite compare "$baseline" "$result"; then
    fail=1
  fi
done

echo "== 2/4 方案正例 / 反例批量校验 =="
for plan in scheduler-interface/examples/*.json; do
  if $AKB plan validate "$plan" > /dev/null; then echo "ok   valid   : $plan"
  else echo "FAIL valid   : $plan"; fail=1; fi
done
for plan in scheduler-interface/examples-invalid/*.json; do
  if $AKB plan validate "$plan" > /dev/null; then echo "FAIL invalid : $plan（应被拒）"; fail=1
  else echo "ok   invalid : $plan"; fi
done

echo "== 3/4 外部调度器两轮闭环（零改核心代码）=="
if $AKB tune deepseek-v4.1-flash-decode --scheduler "python3 examples/schedulers/greedy_hot.py" \
    --rounds 2 -o "$OUT/tune" > "$OUT/tune.log"; then
  python3 - "$OUT/tune/summary.json" <<'EOF' || fail=1
import json, sys
s = json.load(open(sys.argv[1]))
r1, r2 = s["rounds"]
assert r1["verdict"] == r2["verdict"] == "accepted", "两轮都应被接受"
m = lambda r: sum(c["speedup_vs_reference_baseline"] for c in r["cases"]) / len(r["cases"])
assert m(r2) > m(r1), f"第 2 轮应按反馈改进（{m(r1):.4f} -> {m(r2):.4f}）"
print(f"ok   tune    : round1 {m(r1):.4f}x -> round2 {m(r2):.4f}x vs {r1['reference_baseline']}")
EOF
else
  echo "FAIL tune（见 $OUT/tune.log）"; fail=1
fi

echo "== 4/4 纯 CPU 套件正确性冒烟 =="
if [[ -f suites/akb-agentic.yaml ]]; then
  if $AKB suite run akb-agentic --backend cpu-native --repeats 1 --no-fingerprint \
      -o "$OUT/suites" > "$OUT/akb-agentic.log"; then
    echo "ok   agentic : 输出摘要与 golden 一致"
  else
    echo "FAIL agentic（见 $OUT/akb-agentic.log）"; fail=1
  fi
fi

echo "artifacts   : $OUT"
if [[ $fail -ne 0 ]]; then echo "== regression FAILED =="; exit 1; fi
echo "== regression green =="
