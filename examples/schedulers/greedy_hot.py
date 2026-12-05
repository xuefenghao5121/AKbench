#!/usr/bin/env python3
"""示例外部调度器（akb-scheduler/0.1）：按激活频率贪心填 NPU，按反馈调整填充率。

只用标准库，不 import akbench：stdin 读请求 JSON，stdout 写 plan JSON。
- 第 1 轮：NPU 权重填到 HBM 预算的 FILL_START；
- 之后按反馈爬山：上一轮相对对照基线的平均加速比变好就沿原方向走一步，变差就反向并减半步长；
  方案被拒则回退。状态（fill / step / 上轮得分）放在 scheduler_meta 里随反馈回传。
用法：akb tune <benchmark> --scheduler "python examples/schedulers/greedy_hot.py"
"""

from __future__ import annotations

import json
import re
import sys

FILL_START = 0.5
FILL_STEP = 0.4
FILL_MIN, FILL_MAX = 0.1, 0.9
NPU, CPU = "ascend_npu", "kunpeng_cpu"


def next_fill(feedback):
    """返回 (fill, step, 上一轮得分)。"""
    if not feedback:
        return FILL_START, FILL_STEP, None
    meta = feedback.get("plan_scheduler_meta") or {}
    fill = meta.get("fill", FILL_START)
    step = meta.get("step", FILL_STEP)
    if feedback.get("verdict") != "accepted":
        step = -abs(step) / 2
        return min(FILL_MAX, max(FILL_MIN, fill + step)), step, meta.get("score")
    cases = feedback.get("cases") or []
    score = sum(c["speedup_vs_reference_baseline"] for c in cases) / max(1, len(cases))
    prev = meta.get("score")
    if prev is not None and score < prev:
        step = -step / 2
    return min(FILL_MAX, max(FILL_MIN, fill + step)), step, score


def pick_kernel(kernels, kind, device):
    for kid in sorted(kernels):
        entry = kernels[kid]
        if entry.get("device") == device and kind in (entry.get("kinds") or []):
            return kid
    raise SystemExit(f"没有适用于 {kind}@{device} 的冻结 kernel")


def main() -> int:
    req = json.load(sys.stdin)
    fill, step, score = next_fill(req.get("feedback"))
    budget = fill * req["constraints"]["hbm_budget_bytes"]
    nodes = req["nodes"]
    order = sorted(nodes, key=lambda n: (-n["activation_frequency"], n["layer"] or 0,
                                         n["index"] or 0, n["id"]))
    used, on_npu = 0, set()
    for n in order:
        if used + n["weight_bytes"] <= budget:
            used += n["weight_bytes"]
            on_npu.add(n["id"])

    ranges = sorted((int(k[4:]), v) for k, v in req["constraints"]["numa_cpu_ranges"].items())
    placement, by_layer = [], {}
    for n in nodes:
        device = NPU if n["id"] in on_npu else CPU
        item = {"op_id": n["id"], "device": device, "sharding": "none",
                "kernel_id": pick_kernel(req["kernels"], n["kind"], device)}
        if device == CPU:
            numa, span = ranges[(n["layer"] or 0) % len(ranges)]
            a, b = re.match(r"(\d+)-(\d+)", span).groups()
            item["cpu_affinity"] = f"numa{numa}-cores{a}-{b}"
        placement.append(item)
        by_layer.setdefault(n["layer"] or 0, []).append((n["id"], device))

    streams = []
    for layer in sorted(by_layer):
        ops = by_layer[layer]
        first = ops[0][1]
        for device in (first, CPU if first == NPU else NPU):
            ids = [i for i, d in ops if d == device]
            if ids:
                streams.append({"stream_id": f"s{layer}_{device}", "ops": ids})

    plan = {
        "schema_version": req["plan_schema_version"],
        "workload": req["workload"]["name"],
        "stage": req["workload"]["stage"],
        "placement": placement,
        "order": {"streams": streams, "overlap_hints": []},
        "scheduler_meta": {"fill": round(fill, 4), "step": step, "score": score,
                           "note": "greedy_hot example"},
    }
    json.dump(plan, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
