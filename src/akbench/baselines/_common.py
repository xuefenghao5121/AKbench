"""三静态基线的公共构建器（workplan I4）。

放置策略由各基线模块给出（op -> 设备），本模块负责把策略实例化成方案 JSON：
placement（含 kernel 选择与 CPU 亲和）、每层 npu->cpu 的线性 stream 序。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from akbench.workload import DagNode, Workload

NPU = "ascend_npu"
CPU = "kunpeng_cpu"


class BaselineError(Exception):
    """基线生成失败（输入缺字段、预算放不下等），调用方应显式报错而非静默降级。"""


def kernel_for(node: DagNode, device: str) -> str:
    if device == CPU:
        if node.kind in ("attention", "router"):
            return "cpu_attn"
        return "cpu_moe_gemv"
    if node.kind == "attention":
        return "npu_attn_w4"
    if node.kind == "router":
        return "npu_router_w4"
    return "npu_expert_w4"


def layer_key(node: DagNode) -> int:
    return node.layer if node.layer is not None else -1


def _numa_ranges(metadata: dict[str, Any]) -> dict[int, tuple[int, int]]:
    raw = (metadata.get("cpu") or {}).get("numa_cpu_ranges") or {}
    ranges: dict[int, tuple[int, int]] = {}
    for key, value in raw.items():
        m = re.match(r"^node(\d+)$", str(key))
        w = re.match(r"^(\d+)-(\d+)$", str(value))
        if m and w:
            ranges[int(m.group(1))] = (int(w.group(1)), int(w.group(2)))
    if not ranges:
        raise BaselineError("metadata.cpu.numa_cpu_ranges 缺失，无法生成 CPU affinity")
    return ranges


def build_plan(workload: Workload, metadata: dict[str, Any],
               device_of: Callable[[DagNode], str]) -> dict[str, Any]:
    """按放置策略 device_of 把 workload DAG 实例化为一份方案 JSON。"""
    ranges = _numa_ranges(metadata)
    numa_keys = sorted(ranges)
    device_map = {nid: device_of(node) for nid, node in workload.dag.nodes.items()}

    placement = []
    for nid, node in workload.dag.nodes.items():
        device = device_map[nid]
        item = {
            "op_id": nid,
            "device": device,
            "sharding": "none",
            "kernel_id": kernel_for(node, device),
        }
        if device == CPU:
            numa = numa_keys[layer_key(node) % len(numa_keys)]
            start, end = ranges[numa]
            item["cpu_affinity"] = f"numa{numa}-cores{start}-{end}"
        placement.append(item)

    # 每层一条 npu 流 + 一条 cpu 流，数组顺序即跨 stream 全局顺序（与 R3 语义一致）。
    by_layer: dict[int, list[str]] = {}
    for nid, node in workload.dag.nodes.items():
        by_layer.setdefault(layer_key(node), []).append(nid)
    streams = []
    for layer in sorted(by_layer):
        for dev, tag in ((NPU, "npu"), (CPU, "cpu")):
            ops = [nid for nid in by_layer[layer] if device_map[nid] == dev]
            if ops:
                streams.append({"stream_id": f"l{layer}_{tag}", "ops": ops})

    return {
        "schema_version": "0.1.0",
        "workload": workload.name,
        "stage": "decode",
        "placement": placement,
        "order": {"streams": streams, "overlap_hints": []},
        "scheduler_meta": {"decision_latency_ms": None, "far_focus_steps": None},
    }
