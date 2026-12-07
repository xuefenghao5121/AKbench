"""graph 类 benchmark 的方案构建公共件（与模型无关）。

插件给出放置策略 device_of 与 kernel 选择 kernel_for；这里把策略实例化成方案 JSON：
placement（含 CPU 亲和）、每层 npu→cpu 的线性 stream 序（与 R3 语义一致）。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from akbench.workload import DagNode, Workload

NPU = "ascend_npu"
CPU = "kunpeng_cpu"
PLAN_SCHEMA_VERSION = "0.1.0"

DeviceOf = Callable[[DagNode], str]
KernelFor = Callable[[DagNode, str], str]
PlanGenerator = Callable[[Workload, dict[str, Any]], dict[str, Any]]


class PlanBuildError(Exception):
    """方案生成失败（输入缺字段、预算放不下等），调用方应显式报错而非静默降级。"""


def layer_key(node: DagNode) -> int:
    return node.layer if node.layer is not None else -1


def numa_ranges(metadata: dict[str, Any]) -> dict[int, tuple[int, int]]:
    raw = (metadata.get("cpu") or {}).get("numa_cpu_ranges") or {}
    ranges: dict[int, tuple[int, int]] = {}
    for key, value in raw.items():
        m = re.match(r"^node(\d+)$", str(key))
        w = re.match(r"^(\d+)-(\d+)$", str(value))
        if m and w:
            ranges[int(m.group(1))] = (int(w.group(1)), int(w.group(2)))
    if not ranges:
        raise PlanBuildError("metadata.cpu.numa_cpu_ranges 缺失，无法生成 CPU affinity")
    return ranges


def build_layer_plan(workload: Workload, metadata: dict[str, Any], device_of: DeviceOf,
                     kernel_for: KernelFor, stage: str = "decode",
                     stream_order: tuple[str, str] = (NPU, CPU)) -> dict[str, Any]:
    """按放置策略把 workload DAG 实例化为一份方案 JSON。

    每层按 stream_order 各开一条设备流；层内依赖若从 CPU 流指向 NPU 流，传 (CPU, NPU)。
    """
    ranges = numa_ranges(metadata)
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

    by_layer: dict[int, list[str]] = {}
    for nid, node in workload.dag.nodes.items():
        by_layer.setdefault(layer_key(node), []).append(nid)
    streams = []
    for layer in sorted(by_layer):
        for dev in stream_order:
            tag = "npu" if dev == NPU else "cpu"
            ops = [nid for nid in by_layer[layer] if device_map[nid] == dev]
            if ops:
                streams.append({"stream_id": f"l{layer}_{tag}", "ops": ops})

    return {
        "schema_version": PLAN_SCHEMA_VERSION,
        "workload": workload.name,
        "stage": stage,
        "placement": placement,
        "order": {"streams": streams, "overlap_hints": []},
        "scheduler_meta": {"decision_latency_ms": None, "far_focus_steps": None},
    }


def hbm_budget_bytes(metadata: dict[str, Any]) -> int:
    capacity = (metadata.get("capacity") or {}).get("hbm_budget_gib")
    if capacity is None:
        raise PlanBuildError("metadata.capacity.hbm_budget_gib 缺失")
    return int(float(capacity) * 1024**3)


@dataclass
class BaselineSet:
    """一个 graph benchmark 的基线集合：名字 → 生成器，外加对照基线与启用的规则。"""

    generators: Mapping[str, PlanGenerator]
    reference: str
    rules: tuple[str, ...] = ("R0", "R1", "R2", "R3", "R4", "R5")
    extension_schema: dict[str, Any] | None = None
    extension_key: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.generators)

    def generate(self, name: str, workload: Workload, metadata: dict[str, Any]) -> dict[str, Any]:
        if name not in self.generators:
            raise PlanBuildError(f"未知基线 {name!r}；可选：{', '.join(self.names)}")
        return self.generators[name](workload, metadata)
