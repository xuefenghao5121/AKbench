"""MoE 插件公共件：算子类型 → 冻结 kernel 的映射，以及通用方案构建器的 MoE 包装。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from akbench.framework.planning import (
    CPU,
    NPU,
    PlanBuildError,
    build_layer_plan,
    layer_key,
)
from akbench.workload import DagNode, Workload

BaselineError = PlanBuildError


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


def build_plan(workload: Workload, metadata: dict[str, Any],
               device_of: Callable[[DagNode], str]) -> dict[str, Any]:
    """按放置策略 device_of 把 MoE workload DAG 实例化为一份方案 JSON。"""
    return build_layer_plan(workload, metadata, device_of, kernel_for)


__all__ = ["CPU", "NPU", "BaselineError", "build_plan", "kernel_for", "layer_key"]
