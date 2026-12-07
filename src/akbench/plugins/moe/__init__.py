"""MoE decode 插件：三静态基线（PD / AF / PD+Linear）与 MoE kernel 映射。

基线与被测方案同 schema 同管线：generate() 的输出必须能通过 akbench.plan 的
R0–R5 校验（T4.4，违反视为生成器 bug）。纸面放置表见 docs/baselines.md。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from akbench.framework.planning import BaselineSet
from akbench.workload import DagNode, Workload

from . import af, pd, pd_linear
from ._common import CPU, NPU, BaselineError, build_plan, kernel_for

NAMES = ("pd", "af", "pd_linear")
REFERENCE_BASELINE = "pd_linear"

_POLICIES: dict[str, Callable[[Workload, dict[str, Any]], Callable[[DagNode], str]]] = {
    "pd": lambda workload, metadata: pd.device_of,
    "af": lambda workload, metadata: af.device_of,
    "pd_linear": pd_linear.make_device_of,
}


def generate(name: str, workload: Workload, metadata: dict[str, Any]) -> dict[str, Any]:
    """生成一份基线方案 JSON（未校验；调用方应过 akbench.plan.validate_plan）。"""
    if name not in _POLICIES:
        raise BaselineError(f"未知基线 {name!r}；可选：{', '.join(NAMES)}")
    return build_plan(workload, metadata, _POLICIES[name](workload, metadata))


def _generator(name: str):
    return lambda workload, metadata: generate(name, workload, metadata)


BASELINES = {name: _generator(name) for name in NAMES}


def baseline_set() -> BaselineSet:
    return BaselineSet(generators=BASELINES, reference=REFERENCE_BASELINE)


__all__ = [
    "BASELINES",
    "CPU",
    "NAMES",
    "NPU",
    "REFERENCE_BASELINE",
    "BaselineError",
    "af",
    "baseline_set",
    "build_plan",
    "generate",
    "kernel_for",
    "pd",
    "pd_linear",
]
