"""静态基线方案生成器（workplan I4）。

三种基线与被测方案同 schema 同管线：generate() 的输出必须能通过
akbench.plan 的 R1–R5 校验（T4.4，违反视为生成器 bug）。

路径说明：workplan 写的是 executor/baselines/*.py；按 I1–I3 的 src 布局惯例
落在 src/akbench/baselines/，executor/ 物理目录保留给 I5 的 runtime-adapter。
纸面放置表（放置空间声明，M0 验收门 3）见 docs/baselines.md。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from akbench.workload import DagNode, Workload

from . import af, pd, pd_linear
from ._common import CPU, NPU, BaselineError, build_plan, kernel_for

#: 基线名（CLI choices 与文档统一引用）
NAMES = ("pd", "af", "pd_linear")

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


__all__ = [
    "NAMES",
    "BaselineError",
    "CPU",
    "NPU",
    "af",
    "build_plan",
    "generate",
    "kernel_for",
    "pd",
    "pd_linear",
]
