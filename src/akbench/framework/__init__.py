"""AKbench 套件框架核心：benchmark 契约、注册表、后端、机器描述与计分。

本包与模型无关：算子类型是不透明字符串，语义只在插件与数据里（tests/test_core_neutral.py 守护）。
"""

from akbench.framework.plugin import (
    BenchmarkError,
    BenchmarkPlugin,
    BenchmarkRun,
    CaseResult,
    Correctness,
)
from akbench.framework.spec import BenchmarkSpec, MetricSpec, SpecError, SuiteSpec

__all__ = [
    "BenchmarkError",
    "BenchmarkPlugin",
    "BenchmarkRun",
    "BenchmarkSpec",
    "CaseResult",
    "Correctness",
    "MetricSpec",
    "SpecError",
    "SuiteSpec",
]
