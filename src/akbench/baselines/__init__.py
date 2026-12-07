"""兼容入口：MoE 三静态基线已迁入 akbench.plugins.moe（套件化 S1）。

保留本模块是为了旧调用方（akb baseline gen、测试、脚本）不必改 import。
新代码应通过 benchmark 注册表取基线集合：akbench.framework.registry。
"""

from akbench.plugins.moe import (
    CPU,
    NAMES,
    NPU,
    REFERENCE_BASELINE,
    BaselineError,
    af,
    build_plan,
    generate,
    kernel_for,
    pd,
    pd_linear,
)

__all__ = [
    "NAMES",
    "REFERENCE_BASELINE",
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
