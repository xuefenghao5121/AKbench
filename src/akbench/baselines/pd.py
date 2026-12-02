"""PD 基线：阶段分离的 decode 投影——稀疏路由专家整体下放 CPU。

密集路径（attention / router / shared）驻留 NPU，全部 routed experts 一视同仁下放，
不使用 workload 的激活频率。纸面放置表见 docs/baselines.md。
"""

from __future__ import annotations

from akbench.workload import DagNode

from ._common import CPU


def device_of(node: DagNode) -> str:
    return CPU if node.kind == "expert" else "ascend_npu"
