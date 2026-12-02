"""AF 基线：模块分离投影——整个 MoE 块（router / shared / experts）下放 CPU。

设备边界取模型模块边界：attention 块在 NPU，FFN(MoE) 块含门控整体在 CPU。
与 PD 的区别：router 与 shared 也下放。纸面放置表见 docs/baselines.md。
"""

from __future__ import annotations

from akbench.workload import DagNode

from ._common import CPU

_MOE_BLOCK = ("expert", "shared_expert", "router")


def device_of(node: DagNode) -> str:
    return CPU if node.kind in _MOE_BLOCK else "ascend_npu"
