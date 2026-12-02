"""PD+Linear 基线：PD 放置 + 专家按激活频率线性分级。

在 PD 的设备分工之上，把专家按 activation_frequency 线性排序，热前缀驻留 NPU
直到容量预算（HBM 预算 × headroom，扣除密集路径权重），其余下放 CPU。
预算逐层均分；层内按 (频率降序, expert id 升序) 贪心装填，保证确定性。
纸面放置表与装填数值见 docs/baselines.md。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from akbench.workload import DagNode, Workload

from ._common import CPU, NPU, BaselineError, layer_key

#: NPU 侧留 10% 余量给 KV cache / 激活值等非权重驻留（构造值，G0 复核）
HEADROOM = 0.9

_GIB = 1024**3


def hot_expert_ids(workload: Workload, metadata: dict[str, Any]) -> set[str]:
    """选出驻留 NPU 的热专家集合（确定性：频率降序、id 升序、逐层均分预算）。"""
    capacity = (metadata.get("capacity") or {}).get("hbm_budget_gib")
    if capacity is None:
        raise BaselineError("metadata.capacity.hbm_budget_gib 缺失，PD+Linear 无法分级")
    dense = sum(n.weight_bytes for n in workload.dag.nodes.values() if n.kind != "expert")
    hot_budget = int(HEADROOM * float(capacity) * _GIB) - dense
    if hot_budget <= 0:
        raise BaselineError(
            f"密集路径权重 {dense / _GIB:.2f} GiB 已占满 "
            f"{HEADROOM:.0%} × {capacity} GiB 预算，无热专家空间"
        )

    experts_by_layer: dict[int, list[DagNode]] = {}
    for node in workload.dag.nodes.values():
        if node.kind == "expert":
            experts_by_layer.setdefault(layer_key(node), []).append(node)
    if not experts_by_layer:
        return set()

    per_layer = hot_budget // len(experts_by_layer)
    hot: set[str] = set()
    for exps in experts_by_layer.values():
        acc = 0
        for e in sorted(exps, key=lambda n: (-(n.activation_frequency or 0.0),
                                              n.expert if n.expert is not None else 0, n.id)):
            if acc + e.weight_bytes <= per_layer:
                acc += e.weight_bytes
                hot.add(e.id)
    return hot


def make_device_of(workload: Workload,
                   metadata: dict[str, Any]) -> Callable[[DagNode], str]:
    hot = hot_expert_ids(workload, metadata)

    def device_of(node: DagNode) -> str:
        if node.kind == "expert" and node.id not in hot:
            return CPU
        return NPU

    return device_of
