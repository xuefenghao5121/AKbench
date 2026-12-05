"""qwen4-dense-decode 的基线方案（插件文件，按路径加载，不属于 akbench 核心）。

- capacity_fill：按 DAG 顺序把算子放到 NPU，直到 HBM 预算 × 余量；放不下的 mlp 下放 CPU。
  dense 模型放得下时等于全 NPU，是 base 配置。
- mlp_offload：全部 mlp 下放 CPU（dense 版的模块分离投影）。
- attn_offload：全部 attention 下放 CPU（KV 留在 CPU 侧的极端对照）。
"""

from __future__ import annotations

from akbench.framework.planning import (
    CPU,
    NPU,
    PlanBuildError,
    build_layer_plan,
    hbm_budget_bytes,
)

HEADROOM = 0.9


def kernel_for(node, device: str) -> str:
    if node.kind == "attention":
        return "npu_attn_w4" if device == NPU else "cpu_attn"
    if node.kind == "mlp":
        return "npu_mlp_w4" if device == NPU else "cpu_mlp_gemv"
    raise PlanBuildError(f"qwen4-dense 不认识算子类型 {node.kind}")


def capacity_fill(workload, metadata):
    budget = int(HEADROOM * hbm_budget_bytes(metadata))
    used = 0
    on_npu = set()
    for nid, node in workload.dag.nodes.items():
        if node.kind != "mlp" or used + node.weight_bytes <= budget:
            used += node.weight_bytes
            on_npu.add(nid)
    if used > hbm_budget_bytes(metadata):
        raise PlanBuildError("attention 权重已超出 HBM 预算，capacity_fill 无可行放置")
    return build_layer_plan(workload, metadata,
                            lambda n: NPU if n.id in on_npu else CPU, kernel_for)


def mlp_offload(workload, metadata):
    return build_layer_plan(workload, metadata,
                            lambda n: CPU if n.kind == "mlp" else NPU, kernel_for)


def attn_offload(workload, metadata):
    return build_layer_plan(workload, metadata,
                            lambda n: CPU if n.kind == "attention" else NPU, kernel_for,
                            stream_order=(CPU, NPU))


BASELINES = {
    "capacity_fill": capacity_fill,
    "mlp_offload": mlp_offload,
    "attn_offload": attn_offload,
}
