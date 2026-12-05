"""runtime-adapter 接口（workplan I5 T5.1）。

translate(plan, workload, fingerprint) -> RuntimeOps    声明式方案 → 运行时指令
execute(ops, cases) -> list[CaseMetrics]                指令 → 逐 case 原始指标

接口契约与真机能力矩阵见 docs/runtime-matrix.md；mock 实现见 mock_adapter.py。
路径映射：workplan 写 executor/runtime-adapter/，src 布局下为本包
（与 I4 baselines 的映射规则一致）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from akbench.workload import Workload

NPU = "ascend_npu"
CPU = "kunpeng_cpu"


@dataclass(frozen=True)
class OpCommand:
    """一条可执行指令：方案 placement 条目 × DAG 算子属性 × order 位置。"""

    op_id: str
    kind: str
    device: str
    kernel_id: str | None
    stream_id: str
    layer: int
    order_index: int
    activation_frequency: float
    bytes_per_activation: int
    flops_per_activation: int
    kv_cache: bool = False


@dataclass
class RuntimeOps:
    """translate 的产物：与 case 无关的指令序列（顺序即执行顺序）。"""

    ops: list[OpCommand]
    workload_name: str
    stage: str
    hidden_size: int = 0
    overlap_hints: list[dict[str, Any]] = field(default_factory=list)
    adapter: str = "unknown"


@dataclass
class CaseMetrics:
    """execute 的产物：一个 case 的四层剖面 + 合成输出（golden 校验位用）。

    所有时延/吞吐字段都是估算值，synthetic 恒为 True（M0 mock 阶段）。
    """

    case_id: str
    seq_len: int
    batch: int
    tok_s: float
    tpot_ms: float
    ttft_ms: float | None
    stage: dict[str, float]
    interaction: dict[str, float]
    utilization: dict[str, float]
    output: list[float]
    decision_latency_ms: float | None = None
    synthetic: bool = True
    # I5.5 host-sim 分栏字段：MockAdapter 产出时保持 None，报告形态不变
    host_measured: dict[str, Any] | None = None
    device_simulated: dict[str, Any] | None = None
    trace_path: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "case_id": self.case_id,
            "seq_len": self.seq_len,
            "batch": self.batch,
            "tok_s": round(self.tok_s, 3),
            "tpot_ms": round(self.tpot_ms, 4),
            "ttft_ms": self.ttft_ms,
            "stage": {k: round(v, 4) for k, v in self.stage.items()},
            "interaction": {k: round(v, 4) for k, v in self.interaction.items()},
            "utilization": {k: round(v, 4) for k, v in self.utilization.items()},
            "output": self.output,
            "decision_latency_ms": self.decision_latency_ms,
            "synthetic": self.synthetic,
        }
        if self.host_measured is not None:
            payload["host_measured"] = self.host_measured
        if self.device_simulated is not None:
            payload["device_simulated"] = self.device_simulated
        if self.trace_path is not None:
            payload["trace_path"] = self.trace_path
        return payload


class RuntimeAdapter(Protocol):
    """运行时适配层接口。v0 只有 mock 实现；vLLM-ascend 实现 M1 落地。"""

    name: str

    def translate(self, plan: dict[str, Any], workload: Workload,
                  fingerprint: dict[str, Any] | None = None) -> RuntimeOps:
        ...

    def execute(self, ops: RuntimeOps, cases: list[dict[str, Any]],
                fingerprint: dict[str, Any] | None = None) -> list[CaseMetrics]:
        ...
