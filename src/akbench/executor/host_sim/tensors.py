"""张量元数据与亲和描述（docs/host-sim.md §4.1）。

只流动 shape/dtype/字节数/驻留位置，不持有数值缓冲、不做任何数值计算。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from akbench.workload import DagNode

#: BufferRef 驻留位置
HOST = "host"
DEVICE = "device"
IN_TRANSIT = "in_transit"

_AFFINITY_RE = re.compile(r"^numa(\d+)-cores(\d+)-(\d+)$")


@dataclass(frozen=True)
class TensorSpec:
    """张量描述（元数据）；bytes 显式给定，禁止下游隐式估算。"""

    shape: tuple[int, ...]
    dtype: str
    bytes: int
    producer: str | None = None


@dataclass(frozen=True)
class BufferRef:
    """缓冲位置标签；staging 只是 location 的状态迁移，不搬真实数据。"""

    spec: TensorSpec
    location: str
    transfer_event_id: str | None = None


@dataclass(frozen=True)
class AffinityHint:
    """cpu_affinity 字符串的结构化形式（R2 已验合法性，这里只解析应用）。"""

    numa: int
    core_start: int
    core_end: int

    @property
    def core_count(self) -> int:
        return self.core_end - self.core_start + 1


def parse_affinity(text: str) -> AffinityHint:
    m = _AFFINITY_RE.match(text)
    if not m:
        raise ValueError(f"cpu_affinity 格式非法：{text!r}（期望 numaN-coresA-B）")
    numa, start, end = (int(g) for g in m.groups())
    if end < start:
        raise ValueError(f"cpu_affinity 核区间反向：{text!r}")
    return AffinityHint(numa, start, end)


def activation_spec(hidden_size: int, batch: int, producer: str | None = None) -> TensorSpec:
    """单份激活（fp16，in 或 out 各一份；mock 口径 io_bytes = 2 × 此值）。"""
    return TensorSpec(shape=(batch, hidden_size), dtype="fp16",
                      bytes=2 * hidden_size * batch, producer=producer)


def kv_spec(hidden_size: int, seq_len: int, batch: int,
            producer: str | None = None) -> TensorSpec:
    """kv_cache 算子读的 K+V（fp16），字节口径与 mock 的 kv_bytes 一致。"""
    return TensorSpec(shape=(2, batch, seq_len, hidden_size), dtype="fp16",
                      bytes=4 * hidden_size * seq_len * batch, producer=producer)


def weight_spec(node: DagNode) -> TensorSpec:
    """权重张量（v0 w4a16）；字节以 DAG 节点的 weight_bytes 为准。"""
    return TensorSpec(shape=(node.weight_params,), dtype="w4a16",
                      bytes=node.weight_bytes, producer=node.id)
