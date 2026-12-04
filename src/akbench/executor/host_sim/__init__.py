"""host-sim 适配层（I5.5，设计见 docs/host-sim.md）。

主机流程真实执行（墙钟实测）+ 设备时延逐 op 仿真（虚拟时钟），
无 NPU 的纯 CPU 环境可跑；M1 真机微基准通过标定常数回流校准。
"""

from akbench.executor.host_sim.adapter import HostSimAdapter
from akbench.executor.host_sim.events import SimEvent, Timeline, build_timeline
from akbench.executor.host_sim.params import HostSimParams
from akbench.executor.host_sim.tensors import AffinityHint, BufferRef, TensorSpec

__all__ = [
    "AffinityHint",
    "BufferRef",
    "HostSimAdapter",
    "HostSimParams",
    "SimEvent",
    "TensorSpec",
    "Timeline",
    "build_timeline",
]
