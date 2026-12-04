"""host-sim 模型常数与开关（docs/host-sim.md §5.1）。

五个带宽/算力字段与 MockParams 同口径，保证两套适配层可共用未来的
真机标定文件（workloads/metadata/calibration-*.json）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class HostSimParams:
    """仿真常数（constructed 占位）+ 主机段测量开关。"""

    npu_hbm_bw_gbps: float = 400.0
    npu_compute_tops: float = 100.0
    cpu_ddr_bw_gbps: float = 200.0
    cpu_compute_tops: float = 4.0
    link_bw_gbps: float = 32.0
    overlap_enabled: bool = False
    host_repeat: int = 5

    def as_dict(self) -> dict:
        return asdict(self)
