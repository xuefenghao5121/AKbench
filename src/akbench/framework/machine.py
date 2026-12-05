"""被测系统（SUT）描述：machines/<id>.yaml = 硬件 metadata + 仿真常数。

仿真常数描述的是这台机器，不是调优手段（docs/run-rules.md §4）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from akbench import paths
from akbench.framework.spec import SpecError, read_yaml

SIM_FIELDS = ("npu_hbm_bw_gbps", "npu_compute_tops", "cpu_ddr_bw_gbps",
              "cpu_compute_tops", "link_bw_gbps", "link_latency_us")
DEFAULT_MACHINE = "ref-910b_kp920"


@dataclass(frozen=True)
class SimConstants:
    npu_hbm_bw_gbps: float = 400.0
    npu_compute_tops: float = 100.0
    cpu_ddr_bw_gbps: float = 200.0
    cpu_compute_tops: float = 4.0
    link_bw_gbps: float = 32.0
    link_latency_us: float = 10.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class Machine:
    id: str
    title: str
    provenance: str
    placeholder: bool
    metadata_path: Path
    metadata: dict[str, Any]
    sim: SimConstants
    path: Path | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def hbm_budget_bytes(self) -> float:
        gib = (self.metadata.get("capacity") or {}).get("hbm_budget_gib")
        return float(gib or 0) * 1024**3

    @property
    def cpu_cores(self) -> int:
        cap = (self.metadata.get("capacity") or {}).get("cpu_cores_available")
        return int(cap or (self.metadata.get("cpu") or {}).get("total_cores") or 1)

    def variables(self) -> dict[str, float]:
        """analytic 表达式可引用的机器常数。"""
        out: dict[str, float] = dict(self.sim.as_dict())
        out["hbm_budget_bytes"] = self.hbm_budget_bytes
        out["cpu_cores"] = float(self.cpu_cores)
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "provenance": self.provenance,
            "placeholder": self.placeholder,
            "metadata": paths.relative(self.metadata_path),
            "sim": self.sim.as_dict(),
        }


def machine_path(ref: str | Path) -> Path:
    path = Path(ref)
    if path.suffix in (".yaml", ".yml") and path.exists():
        return path.resolve()
    return paths.repo_root() / "machines" / f"{ref}.yaml"


def load_machine(ref: str | Path = DEFAULT_MACHINE) -> Machine:
    path = machine_path(ref)
    raw = read_yaml(path)
    where = str(path)
    sim_raw = raw.get("sim") or {}
    unknown = sorted(set(sim_raw) - set(SIM_FIELDS))
    if unknown:
        raise SpecError(f"{where}.sim: 未知字段 {unknown}；可选 {SIM_FIELDS}")
    try:
        sim = SimConstants(**{k: float(v) for k, v in sim_raw.items()})
    except (TypeError, ValueError) as exc:
        raise SpecError(f"{where}.sim: 数值非法：{exc}") from exc
    for name, value in sim.as_dict().items():
        if value <= 0 and name != "link_latency_us":
            raise SpecError(f"{where}.sim.{name}: 必须 > 0")
    meta_ref = raw.get("metadata")
    if not meta_ref:
        raise SpecError(f"{where}.metadata: 必填（硬件 metadata JSON 路径）")
    meta_path = paths.resolve(meta_ref, path.parent)
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SpecError(f"{where}.metadata: 读不到 {meta_path}：{exc}") from exc
    return Machine(
        id=str(raw.get("id") or path.stem),
        title=str(raw.get("title") or path.stem),
        provenance=str(raw.get("provenance", "constructed")),
        placeholder=bool(raw.get("placeholder", True)),
        metadata_path=meta_path,
        metadata=metadata,
        sim=sim,
        path=path,
        raw=raw,
    )
