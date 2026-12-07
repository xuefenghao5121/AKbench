"""benchmark 插件契约（docs/benchmark-authoring.md §4）。

一个插件 = 一个 BenchmarkPlugin 子类实例，由注册表按 benchmark.yaml 构造。
run() 产出逐 case 样本、正确性判定与来源等级，计分与规则判定由 SuiteRunner 统一做。
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from akbench.framework.spec import BenchmarkSpec, MetricSpec

if TYPE_CHECKING:
    from akbench.framework.backends import Backend
    from akbench.framework.machine import Machine


class BenchmarkError(RuntimeError):
    """benchmark 运行失败（后端不支持、配置非法等）。"""


@dataclass
class CaseResult:
    case_id: str
    samples: list[float]
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def median(self) -> float:
        return float(statistics.median(self.samples))

    @property
    def cv(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        mean = statistics.mean(self.samples)
        return statistics.stdev(self.samples) / mean if mean > 0 else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "samples": [round(s, 6) for s in self.samples],
            "median": round(self.median, 6),
            "cv": round(self.cv, 6),
            "details": self.details,
        }


@dataclass
class Correctness:
    ok: bool
    basis: str
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "basis": self.basis, "errors": self.errors[:20]}


@dataclass
class BenchmarkRun:
    benchmark_id: str
    version: str
    config_label: str
    backend: str
    tier: str
    metric: MetricSpec
    cases: list[CaseResult]
    correctness: Correctness
    config: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    analysis: dict[str, Any] = field(default_factory=dict)

    def medians(self) -> dict[str, float]:
        return {c.case_id: c.median for c in self.cases}

    def as_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark_id,
            "version": self.version,
            "config": self.config_label,
            "backend": self.backend,
            "tier": self.tier,
            "metric": {"name": self.metric.name, "unit": self.metric.unit,
                       "better": self.metric.better},
            "correctness": self.correctness.as_dict(),
            "cases": [c.as_dict() for c in self.cases],
            "notes": self.notes,
            "analysis": self.analysis,
        }


class BenchmarkPlugin:
    """插件基类：子类覆盖 load / default_config / validate_config / run 等方法。"""

    def __init__(self, spec: BenchmarkSpec) -> None:
        self.spec = spec
        self.load()

    # -- 契约方法 ------------------------------------------------------------

    def load(self) -> None:
        """读取 benchmark 数据（构造时调用一次）。"""

    def cases(self) -> list[dict[str, Any]]:
        return list(self.spec.raw.get("cases") or [])

    def build_graph(self) -> Any:
        """graph 类返回 DAG；其余返回 None。"""
        return None

    def primary_metric(self) -> MetricSpec:
        return self.spec.primary_metric

    def default_config(self, machine: Machine) -> dict[str, Any]:
        raise NotImplementedError

    def load_config(self, path: Any, machine: Machine) -> dict[str, Any]:
        """把 peak 配置文件读成 config；默认当作 JSON/YAML 旋钮表。"""
        raise NotImplementedError

    def named_config(self, name: str, machine: Machine) -> dict[str, Any]:
        """按名字取插件自带的配置（基线 / 预设），供校准拟合集等引用。"""
        raise BenchmarkError(f"{self.spec.id} 没有名为 {name!r} 的配置")

    def validate_config(self, config: dict[str, Any], machine: Machine) -> list[str]:
        return []

    def run(self, backend: Backend, config: dict[str, Any], machine: Machine,
            repeats: int = 1, label: str = "base") -> BenchmarkRun:
        raise NotImplementedError

    def check_correctness(self, run: BenchmarkRun) -> Correctness:
        return run.correctness

    # -- 辅助 ----------------------------------------------------------------

    def require_backend(self, backend: Backend) -> None:
        if backend.name not in self.spec.supported_backends():
            raise BenchmarkError(
                f"{self.spec.id} 不支持后端 {backend.name}；声明的后端："
                f"{', '.join(self.spec.supported_backends())}")
        if not self.spec.raw.get("plugin") and self.spec.kind not in backend.kinds:
            raise BenchmarkError(f"后端 {backend.name} 不能运行 {self.spec.kind} 类 benchmark")
        ok, reason = backend.available()
        if not ok:
            raise BenchmarkError(f"后端 {backend.name} 不可用：{reason}")
        record = (getattr(backend, "calibrations", None) or {}).get(self.spec.id)
        if record is not None:
            from akbench.framework.calibration import check_record

            check_record(record, self)
