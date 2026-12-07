"""benchmark.yaml / suites/*.yaml 的声明模型与加载（docs/benchmark-authoring.md §2）。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from akbench import paths

SPEC_SCHEMA_VERSION = "1.0"
DOMAINS = ("A", "B")
PHASES = ("decode", "prefill", "mixed", "train", "rl", "agentic")
KINDS = ("graph", "analytic", "agentic")
TIERS = ("simulated", "calibrated-sim", "measured")


class SpecError(ValueError):
    """benchmark / suite / machine 声明不合法。"""


def read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SpecError(f"{path}: 读不到文件：{exc}") from exc
    except yaml.YAMLError as exc:
        raise SpecError(f"{path}: YAML 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise SpecError(f"{path}: 顶层必须是 mapping")
    return data


def _require(data: dict[str, Any], key: str, where: str) -> Any:
    if data.get(key) in (None, ""):
        raise SpecError(f"{where}.{key}: 必填字段缺失")
    return data[key]


@dataclass(frozen=True)
class MetricSpec:
    name: str
    unit: str
    better: str = "lower"

    @property
    def lower_is_better(self) -> bool:
        return self.better == "lower"

    def ratio(self, reference: float, measured: float) -> float:
        """相对参考机的比值：> 1 表示被测系统更好。"""
        if reference <= 0 or measured <= 0:
            raise ValueError(f"ratio 需要正数（ref={reference}, measured={measured}）")
        return reference / measured if self.lower_is_better else measured / reference


@dataclass
class BenchmarkSpec:
    id: str
    version: str
    title: str
    domain: str
    phase: str
    kind: str
    primary_metric: MetricSpec
    root: Path
    raw: dict[str, Any]
    plugin: str | None = None
    model: dict[str, Any] = field(default_factory=dict)
    backends: dict[str, list[str]] = field(default_factory=dict)

    @property
    def path(self) -> Path:
        return self.root / "benchmark.yaml"

    def resolve(self, ref: str | Path) -> Path:
        return paths.resolve(ref, self.root)

    def supported_backends(self) -> list[str]:
        out: list[str] = []
        for names in self.backends.values():
            out.extend(names)
        return out

    def definition_files(self) -> list[Path]:
        """参与定义哈希的文件：benchmark 目录全部文件 + 引用的数据目录/文件。"""
        files = [p for p in sorted(self.root.rglob("*"))
                 if p.is_file() and "__pycache__" not in p.parts]
        for key in ("workload", "metadata", "kernels"):
            ref = self.raw.get(key)
            if not ref:
                continue
            target = self.resolve(ref)
            if target.is_dir():
                files.extend(p for p in sorted(target.rglob("*")) if p.is_file())
            elif target.is_file():
                files.append(target)
        return files

    def definition_sha256(self) -> str:
        digest = hashlib.sha256()
        root = paths.repo_root()
        for path in self.definition_files():
            try:
                label = str(path.resolve().relative_to(root))
            except ValueError:
                label = path.name
            digest.update(label.encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "title": self.title,
            "domain": self.domain,
            "phase": self.phase,
            "kind": self.kind,
            "primary_metric": {"name": self.primary_metric.name,
                               "unit": self.primary_metric.unit,
                               "better": self.primary_metric.better},
            "model": self.model,
            "backends": self.backends,
            "root": paths.relative(self.root),
        }


def load_benchmark_spec(root: Path) -> BenchmarkSpec:
    root = Path(root).resolve()
    path = root / "benchmark.yaml"
    raw = read_yaml(path)
    where = str(path)
    if str(raw.get("schema_version")) != SPEC_SCHEMA_VERSION:
        raise SpecError(f"{where}.schema_version: 期望 {SPEC_SCHEMA_VERSION}"
                        f"（收到 {raw.get('schema_version')!r}）")
    domain = str(_require(raw, "domain", where))
    phase = str(_require(raw, "phase", where))
    kind = str(_require(raw, "kind", where))
    if domain not in DOMAINS:
        raise SpecError(f"{where}.domain: 只能是 {DOMAINS}（收到 {domain!r}）")
    if phase not in PHASES:
        raise SpecError(f"{where}.phase: 只能是 {PHASES}（收到 {phase!r}）")
    if kind not in KINDS and not raw.get("plugin"):
        raise SpecError(f"{where}.kind: 只能是 {KINDS}，或用 plugin 指定自定义实现")
    metric = _require(raw, "primary_metric", where)
    if not isinstance(metric, dict):
        raise SpecError(f"{where}.primary_metric: 必须是 mapping")
    better = str(metric.get("better", "lower"))
    if better not in ("lower", "higher"):
        raise SpecError(f"{where}.primary_metric.better: lower | higher（收到 {better!r}）")
    backends = raw.get("backends") or {}
    if not isinstance(backends, dict) or not backends:
        raise SpecError(f"{where}.backends: 至少声明一个后端")
    for tier_key in backends:
        if tier_key not in ("simulated", "measured"):
            raise SpecError(f"{where}.backends.{tier_key}: 只能是 simulated / measured")
    model = raw.get("model") or {}
    if model and "provenance" not in model:
        raise SpecError(f"{where}.model.provenance: 必填（未确认的规模参数标 constructed）")
    bench_id = str(_require(raw, "id", where))
    if root.name != bench_id:
        raise SpecError(f"{where}.id: {bench_id!r} 必须与目录名 {root.name!r} 一致")
    return BenchmarkSpec(
        id=bench_id,
        version=str(_require(raw, "version", where)),
        title=str(raw.get("title") or bench_id),
        domain=domain,
        phase=phase,
        kind=kind,
        primary_metric=MetricSpec(name=str(_require(metric, "name", where)),
                                  unit=str(metric.get("unit", "")), better=better),
        root=root,
        raw=raw,
        plugin=raw.get("plugin"),
        model=dict(model),
        backends={k: list(v or []) for k, v in backends.items()},
    )


@dataclass
class SuiteSpec:
    id: str
    version: str
    title: str
    domain: str
    benchmarks: list[str]
    reference: Path
    path: Path
    min_repeats_measured: int = 3
    cv_gate: float = 0.05
    raw: dict[str, Any] = field(default_factory=dict)


def load_suite_spec(path: Path) -> SuiteSpec:
    path = Path(path).resolve()
    raw = read_yaml(path)
    where = str(path)
    benches = _require(raw, "benchmarks", where)
    if not isinstance(benches, list) or not benches:
        raise SpecError(f"{where}.benchmarks: 必须是非空数组")
    if len(set(benches)) != len(benches):
        raise SpecError(f"{where}.benchmarks: 有重复 id")
    rules = raw.get("run_rules") or {}
    return SuiteSpec(
        id=str(_require(raw, "id", where)),
        version=str(_require(raw, "version", where)),
        title=str(raw.get("title") or raw["id"]),
        domain=str(raw.get("domain", "")),
        benchmarks=[str(b) for b in benches],
        reference=paths.resolve(_require(raw, "reference", where)),
        path=path,
        min_repeats_measured=int(rules.get("min_repeats_measured", 3)),
        cv_gate=float(rules.get("cv_gate", 0.05)),
        raw=raw,
    )
