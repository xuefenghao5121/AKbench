"""benchmark 注册表：发现 benchmark 目录、实例化插件、加载套件与基线集合。

发现顺序（docs/benchmark-authoring.md §1）：仓库 benchmarks/*/、AKB_BENCHMARK_PATH、
entry point 组 akbench.benchmarks。同一 id 出现两次即报冲突。
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from akbench import paths
from akbench.framework.plugin import BenchmarkPlugin
from akbench.framework.spec import (
    BenchmarkSpec,
    SpecError,
    SuiteSpec,
    load_benchmark_spec,
    load_suite_spec,
)

ENTRY_POINT_GROUP = "akbench.benchmarks"
DEFAULT_PLUGINS = {
    "graph": "akbench.plugins.graph:GraphBenchmark",
    "analytic": "akbench.plugins.analytic:AnalyticBenchmark",
    "agentic": "akbench.plugins.agentic:AgenticBenchmark",
}


def load_object(ref: str, base_dir: Path | None = None) -> Any:
    """'pkg.mod:attr' 走 import；'./file.py:attr' 相对 base_dir 按文件加载。"""
    if ":" not in ref:
        raise SpecError(f"插件引用 {ref!r} 需写成 'module:attr' 或 './file.py:attr'")
    target, attr = ref.rsplit(":", 1)
    if target.endswith(".py"):
        path = paths.resolve(target, base_dir)
        if not path.is_file():
            raise SpecError(f"插件文件不存在：{path}")
        mod_name = f"akb_plugin_{hashlib.sha1(str(path).encode()).hexdigest()[:12]}"
        module = sys.modules.get(mod_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(mod_name, path)
            if spec is None or spec.loader is None:
                raise SpecError(f"无法加载插件文件 {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(target)
        except ImportError as exc:
            raise SpecError(f"无法导入插件模块 {target}：{exc}") from exc
    try:
        return getattr(module, attr)
    except AttributeError as exc:
        raise SpecError(f"插件 {ref} 缺少属性 {attr}") from exc


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    builtin = paths.repo_root() / "benchmarks"
    if builtin.is_dir():
        dirs.extend(p for p in sorted(builtin.iterdir()) if (p / "benchmark.yaml").is_file())
    for entry in filter(None, os.environ.get("AKB_BENCHMARK_PATH", "").split(os.pathsep)):
        root = Path(entry)
        if (root / "benchmark.yaml").is_file():
            dirs.append(root)
        elif root.is_dir():
            dirs.extend(p for p in sorted(root.iterdir()) if (p / "benchmark.yaml").is_file())
    for ep in importlib_metadata.entry_points(group=ENTRY_POINT_GROUP):
        provider = ep.load()
        result = provider() if callable(provider) else provider
        for item in result if isinstance(result, (list, tuple)) else [result]:
            dirs.append(Path(item))
    return dirs


class Registry:
    def __init__(self) -> None:
        self._specs: dict[str, BenchmarkSpec] = {}
        self._plugins: dict[str, BenchmarkPlugin] = {}
        for root in _candidate_dirs():
            spec = load_benchmark_spec(root)
            if spec.id in self._specs:
                raise SpecError(f"benchmark id 冲突：{spec.id}（{self._specs[spec.id].root} 与 "
                                f"{spec.root}）")
            self._specs[spec.id] = spec

    def ids(self) -> list[str]:
        return sorted(self._specs)

    def spec(self, bench_id: str) -> BenchmarkSpec:
        if bench_id not in self._specs:
            raise SpecError(f"未知 benchmark {bench_id!r}；可选：{', '.join(self.ids())}")
        return self._specs[bench_id]

    def plugin(self, bench_id: str) -> BenchmarkPlugin:
        if bench_id not in self._plugins:
            spec = self.spec(bench_id)
            ref = spec.plugin or DEFAULT_PLUGINS[spec.kind]
            cls = load_object(ref, spec.root)
            if not (isinstance(cls, type) and issubclass(cls, BenchmarkPlugin)):
                raise SpecError(f"{ref} 不是 BenchmarkPlugin 子类")
            self._plugins[bench_id] = cls(spec)
        return self._plugins[bench_id]

    def graph_for_workload(self, workload_root: Path) -> BenchmarkPlugin | None:
        """按 workload 目录找到声明它的 graph benchmark（调度调优层用）。"""
        target = Path(workload_root).resolve()
        for bench_id in self.ids():
            spec = self._specs[bench_id]
            ref = spec.raw.get("workload")
            if spec.kind == "graph" and ref and spec.resolve(ref) == target:
                return self.plugin(bench_id)
        return None


_REGISTRY: Registry | None = None


def registry(refresh: bool = False) -> Registry:
    global _REGISTRY
    if _REGISTRY is None or refresh:
        _REGISTRY = Registry()
    return _REGISTRY


def suites_dir() -> Path:
    return paths.repo_root() / "suites"


def suite_ids() -> list[str]:
    root = suites_dir()
    return sorted(p.stem for p in root.glob("*.yaml")) if root.is_dir() else []


def load_suite(ref: str | Path) -> SuiteSpec:
    path = Path(ref)
    if not (path.suffix in (".yaml", ".yml") and path.exists()):
        path = suites_dir() / f"{ref}.yaml"
    if not path.is_file():
        raise SpecError(f"未知套件 {ref!r}；可选：{', '.join(suite_ids())}")
    suite = load_suite_spec(path)
    reg = registry()
    for bench_id in suite.benchmarks:
        reg.spec(bench_id)
    return suite
