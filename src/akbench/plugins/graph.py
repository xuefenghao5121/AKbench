"""graph 类 benchmark：算子图 + 调度方案（kind: graph）。

base 配置 = benchmark 声明的 base_plan 基线；peak 配置 = 提交者的 plan.json。
仿真后端走 RuntimeAdapter（host-sim / mock），measured 后端把方案交给外部测量命令。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from akbench import plan as plan_mod
from akbench.framework.backends import Backend, ExternalCmdBackend, SimBackend
from akbench.framework.machine import Machine
from akbench.framework.planning import BaselineSet, PlanBuildError
from akbench.framework.plugin import (
    BenchmarkError,
    BenchmarkPlugin,
    BenchmarkRun,
    CaseResult,
    Correctness,
)
from akbench.framework.registry import load_object
from akbench.framework.spec import SpecError
from akbench.workload import Workload, load_workload


class GraphBenchmark(BenchmarkPlugin):
    workload: Workload
    kernels: dict[str, Any]
    baselines: BaselineSet

    def load(self) -> None:
        raw = self.spec.raw
        where = str(self.spec.path)
        for key in ("workload", "kernels", "baselines", "base_plan"):
            if not raw.get(key):
                raise SpecError(f"{where}.{key}: graph benchmark 必填")
        self.workload = load_workload(self.spec.resolve(raw["workload"]))
        self.kernels = json.loads(self.spec.resolve(raw["kernels"]).read_text(encoding="utf-8"))
        self.baselines = self._load_baselines(raw)
        if raw["base_plan"] not in self.baselines.names:
            raise SpecError(f"{where}.base_plan: {raw['base_plan']!r} 不在基线集合 "
                            f"{self.baselines.names} 中")

    def _load_baselines(self, raw: dict[str, Any]) -> BaselineSet:
        obj = load_object(str(raw["baselines"]), self.spec.root)
        if callable(obj) and not isinstance(obj, Mapping):
            obj = obj()
        if isinstance(obj, BaselineSet):
            generators = obj.generators
        elif isinstance(obj, Mapping):
            generators = obj
        else:
            raise SpecError(f"{self.spec.path}.baselines: 需导出 dict[name, 生成器] 或 BaselineSet")
        ext_schema = None
        if raw.get("plan_extension_schema"):
            ext_schema = json.loads(
                self.spec.resolve(raw["plan_extension_schema"]).read_text(encoding="utf-8"))
        reference = str(raw.get("reference_baseline") or raw["base_plan"])
        rules = tuple(raw.get("plan_rules") or plan_mod.DEFAULT_RULES)
        unknown = [r for r in rules if r not in plan_mod.RULES]
        if unknown:
            raise SpecError(f"{self.spec.path}.plan_rules: 未知规则 {unknown}")
        return BaselineSet(generators=dict(generators), reference=reference, rules=rules,
                           extension_schema=ext_schema, extension_key=self.spec.id)

    # -- 契约 ----------------------------------------------------------------

    def cases(self) -> list[dict[str, Any]]:
        return list(self.workload.cases)

    def build_graph(self):
        return self.workload.dag

    def baseline_plan(self, name: str, machine: Machine) -> dict[str, Any]:
        try:
            return self.baselines.generate(name, self.workload, machine.metadata)
        except PlanBuildError as exc:
            raise BenchmarkError(f"{self.spec.id} 基线 {name} 生成失败：{exc}") from exc

    def default_config(self, machine: Machine) -> dict[str, Any]:
        return self.named_config(str(self.spec.raw["base_plan"]), machine)

    def named_config(self, name: str, machine: Machine) -> dict[str, Any]:
        if name not in self.baselines.names:
            raise BenchmarkError(f"{self.spec.id} 没有名为 {name!r} 的基线；可选 "
                                 f"{self.baselines.names}")
        return {"plan": self.baseline_plan(name, machine), "source": f"baseline:{name}"}

    def load_config(self, path: Path, machine: Machine) -> dict[str, Any]:
        return {"plan": plan_mod.load_json(Path(path)), "source": str(path)}

    def validate_plan(self, plan: dict[str, Any], machine: Machine) -> plan_mod.ValidationReport:
        return plan_mod.validate_plan(
            plan, self.workload, machine.metadata, self.kernels, rules=self.baselines.rules,
            extension_key=self.baselines.extension_key,
            extension_schema=self.baselines.extension_schema)

    def validate_config(self, config: dict[str, Any], machine: Machine) -> list[str]:
        report = self.validate_plan(config["plan"], machine)
        return report.syntax_errors + report.semantic_errors

    def run(self, backend: Backend, config: dict[str, Any], machine: Machine,
            repeats: int = 1, label: str = "base") -> BenchmarkRun:
        self.require_backend(backend)
        plan = config["plan"]
        errors = self.validate_config(config, machine)
        notes: list[str] = []
        if errors:
            correctness = Correctness(False, "方案未过 schema / 规则校验", errors)
            return self._result(backend, label, config, [], correctness, notes, {})
        if isinstance(backend, SimBackend):
            cases, golden_ok, golden_basis, analysis = self._run_sim(backend, plan, machine)
            correctness = Correctness(golden_ok, f"方案过 {'/'.join(self.baselines.rules)}；"
                                                 + golden_basis)
            scale = backend.scale(self.spec.id)
            if scale != 1.0:
                notes.append(f"已加载校准系数 k={scale:.4f}（calibrated-sim）")
            notes.append("仿真后端：虚拟时钟确定性，每 case 1 个样本")
        elif isinstance(backend, ExternalCmdBackend):
            cases, correctness = self._run_external(backend, plan, repeats)
            analysis = {}
        else:
            raise BenchmarkError(f"graph benchmark 不支持后端类型 {backend.name}")
        return self._result(backend, label, config, cases, correctness, notes, analysis)

    # -- 后端分支 --------------------------------------------------------------

    def _run_sim(self, backend: SimBackend, plan: dict[str, Any], machine: Machine):
        from akbench.executor import pipeline

        adapter = backend.adapter()
        metrics = adapter.execute(adapter.translate(plan, self.workload), self.workload.cases)
        golden = pipeline.check_golden(self.workload, metrics)
        scale = backend.scale(self.spec.id)
        ref_name = self.baselines.reference
        ref_plan = self.baseline_plan(ref_name, machine)
        ref_metrics = {m.case_id: m for m in adapter.execute(
            adapter.translate(ref_plan, self.workload), self.workload.cases)}
        cases = []
        comparison = []
        for m in metrics:
            cases.append(CaseResult(
                case_id=m.case_id, samples=[m.tpot_ms * scale],
                details={"seq_len": m.seq_len, "batch": m.batch, "tok_s": round(m.tok_s, 4),
                         "stage_ms": {k: round(v, 4) for k, v in m.stage.items()}}))
            ref_ms = ref_metrics[m.case_id].tpot_ms
            comparison.append({"case_id": m.case_id, "plan_tpot_ms": round(m.tpot_ms, 4),
                               "baseline_tpot_ms": round(ref_ms, 4),
                               "speedup": round(ref_ms / m.tpot_ms, 6)})
        basis = ("全部声明 golden 的 case 通过" if golden["declared"]
                 else "无 golden 声明（vacuous）")
        analysis = {"tuning_layer": {"reference_baseline": ref_name, "cases": comparison}}
        return cases, golden["failed"] == 0, basis, analysis

    def _run_external(self, backend: ExternalCmdBackend, plan: dict[str, Any], repeats: int):
        cases = []
        errors = []
        for case in self.workload.cases:
            reply = backend.measure({
                "benchmark": self.spec.id, "version": self.spec.version, "kind": "graph",
                "metric": self.spec.primary_metric.name, "case": case, "plan": plan,
                "repeats": repeats,
            })
            check = reply.get("correctness") or {}
            if check.get("ok") is not True:
                errors.append(f"{case['id']}: 测量命令未回报输出校验通过（correctness.ok）")
            cases.append(CaseResult(case_id=str(case["id"]),
                                    samples=[float(s) for s in reply["samples"]],
                                    details={"warmup": reply.get("warmup"),
                                             "fingerprint": reply.get("fingerprint"),
                                             "wall_ms": reply.get("wall_ms")}))
        ok = not errors
        basis = "测量命令回报输出校验通过" if ok else "测量命令未证实输出正确"
        return cases, Correctness(ok, basis, errors)

    def _result(self, backend, label, config, cases, correctness, notes, analysis):
        return BenchmarkRun(
            benchmark_id=self.spec.id, version=self.spec.version, config_label=label,
            backend=backend.name, tier=backend.tier_for(self.spec.id),
            metric=self.spec.primary_metric, cases=cases, correctness=correctness,
            config={"source": config.get("source"), "plan_sha256": _sha(config["plan"])},
            notes=notes + list(self.workload.warnings), analysis=analysis)


def _sha(obj: Any) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
