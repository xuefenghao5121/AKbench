"""analytic 类 benchmark：YAML 表达式描述的阶段模型（kind: analytic）。

一个 case 的求值环境 = case 字段 + 机器常数 + variables + knobs（见 benchmark-authoring §3.2）。
variables 与 knob 默认值可以互相引用，按依赖求值，循环依赖报错。
阶段耗时 = max(bytes / 带宽, flops / 算力) + transfers × 链路时延；同 parallel 组取 max，组间相加。
主指标默认是总耗时 total_ms，可用 metric 表达式改写（可引用 total_ms 与 <阶段名>_ms）。

base 配置 = 全部 knob 取默认值；peak 配置 = 提交者给的 knob 取值表（JSON/YAML）；
presets 是命名配置，供校准拟合集引用。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from akbench import expr
from akbench.framework.backends import Backend, ExternalCmdBackend, SimBackend
from akbench.framework.machine import Machine
from akbench.framework.plugin import (
    BenchmarkError,
    BenchmarkPlugin,
    BenchmarkRun,
    CaseResult,
    Correctness,
)
from akbench.framework.spec import SpecError, read_yaml

DEVICES = ("npu", "cpu", "link")


class AnalyticBenchmark(BenchmarkPlugin):
    variables: dict[str, Any]
    knobs: dict[str, dict[str, Any]]
    constraints: list[dict[str, str]]
    phases: list[dict[str, Any]]
    presets: dict[str, dict[str, Any]]

    def load(self) -> None:
        raw = self.spec.raw
        where = str(self.spec.path)
        self.variables = dict(raw.get("variables") or {})
        self.knobs = {}
        for name, block in (raw.get("knobs") or {}).items():
            block = block if isinstance(block, dict) else {"default": block}
            if "default" not in block:
                raise SpecError(f"{where}.knobs.{name}: 缺 default")
            self.knobs[str(name)] = block
        overlap = set(self.variables) & set(self.knobs)
        if overlap:
            raise SpecError(f"{where}: variables 与 knobs 重名 {sorted(overlap)}")
        self.constraints = list(raw.get("constraints") or [])
        self.phases = list(raw.get("phases") or [])
        if not self.phases:
            raise SpecError(f"{where}.phases: analytic benchmark 至少一个阶段")
        for i, phase in enumerate(self.phases):
            if phase.get("device") not in DEVICES:
                raise SpecError(f"{where}.phases[{i}].device: 只能是 {DEVICES}")
            if not phase.get("name"):
                raise SpecError(f"{where}.phases[{i}].name: 必填")
        if not raw.get("cases"):
            raise SpecError(f"{where}.cases: 至少一个 case")
        self.presets = {str(k): dict(v or {}) for k, v in (raw.get("presets") or {}).items()}
        for name, knobs in self.presets.items():
            unknown = set(knobs) - set(self.knobs)
            if unknown:
                raise SpecError(f"{where}.presets.{name}: 未知 knob {sorted(unknown)}")

    # -- 契约 ----------------------------------------------------------------

    def default_config(self, machine: Machine) -> dict[str, Any]:
        return {"knobs": {}, "source": "defaults"}

    def named_config(self, name: str, machine: Machine) -> dict[str, Any]:
        if name not in self.presets:
            raise BenchmarkError(f"{self.spec.id} 没有名为 {name!r} 的预设；可选 "
                                 f"{sorted(self.presets)}")
        return {"knobs": dict(self.presets[name]), "source": f"preset:{name}"}

    def load_config(self, path: Path, machine: Machine) -> dict[str, Any]:
        path = Path(path)
        data = (json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json"
                else read_yaml(path))
        knobs = data.get("knobs", data) if isinstance(data, dict) else None
        if not isinstance(knobs, dict):
            raise BenchmarkError(f"{path}: analytic 配置应是 knob 取值表")
        return {"knobs": dict(knobs), "source": str(path)}

    def validate_config(self, config: dict[str, Any], machine: Machine) -> list[str]:
        """knob 取值可以是数字，也可以是逐 case 求值的受限表达式；范围按 case 检查。"""
        errors = []
        given = config.get("knobs") or {}
        for name, value in given.items():
            if name not in self.knobs:
                errors.append(f"未知 knob {name!r}（可调：{', '.join(self.knobs) or '无'}）")
            elif isinstance(value, bool) or not isinstance(value, (int, float, str)):
                errors.append(f"knob {name} 必须是数字或表达式（收到 {value!r}）")
        if errors:
            return errors
        for case in self.cases():
            try:
                env = self.environment(case, given, machine)
            except expr.ExprError as exc:
                errors.append(f"{case['id']}: {exc}")
                continue
            for name in given:
                errors.extend(f"{case['id']}: {e}"
                              for e in self._range_errors(name, env[name], machine))
            for c in self.constraints:
                try:
                    ok = expr.evaluate(c["expr"], env)
                except expr.ExprError as exc:
                    errors.append(f"{case['id']}: 约束求值失败：{exc}")
                    continue
                if not ok:
                    errors.append(f"{case['id']}: {c.get('message') or c['expr']}")
        return errors

    def run(self, backend: Backend, config: dict[str, Any], machine: Machine,
            repeats: int = 1, label: str = "base") -> BenchmarkRun:
        self.require_backend(backend)
        errors = self.validate_config(config, machine)
        notes: list[str] = []
        if self.spec.model.get("provenance") == "constructed":
            notes.append("provenance=constructed：模型规模与阶段系数是构造值，不是上靶实测")
        if errors:
            return self._result(backend, label, config, [],
                                Correctness(False, "配置未过 knob 范围 / 约束校验", errors), notes,
                                {})
        if isinstance(backend, SimBackend):
            scale = backend.scale(self.spec.id)
            cases, breakdown = [], []
            for case in self.cases():
                metric, detail = self.evaluate_case(case, config.get("knobs") or {}, machine)
                cases.append(CaseResult(case_id=str(case["id"]), samples=[metric * scale],
                                        details=detail))
                breakdown.append(dict(detail, case_id=str(case["id"])))
            if scale != 1.0:
                notes.append(f"已加载校准系数 k={scale:.4f}（calibrated-sim）")
            notes.append("analytic 阶段模型：确定性，每 case 1 个样本")
            correctness = Correctness(True, "knob 在范围内且全部约束成立")
            return self._result(backend, label, config, cases, correctness, notes,
                                {"phases": breakdown})
        if isinstance(backend, ExternalCmdBackend):
            cases, errs = [], []
            for case in self.cases():
                env = self.environment(case, config.get("knobs") or {}, machine)
                reply = backend.measure({
                    "benchmark": self.spec.id, "version": self.spec.version, "kind": "analytic",
                    "metric": self.spec.primary_metric.name, "case": case,
                    "config": {"knobs": dict(config.get("knobs") or {})},
                    "knobs": {k: env[k] for k in self.knobs}, "repeats": repeats,
                })
                if (reply.get("correctness") or {}).get("ok") is not True:
                    errs.append(f"{case['id']}: 测量命令未回报输出校验通过（correctness.ok）")
                cases.append(CaseResult(case_id=str(case["id"]),
                                        samples=[float(s) for s in reply["samples"]],
                                        details={"warmup": reply.get("warmup"),
                                                 "fingerprint": reply.get("fingerprint"),
                                                 "wall_ms": reply.get("wall_ms")}))
            ok = not errs
            correctness = Correctness(ok, "测量命令回报输出校验通过" if ok
                                      else "测量命令未证实输出正确", errs)
            return self._result(backend, label, config, cases, correctness, notes, {})
        raise BenchmarkError(f"analytic benchmark 不支持后端类型 {backend.name}")

    # -- 模型 ----------------------------------------------------------------

    def _range_errors(self, name: str, value: float, machine: Machine) -> list[str]:
        block = self.knobs[name]
        env = machine.variables()
        errors = []
        if "min" in block and value < expr.evaluate_number(block["min"], env):
            errors.append(f"knob {name}={value:g} 小于下限 {block['min']}")
        if "max" in block and value > expr.evaluate_number(block["max"], env):
            errors.append(f"knob {name}={value:g} 大于上限 {block['max']}")
        if block.get("integer") and value != int(value):
            errors.append(f"knob {name} 必须是整数（收到 {value:g}）")
        return errors

    def environment(self, case: dict[str, Any], given: dict[str, Any],
                    machine: Machine) -> dict[str, Any]:
        env: dict[str, Any] = dict(machine.variables())
        env.update({k: v for k, v in case.items() if isinstance(v, (int, float))})
        pending: dict[str, Any] = dict(self.variables)
        for name, block in self.knobs.items():
            pending[name] = given[name] if name in given else block["default"]
        while pending:
            progressed = False
            last_error: expr.ExprError | None = None
            for name in list(pending):
                try:
                    value = expr.evaluate_number(pending[name], env)
                except expr.ExprError as exc:
                    if "未定义变量" not in str(exc):
                        raise
                    last_error = exc
                    continue
                if name in self.knobs and name not in given:
                    value = self._clamp(name, value, machine)
                env[name] = value
                del pending[name]
                progressed = True
            if not progressed:
                raise expr.ExprError(f"变量无法求值（未定义或循环依赖）：{sorted(pending)}；"
                                     f"{last_error}")
        return env

    def _clamp(self, name: str, value: float, machine: Machine) -> float:
        block = self.knobs[name]
        env = machine.variables()
        if "min" in block:
            value = max(value, expr.evaluate_number(block["min"], env))
        if "max" in block:
            value = min(value, expr.evaluate_number(block["max"], env))
        if block.get("integer"):
            value = float(round(value))
        return value

    def phase_ms(self, phase: dict[str, Any], env: dict[str, Any]) -> float:
        dev = phase["device"]
        nbytes = expr.evaluate_number(phase.get("bytes", 0), env)
        flops = expr.evaluate_number(phase.get("flops", 0), env)
        transfers = expr.evaluate_number(phase.get("transfers", 0), env)
        if min(nbytes, flops, transfers) < 0:
            raise expr.ExprError(f"阶段 {phase['name']} 的 bytes/flops/transfers 为负")
        if dev == "npu":
            bw, tops = env["npu_hbm_bw_gbps"], env["npu_compute_tops"]
        elif dev == "cpu":
            bw, tops = env["cpu_ddr_bw_gbps"], env["cpu_compute_tops"]
        else:
            bw, tops = env["link_bw_gbps"], None
        t_s = nbytes / (bw * 1e9)
        if tops:
            t_s = max(t_s, flops / (tops * 1e12))
        return t_s * 1e3 + transfers * env["link_latency_us"] / 1e3

    def evaluate_case(self, case: dict[str, Any], given: dict[str, Any],
                      machine: Machine) -> tuple[float, dict[str, Any]]:
        env = self.environment(case, given, machine)
        groups: dict[str, float] = {}
        per_phase: dict[str, float] = {}
        for phase in self.phases:
            t = self.phase_ms(phase, env)
            per_phase[phase["name"]] = t
            key = str(phase.get("parallel") or phase["name"])
            groups[key] = max(groups.get(key, 0.0), t)
        total = sum(groups.values())
        env.update({f"{name}_ms": t for name, t in per_phase.items()})
        env["total_ms"] = total
        metric = expr.evaluate_number(self.spec.raw.get("metric", "total_ms"), env)
        if metric <= 0:
            raise BenchmarkError(f"{self.spec.id}/{case['id']}: 主指标非正（{metric}）")
        detail = {
            "knobs": {k: round(env[k], 6) for k in self.knobs},
            "phase_ms": {k: round(v, 4) for k, v in per_phase.items()},
            "group_ms": {k: round(v, 4) for k, v in groups.items()},
            "total_ms": round(total, 4),
        }
        return metric, detail

    def _result(self, backend, label, config, cases, correctness, notes, analysis):
        digest = hashlib.sha256(json.dumps(config.get("knobs") or {}, sort_keys=True).encode())
        return BenchmarkRun(
            benchmark_id=self.spec.id, version=self.spec.version, config_label=label,
            backend=backend.name, tier=backend.tier_for(self.spec.id),
            metric=self.spec.primary_metric, cases=cases, correctness=correctness,
            config={"source": config.get("source"), "knobs": config.get("knobs") or {},
                    "config_sha256": digest.hexdigest()},
            notes=notes, analysis=analysis)
