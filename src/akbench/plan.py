"""调度方案两级校验（workplan I3）。

语法：通用核心 JSON Schema + benchmark 扩展段（extensions.<id>）的插件 schema。
语义：R0 一致性 / R1 容量 / R2 亲和 / R3 依赖顺序 / R4 kernel 清单 / R5 完整性；
规则是可组合的注册表，benchmark 通过 plan_rules 选用，插件可 register_rule 扩充。
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from akbench import workload as workload_mod

SCHEMA_PATH = (Path(__file__).resolve().parents[2]
               / "scheduler-interface" / "schema" / "plan.schema.json")
DEFAULT_METADATA = Path("workloads/metadata/hw-910b_kp920.json")
DEFAULT_KERNELS = Path("kernels/frozen.lock.json")
_AFFINITY_RE = re.compile(r"^numa(\d+)-cores(\d+)-(\d+)$")


@dataclass
class ValidationReport:
    syntax_errors: list[str] = field(default_factory=list)
    semantic_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.syntax_errors and not self.semantic_errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "syntax_errors": self.syntax_errors,
            "semantic_errors": self.semantic_errors,
            "warnings": self.warnings,
        }


def load_schema(path: Path = SCHEMA_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _path(err: jsonschema.ValidationError) -> str:
    parts = [str(p) for p in err.absolute_path]
    return ".".join(parts) if parts else "<root>"


def validate_syntax(plan: dict[str, Any], schema: dict[str, Any] | None = None) -> list[str]:
    schema = schema or load_schema()
    validator = jsonschema.Draft7Validator(schema)
    errors = []
    for err in sorted(validator.iter_errors(plan), key=lambda e: list(e.absolute_path)):
        errors.append(f"{_path(err)}: {err.message}")
    return errors


def _placement_ops(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for item in plan.get("placement") or []:
        out[item["op_id"]] = item
    return out


def _stream_index(plan: dict[str, Any]) -> tuple[dict[str, int], dict[str, int], list[str]]:
    """返回 op -> stream index、op -> position、错误。"""
    errors = []
    stream_at: dict[str, int] = {}
    pos: dict[str, int] = {}
    seen_streams = set()
    for si, stream in enumerate(plan.get("order", {}).get("streams") or []):
        sid = stream.get("stream_id")
        if sid in seen_streams:
            errors.append(f"[R3] order.streams: 重复 stream_id {sid}")
        seen_streams.add(sid)
        stream_at[sid] = si
        for pi, op in enumerate(stream.get("ops") or []):
            if op in pos:
                errors.append(f"[R3] order.streams: op {op} 出现在多个 stream")
            pos[op] = pi
            # map op to stream index separately
            stream_at[op] = si
    return stream_at, pos, errors


def _check_r1(plan, workload, metadata, errors):
    capacity = (metadata.get("capacity") or {}).get("hbm_budget_gib")
    if capacity is None:
        errors.append("[R1] metadata.capacity.hbm_budget_gib 缺失，无法做 NPU 容量校验")
        return
    total = 0
    for item in plan.get("placement") or []:
        if item.get("device") != "ascend_npu":
            continue
        node = workload.dag.nodes.get(item["op_id"])
        if node is not None:
            total += node.weight_bytes
    budget = float(capacity) * 1024**3
    if total > budget:
        errors.append(
            f"[R1] NPU 侧权重 {total / 1024**3:.2f} GiB > HBM 预算 {capacity} GiB"
        )


def _parse_affinity(value: str) -> tuple[int, int, int] | None:
    m = _AFFINITY_RE.match(value or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _node_core_range(metadata: dict[str, Any], node: int) -> tuple[int, int] | None:
    raw = (metadata.get("cpu") or {}).get("numa_cpu_ranges") or {}
    value = raw.get(f"node{node}")
    if not value:
        return None
    m = re.match(r"^(\d+)-(\d+)$", str(value))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _check_r2(plan, metadata, errors):
    cores: set[int] = set()
    for item in plan.get("placement") or []:
        if item.get("device") != "kunpeng_cpu":
            continue
        affinity = item.get("cpu_affinity")
        if not affinity:
            errors.append(f"[R2] {item['op_id']}: kunpeng_cpu 放置缺 cpu_affinity")
            continue
        parsed = _parse_affinity(str(affinity))
        if parsed is None:
            errors.append(
                f"[R2] {item['op_id']}: cpu_affinity 格式应为 numaN-coresA-B"
                f"（收到 {affinity!r}）")
            continue
        numa, start, end = parsed
        node_range = _node_core_range(metadata, numa)
        if node_range is None:
            errors.append(f"[R2] {item['op_id']}: NUMA node{numa} 不在 metadata 拓扑里")
            continue
        if start > end:
            errors.append(f"[R2] {item['op_id']}: affinity 起点 {start} > 终点 {end}")
            continue
        if start < node_range[0] or end > node_range[1]:
            errors.append(
                f"[R2] {item['op_id']}: affinity {affinity} 越出 node{numa} 范围 "
                f"{node_range[0]}-{node_range[1]}"
            )
            continue
        cores.update(range(start, end + 1))
    available = (metadata.get("capacity") or {}).get("cpu_cores_available")
    if available is not None and len(cores) > int(available):
        errors.append(f"[R2] CPU 亲和覆盖 {len(cores)} 个核 > 可用核数 {available}")


def _check_r3(plan, workload, errors):
    stream_at, pos, stream_errors = _stream_index(plan)
    errors.extend(stream_errors)
    placement = _placement_ops(plan)
    order_ops = set(pos)
    for op in placement:
        if op not in order_ops:
            errors.append(f"[R3] order.streams 漏掉 op {op}")
    for op in order_ops:
        if op not in placement:
            errors.append(f"[R3] order.streams 包含未放置的 op {op}")
    for a, b in workload.dag.edges:
        if a not in stream_at or b not in stream_at:
            continue
        if stream_at[a] == stream_at[b]:
            if pos[a] >= pos[b]:
                errors.append(f"[R3] 依赖 {a}->{b} 的 stream 内顺序错误")
        elif stream_at[a] > stream_at[b]:
            errors.append(f"[R3] 依赖 {a}->{b} 跨 stream 顺序反了")
    stream_ids = {s.get("stream_id") for s in plan.get("order", {}).get("streams") or []}
    for sid in stream_ids:
        if sid in placement:
            errors.append(f"[R3] stream_id {sid} 与 op_id 重名（顺序映射会歧义）")
    for hint in plan.get("order", {}).get("overlap_hints") or []:
        for key in ("producer", "consumer"):
            if hint.get(key) not in stream_ids:
                errors.append(f"[R3] overlap_hints.{key} 引用未知 stream {hint.get(key)}")


def _check_r4(plan, workload, kernels, errors):
    lock = kernels.get("kernels") or {}
    for item in plan.get("placement") or []:
        kid = item.get("kernel_id")
        if not kid:
            continue
        if kid not in lock:
            errors.append(f"[R4] {item['op_id']}: kernel_id {kid} 不在冻结清单")
            continue
        node = workload.dag.nodes.get(item["op_id"])
        kinds = lock[kid].get("kinds")
        if node is not None and kinds and node.kind not in kinds:
            errors.append(f"[R4] {item['op_id']}: kernel {kid} 不适用于 {node.kind}")
        device = lock[kid].get("device")
        if device and device != item.get("device"):
            errors.append(f"[R4] {item['op_id']}: kernel {kid} 属于 {device}，"
                          f"不能放在 {item.get('device')}")


def _check_r5(plan, workload, errors):
    placement = plan.get("placement") or []
    seen = set()
    for item in placement:
        op = item.get("op_id")
        if op in seen:
            errors.append(f"[R5] placement 重复 op_id {op}")
        seen.add(op)
    dag_ops = set(workload.dag.nodes)
    missing = sorted(dag_ops - seen)
    extra = sorted(seen - dag_ops)
    if missing:
        errors.append(f"[R5] placement 漏掉 {len(missing)} 个算子（如 {missing[:3]}）")
    if extra:
        errors.append(f"[R5] placement 含 {len(extra)} 个 DAG 外算子（如 {extra[:3]}）")


def _check_r0(plan, workload, errors):
    if plan.get("workload") != workload.name:
        errors.append(
            f"[R0] plan.workload={plan.get('workload')!r} 与 workload {workload.name!r} 不一致"
        )
    expected_stage = workload.config.get("stage")
    if expected_stage and plan.get("stage") != expected_stage:
        errors.append(f"[R0] plan.stage={plan.get('stage')!r} 与 workload stage "
                      f"{expected_stage!r} 不一致")


@dataclass(frozen=True)
class RuleContext:
    workload: workload_mod.Workload
    metadata: dict[str, Any]
    kernels: dict[str, Any]


Rule = Callable[[dict[str, Any], RuleContext, list[str]], None]

#: 可组合语义规则表：benchmark 的 plan_rules 按名字选用；插件可 register_rule 扩充
RULES: dict[str, Rule] = {
    "R0": lambda plan, ctx, errors: _check_r0(plan, ctx.workload, errors),
    "R1": lambda plan, ctx, errors: _check_r1(plan, ctx.workload, ctx.metadata, errors),
    "R2": lambda plan, ctx, errors: _check_r2(plan, ctx.metadata, errors),
    "R3": lambda plan, ctx, errors: _check_r3(plan, ctx.workload, errors),
    "R4": lambda plan, ctx, errors: _check_r4(plan, ctx.workload, ctx.kernels, errors),
    "R5": lambda plan, ctx, errors: _check_r5(plan, ctx.workload, errors),
}
DEFAULT_RULES = ("R0", "R1", "R2", "R3", "R4", "R5")


def register_rule(name: str, rule: Rule) -> None:
    if name in RULES:
        raise ValueError(f"规则 {name} 已存在")
    RULES[name] = rule


def validate_extension(plan: dict[str, Any], key: str | None,
                       schema: dict[str, Any] | None) -> list[str]:
    """校验 plan.extensions.<key>；未声明扩展 schema 的 benchmark 不允许出现扩展段。"""
    extensions = plan.get("extensions") or {}
    errors = []
    for name in extensions:
        if name != key or schema is None:
            errors.append(f"extensions.{name}: 本 benchmark 未声明该扩展段")
    if key and schema is not None and key in extensions:
        validator = jsonschema.Draft7Validator(schema)
        for err in sorted(validator.iter_errors(extensions[key]),
                          key=lambda e: list(e.absolute_path)):
            errors.append(f"extensions.{key}.{_path(err)}: {err.message}")
    return errors


def validate_plan(plan: dict[str, Any], workload: workload_mod.Workload,
                  metadata: dict[str, Any], kernels: dict[str, Any],
                  schema: dict[str, Any] | None = None,
                  rules: tuple[str, ...] | list[str] = DEFAULT_RULES,
                  extension_key: str | None = None,
                  extension_schema: dict[str, Any] | None = None) -> ValidationReport:
    report = ValidationReport()
    report.syntax_errors = validate_syntax(plan, schema)
    report.syntax_errors.extend(validate_extension(plan, extension_key, extension_schema))
    if report.syntax_errors:
        return report
    unknown = [r for r in rules if r not in RULES]
    if unknown:
        raise ValueError(f"未知校验规则 {unknown}；可选 {sorted(RULES)}")
    ctx = RuleContext(workload=workload, metadata=metadata, kernels=kernels)
    for name in rules:
        RULES[name](plan, ctx, report.semantic_errors)
    if workload.warnings:
        report.warnings.extend(workload.warnings)
    # 大规模 DAG 上一条错误可能重复上千次；保留足够定位的头部，避免报告被刷屏。
    for bucket in (report.syntax_errors, report.semantic_errors):
        if len(bucket) > 50:
            extra = len(bucket) - 50
            bucket[:] = bucket[:50] + [f"... 另有 {extra} 条同类错误"]
    return report


def validate_file(plan_path: Path, workload: workload_mod.Workload,
                  metadata_path: Path = DEFAULT_METADATA,
                  kernels_path: Path = DEFAULT_KERNELS) -> ValidationReport:
    plan = load_json(plan_path)
    metadata = load_json(metadata_path)
    kernels = load_json(kernels_path)
    return validate_plan(plan, workload, metadata, kernels)


def format_report(report: ValidationReport, plan_path: Path | None = None) -> str:
    lines = []
    if plan_path:
        lines.append(f"plan        : {plan_path}")
    lines.append(f"verdict     : {'OK' if report.ok else 'REJECTED'}")
    if report.syntax_errors:
        lines.append("syntax      :")
        lines.extend(f"  - {x}" for x in report.syntax_errors)
    if report.semantic_errors:
        lines.append("semantic    :")
        lines.extend(f"  - {x}" for x in report.semantic_errors)
    if report.warnings:
        lines.append("warnings    :")
        lines.extend(f"  - {x}" for x in report.warnings)
    return "\n".join(lines)
