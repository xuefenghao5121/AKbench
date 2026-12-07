"""评测管线：validate → translate → execute → collect → score → report（workplan I5 T5.7）。

被测方案与三基线走**同一条**路径（design.md §6.2：分母没有捷径）。
mock 阶段一切产出 `synthetic: true`；决策延迟位预留（T5.8），mock 记 null。
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from akbench import plan as plan_mod
from akbench import report as report_mod
from akbench import scoring
from akbench.executor import CaseMetrics, RuntimeAdapter
from akbench.executor.host_sim import HostSimAdapter, HostSimParams
from akbench.executor.mock_adapter import MockAdapter, MockParams
from akbench.framework.planning import BaselineSet
from akbench.workload import Workload

#: golden 容差默认值（Q4 未裁决的占位：abs 1e-2；workload 可覆盖）
DEFAULT_GOLDEN_TOLERANCE = {"abs": 1e-2}


class PipelineError(RuntimeError):
    """管线级错误（基线未过校验、报告结构坏等），调用方显式处理。"""


@dataclass
class EvaluationResult:
    verdict: str                      # accepted / rejected
    score: dict[str, Any] | None      # verdict=accepted 时有
    reports: dict[str, list[str]]     # stage -> [json 路径, md 路径]
    decode_comparison: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.verdict == "accepted"


def golden_tolerance(workload: Workload) -> dict[str, Any]:
    """容差读 workload 配置；裸数字视作 {abs: n}，其余视作 mapping（Q4 占位）。"""
    raw = workload.config.get("golden_tolerance")
    if isinstance(raw, bool):
        raise PipelineError("workload.yaml golden_tolerance: 不支持布尔值")
    if isinstance(raw, (int, float)):
        tol = {"abs": float(raw)}
    else:
        tol = dict(raw or DEFAULT_GOLDEN_TOLERANCE)
    tol.setdefault("provenance", "tentative（Q4 未裁决，abs 1e-2 占位）")
    return tol


def check_golden(workload: Workload, metrics: list[CaseMetrics]) -> dict[str, Any]:
    """逐 case 与 golden 文件比对（T5.4 校验位；只对声明了 golden 的 case 生效）。"""
    tol = golden_tolerance(workload)
    abs_tol = float(tol.get("abs", 1e-2))
    by_id = {m.case_id: m for m in metrics}
    cases_out: list[dict[str, Any]] = []
    passed = failed = 0
    for case in workload.cases:
        ref = case.get("golden")
        if not ref:
            continue
        path = workload.golden_dir / str(ref)
        case_id = str(case.get("id"))
        try:
            golden = json.loads(path.read_text(encoding="utf-8"))
            expected = [float(x) for x in golden.get("output", [])]
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            failed += 1
            cases_out.append({"case_id": case_id, "status": "error", "reason": str(exc)})
            continue
        actual = by_id[case_id].output if case_id in by_id else []
        if len(actual) != len(expected) or not actual:
            failed += 1
            cases_out.append({
                "case_id": case_id, "status": "failed",
                "reason": f"输出维度 {len(actual)} != golden 维度 {len(expected)}",
            })
            continue
        diffs = [abs(a - b) for a, b in zip(actual, expected)]
        max_diff = max(diffs)
        ok = max_diff <= abs_tol
        passed += int(ok)
        failed += int(not ok)
        cases_out.append({"case_id": case_id, "status": "pass" if ok else "failed",
                          "max_abs_diff": round(max_diff, 6)})
    if str(tol.get("provenance", "")).startswith("tentative"):
        q4_status = "悬置：容差作用对象与阈值未裁决，当前 abs 占位"
    else:
        q4_status = str(tol.get("provenance"))
    return {
        "declared": passed + failed,
        "passed": passed,
        "failed": failed,
        "tolerance": tol,
        "q4_status": q4_status,
        "cases": cases_out,
    }


def _execute_plan(adapter: RuntimeAdapter, plan: dict[str, Any], workload: Workload,
                  fingerprint: dict[str, Any]) -> list[CaseMetrics]:
    ops = adapter.translate(plan, workload, fingerprint)
    return adapter.execute(ops, workload.cases, fingerprint)


def _tok_per_case(metrics: list[CaseMetrics]) -> dict[str, float]:
    return {m.case_id: m.tok_s for m in metrics}


def _median(values: list[float]) -> float:
    xs = sorted(values)
    n = len(xs)
    mid = n // 2
    return xs[mid] if n % 2 else (xs[mid - 1] + xs[mid]) / 2


def baselines_for(workload: Workload) -> BaselineSet:
    """按 workload 目录找到声明它的 graph benchmark，取其基线集合与规则。"""
    from akbench.framework.registry import registry

    bench = registry().graph_for_workload(workload.root)
    if bench is None:
        raise PipelineError(f"没有 graph benchmark 声明 workload {workload.root}；"
                            "请在 benchmarks/<id>/benchmark.yaml 引用它，或显式传入 baselines")
    return bench.baselines


def run_evaluation(plan_path: Path, workload: Workload, metadata: dict[str, Any],
                   kernels: dict[str, Any], *, adapter: RuntimeAdapter | None = None,
                   out_dir: Path = Path("reports"),
                   scoring_params: scoring.ScoringParams | None = None,
                   baselines: BaselineSet | None = None,
                   baseline_names: tuple[str, ...] | None = None,
                   decision_latency_ms: float | None = None,
                   plan_label: str | None = None, ts: str | None = None,
                   write: bool = True) -> EvaluationResult:
    """跑完一条方案的全链路；基线作分母同管线执行。

    baselines 缺省时从 benchmark 注册表按 workload 解析（基线归插件所有）。
    decision_latency_ms 只认**外部计时**入参（T5.8 预留位，M3 协议接入）；
    方案 scheduler_meta 里的自报值仅作注释，永不进评分（design §5.1 修订 2）。
    """
    adapter = adapter or MockAdapter()
    params = scoring_params or scoring.ScoringParams()
    baselines = baselines or baselines_for(workload)
    if baseline_names is None:
        baseline_names = baselines.names
    if not baseline_names:
        raise PipelineError("baseline_names 为空：SAP 分母至少需要一条基线（design §6.2）")
    ts = ts or report_mod.timestamp()
    label = plan_label or str(plan_path)

    # 1) validate（失败只产 correctness 报告，整份作废）
    plan = plan_mod.load_json(plan_path)
    validation = plan_mod.validate_plan(
        plan, workload, metadata, kernels, rules=baselines.rules,
        extension_key=baselines.extension_key, extension_schema=baselines.extension_schema)
    validation_payload = {
        "ok": validation.ok,
        "syntax_errors": validation.syntax_errors,
        "semantic_errors": validation.semantic_errors,
        "warnings": validation.warnings,
    }
    if not validation.ok:
        golden = {"declared": 0, "passed": 0, "failed": 0,
                  "tolerance": golden_tolerance(workload), "q4_status": "未执行（方案被拒）",
                  "cases": []}
        payload = report_mod.build_correctness(label, workload.name, validation_payload, golden)
        reports: dict[str, list[str]] = {}
        if write:
            j, m = report_mod.write_report(out_dir, "correctness", ts, payload,
                                           report_mod.render_correctness_md(payload))
            reports["correctness"] = [str(j), str(m)]
        return EvaluationResult("rejected", None, reports)

    # 2) translate + execute（被测方案）
    if isinstance(adapter, MockAdapter):
        host_note = f"开发机 {platform.machine()} + mock（无 NPU）"
    elif isinstance(adapter, HostSimAdapter):
        host_note = (f"开发机 {platform.machine()} + host-sim（无 NPU；"
                     "主机段实测/设备段仿真）")
    else:
        host_note = ""
    fingerprint = {
        "adapter": adapter.name,
        "host_arch": platform.machine(),
        "metadata_provenance": str(metadata.get("provenance", "unknown")),
        "host_note": host_note,
        "mock_params": (asdict(adapter.params) if isinstance(adapter, MockAdapter)
                        else None),
        "host_sim_params": (asdict(adapter.params) if isinstance(adapter, HostSimAdapter)
                            else None),
    }
    metrics = _execute_plan(adapter, plan, workload, fingerprint)
    golden = check_golden(workload, metrics)

    # 3) 基线分母：同一条 translate→execute 路径
    baseline_metrics: dict[str, dict[str, float]] = {}
    decode_comparison = None
    for name in baseline_names:
        baseline_plan = baselines.generate(name, workload, metadata)
        check = plan_mod.validate_plan(baseline_plan, workload, metadata, kernels,
                                       rules=baselines.rules)
        if not check.ok:
            raise PipelineError(
                f"基线 {name} 未过校验（生成器 bug）：{check.semantic_errors[:2]}")
        baseline_cases = _execute_plan(adapter, baseline_plan, workload, fingerprint)
        baseline_metrics[name] = _tok_per_case(baseline_cases)
        if (name == baselines.reference and isinstance(adapter, HostSimAdapter)
                and not adapter.params.overlap_enabled):
            baseline_ms = {m.case_id: m.tpot_ms for m in baseline_cases}
            decode_comparison = {
                "baseline": name,
                "cases": [
                    {"case_id": m.case_id, "seq_len": m.seq_len, "batch": m.batch,
                     "plan_tpot_ms": m.tpot_ms, "baseline_tpot_ms": baseline_ms[m.case_id],
                     "speedup": baseline_ms[m.case_id] / m.tpot_ms}
                    for m in metrics
                ],
            }

    # 4) score（Q6 参数集中在 ScoringParams）
    plan_toks = _tok_per_case(metrics)
    revenue, best_name = scoring.revenue_ratio(plan_toks, baseline_metrics)
    sap_value = scoring.sap(revenue, params)
    # design §5.1 修订 2：自报延迟仅注释；评分只认外部计时入参（当前恒 None）
    self_reported_latency = (plan.get("scheduler_meta") or {}).get("decision_latency_ms")
    e2e_ms = _median([m.tpot_ms for m in metrics])
    delay = scoring.delay_penalty(decision_latency_ms, e2e_ms, params)
    delta_c = 1 if (golden["failed"] == 0) else 0
    plan_score = scoring.plan_score(delta_c, sap_value, delay, params)
    score = {
        "delta_c": delta_c,
        "golden_declared": golden["declared"],
        "golden_basis": ("全部声明 golden 的 case 通过"
                         if golden["declared"] else "vacuous：无 case 声明 golden，正确性未验证"),
        "revenue_ratio": round(revenue, 6),
        "best_baseline": best_name,
        "baseline_medians": {n: round(_median(list(t.values())), 3)
                             for n, t in baseline_metrics.items()},
        "plan_median_tok_s": round(_median(list(plan_toks.values())), 3),
        "sap": round(sap_value, 6),
        "delay_penalty": round(delay, 6),
        "delay_measured": decision_latency_ms is not None,
        "decision_latency_ms": decision_latency_ms,
        "decision_latency_source": ("external（bench 计时）" if decision_latency_ms is not None
                                    else "unmeasured（M0/M1 手写方案阶段，design §5.1）"),
        "self_reported_decision_latency_ms": self_reported_latency,
        "plan_score": round(plan_score, 4),
        "params": params.as_dict(),
    }
    if isinstance(adapter, HostSimAdapter):
        synthetic_note = ("评分时间线 synthetic: true（host-sim 逐 op 仿真，非真机实测；"
                          "host_measured_* 为主机段墙钟实测，M1 前只展示不入分）")
    else:
        synthetic_note = ("全部数字 synthetic: true（mock 解析模型，非真机实测，"
                          "M1 前不得引用为性能结论）")
    notes = [
        synthetic_note,
        "决策延迟未测：评分用延迟只认外部计时入参（T5.8 预留位）；方案 scheduler_meta"
        " 自报值仅注释、不进评分（design §5.1 修订 2）",
        f"SAP 参数为 Q6 初值（cap={params.sap_cap}, w_p={params.w_performance}, "
        f"w_d={params.w_delay}），G0 裁决后只改 ScoringParams",
    ]
    if self_reported_latency is not None:
        notes.append(f"方案自报 decision_latency_ms={self_reported_latency}，已按注释忽略，"
                     "不计入延迟惩罚")
    if golden["declared"] == 0:
        notes.append("δ_c=1 是 vacuous（本 workload 无 golden 声明），正确性未验证")
    if workload.warnings:
        notes.extend(workload.warnings)

    reports = {}
    if write:
        correctness = report_mod.build_correctness(label, workload.name,
                                                   validation_payload, golden)
        j, m = report_mod.write_report(out_dir, "correctness", ts, correctness,
                                       report_mod.render_correctness_md(correctness))
        reports["correctness"] = [str(j), str(m)]

        cases_payload = [cm.as_dict() for cm in metrics]
        overlap_hints = (plan.get("order") or {}).get("overlap_hints") or []
        overlap_modeled = (isinstance(adapter, HostSimAdapter)
                           and adapter.params.overlap_enabled)
        overlap_note = ("host-sim provisional overlap：Q2 未裁决，语义可能在 G0/M1 调整"
                        if overlap_modeled else
                        "mock/host-sim v0 线性执行不建模重叠，显式标注而非静默忽略"
                        "（design §5.1 修订 4；M1 真机或 Q2 裁决）")
        summary = {
            "median_tok_s": score["plan_median_tok_s"],
            "median_tpot_ms": round(e2e_ms, 4),
            "overlap_hints": {"received": len(overlap_hints), "modeled": overlap_modeled,
                              "note": overlap_note},
        }
        if decode_comparison is not None:
            summary["decode_comparison"] = decode_comparison
        performance = report_mod.build_performance(
            label, workload.name, fingerprint, cases_payload, summary)
        j, m = report_mod.write_report(out_dir, "performance", ts, performance,
                                       report_mod.render_performance_md(performance))
        reports["performance"] = [str(j), str(m)]

        final = report_mod.build_final(label, workload.name, score, notes)
        j, m = report_mod.write_report(out_dir, "final", ts, final,
                                       report_mod.render_final_md(final))
        reports["final"] = [str(j), str(m)]

    return EvaluationResult("accepted", score, reports, decode_comparison)


__all__ = [
    "DEFAULT_GOLDEN_TOLERANCE",
    "EvaluationResult",
    "HostSimAdapter",
    "HostSimParams",
    "PipelineError",
    "MockParams",
    "check_golden",
    "golden_tolerance",
    "run_evaluation",
]
