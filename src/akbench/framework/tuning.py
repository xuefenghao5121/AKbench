"""调度调优层：外部调度器子进程协议（akb-scheduler/0.1）与多轮迭代。

每轮：bench 把请求 JSON 写到调度器 stdin → 调度器在 stdout 输出 plan JSON →
bench 外部计时（决策延迟只认这一个值）、校验、执行、计分，并把结果作为下一轮反馈。
调度器只读 JSON、写 JSON，不需要 import akbench。
"""

from __future__ import annotations

import json
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from akbench.framework.backends import Backend, SimBackend
from akbench.framework.machine import Machine
from akbench.framework.plugin import BenchmarkError

PROTOCOL = "akb-scheduler/0.1"


class TuningError(RuntimeError):
    """调度器进程失败或输出不是 JSON。"""


def build_request(plugin: Any, machine: Machine, round_no: int,
                  feedback: dict[str, Any] | None) -> dict[str, Any]:
    workload = plugin.workload
    meta = machine.metadata
    return {
        "protocol": PROTOCOL,
        "round": round_no,
        "benchmark": {"id": plugin.spec.id, "version": plugin.spec.version,
                      "metric": plugin.spec.primary_metric.name},
        "workload": {"name": workload.name, "stage": workload.config.get("stage"),
                     "parameters": workload.dag.parameters},
        "plan_schema_version": "0.1.0",
        "devices": ["ascend_npu", "kunpeng_cpu"],
        "nodes": [
            {"id": n.id, "kind": n.kind, "layer": n.layer, "index": n.index,
             "weight_bytes": n.weight_bytes, "compute_flops": n.compute_flops,
             "memory_bytes": n.memory_bytes, "activation_frequency": n.activation_frequency,
             "kv_cache": n.kv_cache}
            for n in workload.dag.nodes.values()
        ],
        "edges": [list(e) for e in workload.dag.edges],
        "cases": workload.cases,
        "constraints": {
            "hbm_budget_bytes": machine.hbm_budget_bytes,
            "numa_cpu_ranges": (meta.get("cpu") or {}).get("numa_cpu_ranges"),
            "cpu_cores_available": (meta.get("capacity") or {}).get("cpu_cores_available"),
            "rules": list(plugin.baselines.rules),
        },
        "kernels": {kid: {k: v for k, v in entry.items() if k in ("device", "kinds")}
                    for kid, entry in (plugin.kernels.get("kernels") or {}).items()},
        "feedback": feedback,
    }


def call_scheduler(cmd: str, request: dict[str, Any], timeout_s: float) -> tuple[dict, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(shlex.split(cmd), input=json.dumps(request), capture_output=True,
                              text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise TuningError(f"调度器超时（>{timeout_s}s）") from exc
    except OSError as exc:
        raise TuningError(f"调度器无法启动：{exc}") from exc
    latency_ms = (time.perf_counter() - t0) * 1e3
    if proc.returncode != 0:
        raise TuningError(f"调度器退出码 {proc.returncode}：{proc.stderr.strip()[:300]}")
    try:
        plan = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise TuningError(f"调度器 stdout 不是 JSON：{exc}") from exc
    if not isinstance(plan, dict):
        raise TuningError("调度器输出必须是 JSON object（plan）")
    return plan, latency_ms


def _feedback(round_record: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "round": round_record["round"],
        "verdict": round_record["verdict"],
        "errors": round_record.get("errors", [])[:20],
        "cases": round_record.get("cases", []),
        "plan_scheduler_meta": plan.get("scheduler_meta"),
        "decision_latency_ms": round_record["decision_latency_ms"],
    }


def run_tuning(plugin: Any, backend: Backend, machine: Machine, cmd: str, *, rounds: int = 2,
               timeout_s: float = 120.0, out_dir: Path | None = None) -> dict[str, Any]:
    from akbench.executor import pipeline

    if plugin.spec.kind != "graph":
        raise BenchmarkError(f"{plugin.spec.id} 不是 graph 类，没有调度方案可调")
    if not isinstance(backend, SimBackend):
        raise BenchmarkError("akb tune 目前只接仿真后端（host-sim / mock）")
    out_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="akb-tune-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    feedback = None
    for round_no in range(1, rounds + 1):
        request = build_request(plugin, machine, round_no, feedback)
        plan, latency_ms = call_scheduler(cmd, request, timeout_s)
        rdir = out_dir / f"round{round_no}"
        rdir.mkdir(exist_ok=True)
        plan_path = rdir / "plan.json"
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")
        record: dict[str, Any] = {"round": round_no, "plan": str(plan_path),
                                  "decision_latency_ms": round(latency_ms, 3)}
        errors = plugin.validate_config({"plan": plan}, machine)
        if errors:
            record.update(verdict="rejected", errors=errors[:20], cases=[])
        else:
            run = plugin.run(backend, {"plan": plan, "source": str(plan_path)}, machine,
                             label=f"round{round_no}")
            evaluation = pipeline.run_evaluation(
                plan_path, plugin.workload, machine.metadata, plugin.kernels,
                adapter=backend.adapter(), baselines=plugin.baselines,
                decision_latency_ms=latency_ms, write=False)
            comparison = {c["case_id"]: c for c in
                          run.analysis["tuning_layer"]["cases"]}
            record.update(
                verdict="accepted",
                cases=[{"case_id": c.case_id, "tpot_ms": round(c.median, 4),
                        "baseline_tpot_ms": comparison[c.case_id]["baseline_tpot_ms"],
                        "speedup_vs_reference_baseline": comparison[c.case_id]["speedup"],
                        "stage_ms": c.details.get("stage_ms")}
                       for c in run.cases],
                reference_baseline=plugin.baselines.reference,
                sap=evaluation.score["sap"], plan_score=evaluation.score["plan_score"],
                delay_penalty=evaluation.score["delay_penalty"])
        (rdir / "result.json").write_text(json.dumps(record, ensure_ascii=False, indent=1)
                                          + "\n", encoding="utf-8")
        records.append(record)
        feedback = _feedback(record, plan)

    accepted = [r for r in records if r["verdict"] == "accepted"]
    best = None
    if accepted:
        def mean_speedup(r):
            xs = [c["speedup_vs_reference_baseline"] for c in r["cases"]]
            return sum(xs) / len(xs)
        best = max(accepted, key=mean_speedup)["round"]
    summary = {
        "protocol": PROTOCOL,
        "benchmark": {"id": plugin.spec.id, "version": plugin.spec.version,
                      "definition_sha256": plugin.spec.definition_sha256()},
        "machine": machine.id,
        "backend": backend.name,
        "tier": backend.tier_for(plugin.spec.id),
        "scheduler_cmd": cmd,
        "rounds": records,
        "best_round": best,
        "out_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1)
                                          + "\n", encoding="utf-8")
    return summary
