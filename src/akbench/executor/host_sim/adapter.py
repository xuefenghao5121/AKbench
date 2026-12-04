"""HostSimAdapter（docs/host-sim.md §3/§6）。

- translate：复用 MockAdapter 的指令物化（RuntimeOps 与 mock 严格同源），
  并预建主机段需要的 HostOp 上下文（权重 TensorSpec、affinity 原文）。
- execute：dispatch/recycle 主机流程真实执行并 perf_counter 计时（重复取中位），
  设备段走 events.build_timeline 虚拟时钟，仿真确定性、不重复。
"""

from __future__ import annotations

import json
import statistics
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from akbench.executor import CaseMetrics, RuntimeOps
from akbench.executor.host_sim.events import build_timeline
from akbench.executor.host_sim.params import HostSimParams
from akbench.executor.host_sim.tensors import (
    DEVICE,
    HOST,
    IN_TRANSIT,
    BufferRef,
    TensorSpec,
    activation_spec,
    kv_spec,
    parse_affinity,
    weight_spec,
)
from akbench.executor.mock_adapter import MockAdapter


@dataclass(frozen=True)
class HostOp:
    op_id: str
    kind: str
    device: str
    stream_id: str
    layer: int
    kernel_id: str | None
    affinity: str | None
    weight: TensorSpec


@dataclass
class _PlanContext:
    host_ops: list[HostOp]
    overlap_hints: int


def _median(values: list[float]) -> float:
    return statistics.median(values)


def _cv(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = statistics.mean(values)
    if mean <= 0:
        return 0.0
    return statistics.stdev(values) / mean


class HostSimAdapter:
    """RuntimeAdapter 的 host-sim 实现：主机实测 + 设备仿真。"""

    name = "host-sim"

    def __init__(self, params: HostSimParams | None = None,
                 trace_dir: Path | None = None) -> None:
        self.params = params or HostSimParams()
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self._mock = MockAdapter()
        self._ctx: dict[int, _PlanContext] = {}

    # -- translate ---------------------------------------------------------

    def translate(self, plan: dict[str, Any], workload,
                  fingerprint: dict[str, Any] | None = None) -> RuntimeOps:
        ops = self._mock.translate(plan, workload, fingerprint)
        host_ops: list[HostOp] = []
        placement = {item["op_id"]: item for item in plan.get("placement") or []}
        for op in ops.ops:
            item = placement[op.op_id]
            host_ops.append(HostOp(
                op_id=op.op_id, kind=op.kind, device=op.device,
                stream_id=op.stream_id, layer=op.layer, kernel_id=op.kernel_id,
                affinity=item.get("cpu_affinity"),
                weight=weight_spec(workload.dag.nodes[op.op_id]),
            ))
        hints = len((plan.get("order") or {}).get("overlap_hints") or [])
        ctx = _PlanContext(host_ops=host_ops, overlap_hints=hints)
        self._ctx[id(ops)] = ctx
        return ops

    # -- execute -----------------------------------------------------------

    def execute(self, ops: RuntimeOps, cases: list[dict[str, Any]],
                fingerprint: dict[str, Any] | None = None) -> list[CaseMetrics]:
        ctx = self._ctx.get(id(ops))
        if ctx is None:
            # 库直接调用方未走 translate：给一个无权重规格的最小上下文
            ctx = _PlanContext(host_ops=[], overlap_hints=0)
        traces: dict[str, list[dict[str, Any]]] = {}
        metrics: list[CaseMetrics] = []
        for case in cases:
            metrics.append(self._execute_case(ops, ctx, case, traces))
        if self.trace_dir is not None:
            trace_path = self._write_trace(traces)
            for m in metrics:
                m.trace_path = trace_path
        return metrics

    # -- 单 case -----------------------------------------------------------

    def _dispatch(self, ctx: _PlanContext, ops: RuntimeOps, case: dict) -> dict[str, Any]:
        """下发前主机流程：激活规格 → 按流入队 → affinity 应用 → staging 描述。"""
        hidden = ops.hidden_size
        batch = int(case.get("batch", 1))
        seq_len = int(case.get("seq_len", 1))
        act = activation_spec(hidden, batch)
        kv = kv_spec(hidden, seq_len, batch)
        queues: dict[str, list[HostOp]] = {}
        affinities = []
        for hop in ctx.host_ops:
            queues.setdefault(hop.stream_id, []).append(hop)
            if hop.affinity is not None:
                affinities.append(parse_affinity(hop.affinity))
        # 跨设备 staging：同层双端各两个 BufferRef（往返），仅元数据状态迁移
        npu_layers = {hop.layer for hop in ctx.host_ops if hop.device == "ascend_npu"}
        cpu_layers = {hop.layer for hop in ctx.host_ops if hop.device == "kunpeng_cpu"}
        staging: list[BufferRef] = []
        for layer in sorted(npu_layers & cpu_layers):
            for _ in range(2):
                staging.append(BufferRef(act, IN_TRANSIT,
                                         transfer_event_id=f"link_l{layer}"))
        return {"queues": queues, "affinities": affinities, "staging": staging,
                "activation": act, "kv": kv}

    def _recycle(self, timeline, ctx: _PlanContext) -> dict[str, Any]:
        """回收后主机流程：完成事件出队 → BufferRef 状态迁移 → 输出装配位。"""
        completed: list[str] = []
        locations: list[str] = []
        for event in timeline.events:
            completed.append(event.event_id)
            if event.kind == "transfer":
                locations.append(DEVICE)
        # 权重缓冲按放置侧装配（元数据核对，不搬数据）
        assembled = [BufferRef(hop.weight, HOST if hop.device == "kunpeng_cpu"
                               else DEVICE) for hop in ctx.host_ops]
        return {"completed": completed, "locations": locations,
                "assembled": assembled, "assembled_count": len(assembled)}

    def _execute_case(self, ops: RuntimeOps, ctx: _PlanContext, case: dict,
                      traces: dict[str, list[dict]]) -> CaseMetrics:
        repeats = max(1, self.params.host_repeat)
        dispatch_samples: list[float] = []
        recycle_samples: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            self._dispatch(ctx, ops, case)
            dispatch_samples.append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        timeline = build_timeline(ops, case, self.params, ctx.overlap_hints)
        simulate_wall_ms = (time.perf_counter() - t0) * 1e3

        for _ in range(repeats):
            t0 = time.perf_counter()
            self._recycle(timeline, ctx)
            recycle_samples.append((time.perf_counter() - t0) * 1e3)

        totals = [d + r for d, r in zip(dispatch_samples, recycle_samples)]
        host_measured = {
            "dispatch_ms": round(_median(dispatch_samples), 6),
            "recycle_ms": round(_median(recycle_samples), 6),
            "simulate_wall_ms": round(simulate_wall_ms, 6),
            "host_total_ms": round(_median(totals), 6),
            "cv": round(_cv(totals), 6),
            "repeats": repeats,
            "provenance": "measured (wall clock)",
        }
        device_simulated = dict(timeline.device_simulated)
        device_simulated["provenance"] = "simulated (analytical roofline)"
        traces[str(case.get("id"))] = [
            {"event_id": e.event_id, "kind": e.kind, "op_id": e.op_id,
             "stream_id": e.stream_id, "start_ms": round(e.start_ms, 6),
             "duration_ms": round(e.duration_ms, 6), "device": e.device}
            for e in timeline.events
        ]
        return CaseMetrics(
            case_id=str(case.get("id")),
            seq_len=int(case.get("seq_len", 1)),
            batch=int(case.get("batch", 1)),
            tok_s=timeline.tok_s,
            tpot_ms=timeline.tpot_ms,
            ttft_ms=None,
            stage=timeline.stage,
            interaction=timeline.interaction,
            utilization=timeline.utilization,
            output=MockAdapter._synthetic_output(ops, case),
            host_measured=host_measured,
            device_simulated=device_simulated,
        )

    def _write_trace(self, traces: dict[str, list[dict]]) -> str:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        path = self.trace_dir / f"akb_trace_{ts}_{uuid.uuid4().hex[:6]}.json"
        path.write_text(json.dumps(
            {"adapter": self.name, "params": self.params.as_dict(), "cases": traces},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return str(path)
