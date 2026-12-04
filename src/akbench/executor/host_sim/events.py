"""虚拟时钟事件引擎（docs/host-sim.md §5）。

逐 op 计算 roofline 时延并推入按 stream 组织的时间线；同 (layer, side) 的
逐 op 事件按各自 roofline 占比分配该侧包络时长，包络公式与 MockAdapter 完全
一致（max(Σ字节/带宽, ΣFLOP/算力)），因此关闭 overlap 时逐层聚合值与 mock
严格对齐（见 tests/test_host_sim.py 的对齐测试）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from akbench.executor import NPU, RuntimeOps
from akbench.executor.host_sim.params import HostSimParams

COMPUTE = "compute"
TRANSFER = "transfer"
LINK = "link"


@dataclass(frozen=True)
class SimEvent:
    event_id: str
    kind: str
    op_id: str | None
    stream_id: str
    start_ms: float
    duration_ms: float
    device: str


@dataclass
class Timeline:
    events: list[SimEvent]
    streams: dict[str, list[SimEvent]]
    stage: dict[str, float]
    interaction: dict[str, float]
    utilization: dict[str, float]
    tpot_ms: float
    tok_s: float
    overlap_modeled: bool
    provisional: bool
    device_simulated: dict[str, object] = field(default_factory=dict)


@dataclass
class _Slot:
    layer: int
    side: str
    bytes_total: float = 0.0
    flops_total: float = 0.0
    raw: list[tuple[object, float, float, float]] = field(default_factory=list)
    # raw 条目：(OpCommand, 加权字节, 加权 FLOP, 单 op roofline ms)


def _roofline_ms(nbytes: float, flops: float, bw_gbps: float, tops: float) -> float:
    t_mem = nbytes / (bw_gbps * 1e9) * 1e3
    t_compute = flops / (tops * 1e12) * 1e3
    return max(t_mem, t_compute)


def _utilization(nbytes: float, service_ms: float, bw_gbps: float) -> float:
    if service_ms <= 0 or nbytes <= 0:
        return 0.0
    return min(1.0, nbytes / (service_ms / 1e3 * bw_gbps * 1e9))


def build_timeline(ops: RuntimeOps, case: dict, params: HostSimParams,
                   overlap_hints: int = 0) -> Timeline:
    hidden = ops.hidden_size
    seq_len = int(case.get("seq_len", 1))
    batch = int(case.get("batch", 1))
    io_bytes = 4 * hidden * batch
    kv_bytes = 4 * hidden * seq_len * batch

    side_const: dict[str, tuple[float, float]] = {
        NPU: (params.npu_hbm_bw_gbps, params.npu_compute_tops),
        "kunpeng_cpu": (params.cpu_ddr_bw_gbps, params.cpu_compute_tops),
    }

    # 1) 逐 op 记账，按 (layer, side) 分槽
    slots: dict[tuple[int, str], _Slot] = {}
    for op in ops.ops:
        key = (op.layer, op.device)
        slot = slots.setdefault(key, _Slot(op.layer, op.device))
        bw, tops = side_const[op.device]
        nbytes = op.bytes_per_activation + io_bytes
        if op.kind == "attention":
            nbytes += kv_bytes
        nbytes *= op.activation_frequency
        flops = op.flops_per_activation * op.activation_frequency * batch
        raw_ms = _roofline_ms(nbytes, flops, bw, tops)
        slot.bytes_total += nbytes
        slot.flops_total += flops
        slot.raw.append((op, nbytes, flops, raw_ms))

    layers = sorted({layer for layer, _ in slots})
    events: list[SimEvent] = []
    streams: dict[str, list[SimEvent]] = {}
    npu_ms = cpu_ms = xfer_ms = 0.0
    npu_bytes = cpu_bytes = xfer_bytes = 0.0
    crossings = 0
    overlap_masked = 0.0
    seq = 0

    def emit(kind: str, op_id: str | None, stream_id: str, start: float,
             duration: float, device: str) -> None:
        nonlocal seq
        event = SimEvent(f"e{seq:06d}", kind, op_id, stream_id, start, duration, device)
        seq += 1
        events.append(event)
        streams.setdefault(stream_id, []).append(event)

    # 有序模式用单一时钟；overlap 模式按设备/链路分别推进，clock 兼作全局虚拟时间
    clock = 0.0
    npu_clock = cpu_clock = link_clock = 0.0

    for layer in layers:
        vt_layer = clock
        npu_slot = slots.get((layer, NPU))
        cpu_slot = slots.get((layer, "kunpeng_cpu"))
        layer_env_npu = layer_env_cpu = 0.0

        for slot, env_target in ((npu_slot, "npu"), (cpu_slot, "cpu")):
            if slot is None:
                continue
            bw, tops = side_const[slot.side]
            envelope = _roofline_ms(slot.bytes_total, slot.flops_total, bw, tops)
            raw_sum = sum(item[3] for item in slot.raw)
            if env_target == "npu":
                layer_env_npu = envelope
                npu_ms += envelope
                npu_bytes += slot.bytes_total
            else:
                layer_env_cpu = envelope
                cpu_ms += envelope
                cpu_bytes += slot.bytes_total
            for op, _nb, _fl, raw_ms in slot.raw:
                duration = envelope * raw_ms / raw_sum if raw_sum > 0 else 0.0
                if params.overlap_enabled:
                    start = npu_clock if slot.side == NPU else cpu_clock
                else:
                    start = clock
                    clock += duration
                emit(COMPUTE, op.op_id, op.stream_id, start, duration, op.device)
            if params.overlap_enabled:
                if slot.side == NPU:
                    npu_clock += envelope
                else:
                    cpu_clock += envelope

        dual = npu_slot is not None and cpu_slot is not None
        layer_xfer_ms = 0.0
        if dual:
            crossings += 2
            layer_xfer_bytes = 4 * hidden * batch
            xfer_bytes += layer_xfer_bytes
            layer_xfer_ms = layer_xfer_bytes / (params.link_bw_gbps * 1e9) * 1e3
            xfer_ms += layer_xfer_ms
            per_event_ms = layer_xfer_ms / 2
            for _half in range(2):
                if params.overlap_enabled:
                    # provisional：传输在层起点与对侧 compute 并行，link 流独立成线
                    start = max(link_clock, vt_layer)
                    link_clock = start + per_event_ms
                else:
                    start = clock
                    clock += per_event_ms
                emit(TRANSFER, None, f"link_l{layer}", start, per_event_ms, LINK)
            if params.overlap_enabled:
                parallel = max(layer_env_npu, layer_env_cpu)
                overlap_masked += min(layer_xfer_ms, parallel)

        if params.overlap_enabled:
            parallel = max(layer_env_npu, layer_env_cpu)
            clock = vt_layer + parallel + max(0.0, layer_xfer_ms - parallel)

    tpot = clock if params.overlap_enabled else npu_ms + cpu_ms + xfer_ms
    tok_s = batch * 1000.0 / tpot if tpot > 0 else float("inf")

    utilization = {
        "npu_hbm": _utilization(npu_bytes, npu_ms, params.npu_hbm_bw_gbps),
        "cpu_ddr": _utilization(cpu_bytes, cpu_ms, params.cpu_ddr_bw_gbps),
        "link": _utilization(xfer_bytes, xfer_ms, params.link_bw_gbps),
    }
    stage = {"npu_ms": npu_ms, "cpu_ms": cpu_ms, "transfer_ms": xfer_ms}
    interaction = {
        "crossings": float(crossings),
        "bytes": xfer_bytes,
        "ms": xfer_ms,
        "overlap_masked_ms": overlap_masked,
        "host_callback_ms": 0.0,
    }
    compute_events = sum(1 for e in events if e.kind == COMPUTE)
    transfer_events = sum(1 for e in events if e.kind == TRANSFER)
    device_simulated = {
        "compute_events": compute_events,
        "transfer_events": transfer_events,
        "callback_events": 0,
        "overlap_enabled": params.overlap_enabled,
        "provisional": params.overlap_enabled,
        "overlap_hints_received": overlap_hints,
        "fallback_events": 0,
    }
    return Timeline(
        events=events, streams=streams, stage=stage, interaction=interaction,
        utilization=utilization, tpot_ms=tpot, tok_s=tok_s,
        overlap_modeled=params.overlap_enabled,
        provisional=params.overlap_enabled,
        device_simulated=device_simulated,
    )
