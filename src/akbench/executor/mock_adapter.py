"""mock 执行器：解析式 roofline 时延模型（workplan I5 T5.2）。

模型（全部 `synthetic: true`，M0 方法回归床，不是性能预测）：

- 逐 token 逐层：每侧时延 = max(字节/带宽, FLOP/算力)（roofline 下界，线性无重叠）
- 字节 = Σ af × (权重读 + 激活 IO)；kv_cache 节点额外读全量 KV cache（随 seq_len 增长）
- CPU↔NPU 交互：同层双端都有算子时激活值往返 2 次，按链路带宽计时
- 利用率 = 实际搬运字节 / (该侧服务时间 × 峰值带宽)，roofline 保证 ≤ 1，
  权重流量占主导时饱和到 1.0
- 输出 = (指令序列, case 种子) 的确定性摘要，只供 golden 校验位走通管线

带宽/算力常数为 constructed 占位（量级参考 910B3 / KP920 公开规格），
T1.6 上靶后按实测标定；G0 前不得把 mock 数字当真机预期。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from akbench.executor import NPU, CaseMetrics, OpCommand, RuntimeOps
from akbench.workload import Workload


@dataclass(frozen=True)
class MockParams:
    """mock 模型常数（全部 constructed；集中一处便于 T1.6 标定与 G0 复核）。"""

    npu_hbm_bw_gbps: float = 400.0
    npu_compute_tops: float = 100.0
    cpu_ddr_bw_gbps: float = 200.0
    cpu_compute_tops: float = 4.0
    link_bw_gbps: float = 32.0


class MockAdapter:
    """RuntimeAdapter 的 mock 实现：无 NPU，纯解析式。"""

    name = "mock"

    def __init__(self, params: MockParams | None = None) -> None:
        self.params = params or MockParams()

    # -- translate ---------------------------------------------------------

    def translate(self, plan: dict[str, Any], workload: Workload,
                  fingerprint: dict[str, Any] | None = None) -> RuntimeOps:
        placement = {item["op_id"]: item for item in plan.get("placement") or []}
        ops: list[OpCommand] = []
        order_index = 0
        for stream in (plan.get("order") or {}).get("streams") or []:
            sid = stream.get("stream_id")
            for op_id in stream.get("ops") or []:
                node = workload.dag.nodes[op_id]
                item = placement[op_id]
                ops.append(OpCommand(
                    op_id=op_id,
                    kind=node.kind,
                    device=item["device"],
                    kernel_id=item.get("kernel_id"),
                    stream_id=sid,
                    layer=node.layer if node.layer is not None else -1,
                    order_index=order_index,
                    activation_frequency=node.activation_frequency,
                    bytes_per_activation=node.memory_bytes,
                    flops_per_activation=node.compute_flops,
                    kv_cache=node.kv_cache,
                ))
                order_index += 1
        return RuntimeOps(
            ops=ops,
            workload_name=workload.name,
            stage=str(plan.get("stage")),
            hidden_size=int(workload.dag.parameters.get("hidden_size", 0)),
            overlap_hints=list((plan.get("order") or {}).get("overlap_hints") or []),
            adapter=self.name,
        )

    # -- execute -----------------------------------------------------------

    def execute(self, ops: RuntimeOps, cases: list[dict[str, Any]],
                fingerprint: dict[str, Any] | None = None) -> list[CaseMetrics]:
        return [self._execute_case(ops, case) for case in cases]

    def _execute_case(self, ops: RuntimeOps, case: dict[str, Any]) -> CaseMetrics:
        p = self.params
        hidden = ops.hidden_size
        seq_len = int(case.get("seq_len", 1))
        batch = int(case.get("batch", 1))

        # 每 op 激活 IO（fp16 in+out）；kv_cache 节点额外全量 KV 读（K+V fp16）
        io_bytes = 4 * hidden * batch
        kv_bytes = 4 * hidden * seq_len * batch

        # 逐层累计每侧期望字节/FLOP（af 加权：激活概率 × 单次激活成本）
        layers: dict[int, dict[str, float]] = {}
        for op in ops.ops:
            slot = layers.setdefault(op.layer, {"npu_bytes": 0.0, "cpu_bytes": 0.0,
                                                "npu_flops": 0.0, "cpu_flops": 0.0})
            side = "npu" if op.device == NPU else "cpu"
            nbytes = op.bytes_per_activation + io_bytes
            if op.kv_cache:
                nbytes += kv_bytes
            slot[f"{side}_bytes"] += op.activation_frequency * nbytes
            slot[f"{side}_flops"] += op.activation_frequency * op.flops_per_activation * batch

        npu_ms = cpu_ms = xfer_ms = 0.0
        npu_bytes_total = cpu_bytes_total = xfer_bytes = 0.0
        crossings = 0
        for layer in sorted(layers):
            slot = layers[layer]
            npu_ms += self._roofline_ms(slot["npu_bytes"], slot["npu_flops"],
                                        p.npu_hbm_bw_gbps, p.npu_compute_tops)
            cpu_ms += self._roofline_ms(slot["cpu_bytes"], slot["cpu_flops"],
                                        p.cpu_ddr_bw_gbps, p.cpu_compute_tops)
            npu_bytes_total += slot["npu_bytes"]
            cpu_bytes_total += slot["cpu_bytes"]
            if slot["npu_bytes"] > 0 and slot["cpu_bytes"] > 0:
                # 激活值往返 2 次（fp16 hidden）
                crossings += 2
                layer_xfer = 4 * hidden * batch
                xfer_bytes += layer_xfer
                xfer_ms += layer_xfer / (p.link_bw_gbps * 1e9) * 1e3

        tpot_ms = npu_ms + cpu_ms + xfer_ms
        tok_s = batch * 1000.0 / tpot_ms if tpot_ms > 0 else float("inf")
        return CaseMetrics(
            case_id=str(case.get("id")),
            seq_len=seq_len,
            batch=batch,
            tok_s=tok_s,
            tpot_ms=tpot_ms,
            ttft_ms=None,  # decode-only：prefill 未建模，M1 真机补
            stage={"npu_ms": npu_ms, "cpu_ms": cpu_ms, "transfer_ms": xfer_ms},
            interaction={
                "crossings": float(crossings),
                "bytes": xfer_bytes,
                "ms": xfer_ms,
                "overlap_masked_ms": 0.0,   # v0 线性执行，overlap 建模留 M1
                "host_callback_ms": 0.0,
            },
            utilization={
                "npu_hbm": self._utilization(npu_bytes_total, npu_ms, p.npu_hbm_bw_gbps),
                "cpu_ddr": self._utilization(cpu_bytes_total, cpu_ms, p.cpu_ddr_bw_gbps),
                "link": self._utilization(xfer_bytes, xfer_ms, p.link_bw_gbps),
            },
            output=self._synthetic_output(ops, case),
        )

    @staticmethod
    def _roofline_ms(nbytes: float, flops: float, bw_gbps: float, tops: float) -> float:
        t_mem = nbytes / (bw_gbps * 1e9) * 1e3
        t_compute = flops / (tops * 1e12) * 1e3
        return max(t_mem, t_compute)

    @staticmethod
    def _utilization(nbytes: float, service_ms: float, bw_gbps: float) -> float:
        if service_ms <= 0 or nbytes <= 0:
            return 0.0
        return min(1.0, nbytes / (service_ms / 1e3 * bw_gbps * 1e9))

    @staticmethod
    def _synthetic_output(ops: RuntimeOps, case: dict[str, Any]) -> list[float]:
        """确定性合成输出：指令序列 + case 种子的 SHA256 摘要 → 4 个 [0,1) 浮点。"""
        seed = str(case.get("seed", case.get("id")))
        order = ",".join(op.op_id for op in ops.ops)
        digest = hashlib.sha256(
            f"{ops.workload_name}|{ops.stage}|{seed}|{order}".encode()).digest()
        return [round(int.from_bytes(digest[i * 8:(i + 1) * 8], "big") / 2**64, 6)
                for i in range(4)]
