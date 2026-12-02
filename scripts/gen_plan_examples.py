"""生成 I3 的 4 个正例 / 6 个反例方案（开发辅助，产物是 plan JSON）。

例子使用完整 moe-offload DAG，因此文件较大；它们用于校验器验收和 I4 基线雏形。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from akbench.workload import load_workload

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "scheduler-interface" / "examples"
INVALID = ROOT / "scheduler-interface" / "examples-invalid"


def kernel_for(node, device: str) -> str:
    if device == "kunpeng_cpu":
        if node.kind in ("attention", "router"):
            return "cpu_attn"
        return "cpu_moe_gemv"
    if node.kind == "attention":
        return "npu_attn_w4"
    if node.kind == "router":
        return "npu_router_w4"
    return "npu_expert_w4"


def build(variant: str, workload) -> dict:
    w = workload
    params = w.dag.parameters
    experts = int(params["num_experts"])
    placement = []
    for node in w.dag.nodes.values():
        if variant == "pd_like":
            cpu = node.kind == "expert"
        elif variant == "af_like":
            cpu = node.kind in ("expert", "shared_expert")
        elif variant == "cold50":
            cpu = node.kind == "expert" and node.expert is not None and node.expert < experts // 2
        elif variant == "cold80":
            cpu = node.kind == "expert" and node.expert is not None and node.expert < (experts * 4) // 5
        else:
            raise ValueError(variant)
        device = "kunpeng_cpu" if cpu else "ascend_npu"
        item = {
            "op_id": node.id,
            "device": device,
            "sharding": "none",
            "kernel_id": kernel_for(node, device),
        }
        if cpu:
            numa = node.layer % 8
            item["cpu_affinity"] = f"numa{numa}-cores{numa * 16}-{numa * 16 + 15}"
        placement.append(item)

    # 每层 npu 流 + cpu 流；数组顺序就是跨 stream 的先后。
    streams = []
    for layer in range(int(params["num_layers"])):
        for dev in ("ascend_npu", "kunpeng_cpu"):
            ops = [p["op_id"] for p in placement
                   if p["device"] == dev and p["op_id"].split("_")[0] in
                   ("attn", "router", "shared", "expert")
                   and _layer_of(p["op_id"]) == layer]
            if ops:
                streams.append({"stream_id": f"l{layer}_{dev.split('_')[0]}", "ops": ops})
    return {
        "schema_version": "0.1.0",
        "workload": w.name,
        "stage": "decode",
        "placement": placement,
        "order": {"streams": streams, "overlap_hints": []},
        "scheduler_meta": {"decision_latency_ms": None, "far_focus_steps": None},
    }


def _layer_of(op_id: str) -> int:
    # attn_12 / router_12 / shared_12 / expert_12_3
    return int(op_id.split("_")[1])


def main() -> None:
    w = load_workload("moe-offload")
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    INVALID.mkdir(parents=True, exist_ok=True)
    plans = {}
    for name in ("pd_like", "af_like", "cold50", "cold80"):
        p = build(name, w)
        plans[name] = p
        (EXAMPLES / f"{name}.json").write_text(
            json.dumps(p, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 1) 语法错误：stage 非法
    p = copy.deepcopy(plans["pd_like"])
    p["stage"] = "prefill"
    (INVALID / "syntax_error.json").write_text(
        json.dumps(p, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")

    # 2) 超 HBM：所有专家放 NPU
    p = copy.deepcopy(plans["pd_like"])
    for item in p["placement"]:
        if item["op_id"].startswith("expert_"):
            item["device"] = "ascend_npu"
            item["kernel_id"] = "npu_expert_w4"
            item.pop("cpu_affinity", None)
    (INVALID / "over_hbm.json").write_text(
        json.dumps(p, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")

    # 3) affinity 越界
    p = copy.deepcopy(plans["pd_like"])
    for item in p["placement"]:
        if item["device"] == "kunpeng_cpu":
            item["cpu_affinity"] = "numa0-cores0-999"
            break
    (INVALID / "bad_affinity.json").write_text(
        json.dumps(p, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")

    # 4) stream 顺序反了：把第一层 cpu 流放到 npu 流之前
    p = copy.deepcopy(plans["pd_like"])
    p["order"]["streams"][0], p["order"]["streams"][1] = (
        p["order"]["streams"][1], p["order"]["streams"][0])
    (INVALID / "stream_violation.json").write_text(
        json.dumps(p, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")

    # 5) 幽灵 kernel
    p = copy.deepcopy(plans["pd_like"])
    p["placement"][0]["kernel_id"] = "ghost_kernel"
    (INVALID / "ghost_kernel.json").write_text(
        json.dumps(p, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")

    # 6) 漏 placement
    p = copy.deepcopy(plans["pd_like"])
    p["placement"] = p["placement"][1:]
    (INVALID / "missing_op.json").write_text(
        json.dumps(p, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
