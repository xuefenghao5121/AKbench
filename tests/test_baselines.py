"""I4 静态基线生成器测试：输出过 R1–R5、两两 placement 可区分、PD+Linear 分级性质。"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from akbench import baselines
from akbench import plan as plan_mod
from akbench.workload import load_workload

METADATA = Path("workloads/metadata/hw-910b_kp920.json")
KERNELS = Path("kernels/frozen.lock.json")


@pytest.fixture(scope="module")
def workload():
    return load_workload("moe-offload")


@pytest.fixture(scope="module")
def metadata():
    return plan_mod.load_json(METADATA)


@pytest.fixture(scope="module")
def kernels():
    return plan_mod.load_json(KERNELS)


@pytest.fixture(scope="module")
def plans(workload, metadata):
    return {name: baselines.generate(name, workload, metadata) for name in baselines.NAMES}


def _devices(plan: dict) -> dict[str, str]:
    return {item["op_id"]: item["device"] for item in plan["placement"]}


@pytest.mark.parametrize("name", baselines.NAMES)
def test_generated_plan_passes_validator(name, plans, workload, metadata, kernels) -> None:
    report = plan_mod.validate_plan(plans[name], workload, metadata, kernels)
    assert report.ok, (report.syntax_errors[:2], report.semantic_errors[:3])


def test_pairwise_placement_distinct(plans) -> None:
    devices = {name: _devices(plan) for name, plan in plans.items()}
    for a, b in itertools.combinations(baselines.NAMES, 2):
        differing = [op for op in devices[a] if devices[a][op] != devices[b][op]]
        assert differing, f"{a} 与 {b} 的 placement 不可区分"
        assert plans[a]["placement"] != plans[b]["placement"]


def test_pd_offloads_all_experts(plans) -> None:
    devices = _devices(plans["pd"])
    assert all(d == "kunpeng_cpu" for op, d in devices.items() if op.startswith("expert_"))
    assert all(d == "ascend_npu" for op, d in devices.items()
               if not op.startswith("expert_"))


def test_af_offloads_whole_moe_block(plans) -> None:
    devices = _devices(plans["af"])
    assert all(devices[f"attn_{layer}"] == "ascend_npu" for layer in range(52))
    for layer in range(52):
        assert devices[f"router_{layer}"] == "kunpeng_cpu"
        assert devices[f"shared_{layer}"] == "kunpeng_cpu"


def test_pd_linear_keeps_hot_experts_on_npu(plans, workload, metadata) -> None:
    devices = _devices(plans["pd_linear"])
    budget_gib = metadata["capacity"]["hbm_budget_gib"]
    npu_weight = sum(workload.dag.nodes[op].weight_bytes
                     for op, dev in devices.items() if dev == "ascend_npu")
    assert npu_weight <= baselines.pd_linear.HEADROOM * budget_gib * 1024**3
    # 分级单调：任一层 NPU 专家的最低频率 >= CPU 专家的最高频率
    for layer in range(52):
        npu_af = [n.activation_frequency for n in workload.dag.nodes.values()
                  if n.kind == "expert" and n.layer == layer
                  and devices[n.id] == "ascend_npu"]
        cpu_af = [n.activation_frequency for n in workload.dag.nodes.values()
                  if n.kind == "expert" and n.layer == layer
                  and devices[n.id] == "kunpeng_cpu"]
        assert npu_af and cpu_af
        assert min(npu_af) >= max(cpu_af)
    # 与 PD 的区分：确实有专家驻留 NPU
    assert any(d == "ascend_npu" for op, d in devices.items() if op.startswith("expert_"))


def test_pd_linear_is_deterministic(workload, metadata) -> None:
    first = baselines.generate("pd_linear", workload, metadata)
    second = baselines.generate("pd_linear", workload, metadata)
    assert first == second


def test_unknown_baseline_raises(workload, metadata) -> None:
    with pytest.raises(baselines.BaselineError):
        baselines.generate("cold99", workload, metadata)


def test_pd_linear_raises_without_budget(workload) -> None:
    with pytest.raises(baselines.BaselineError):
        baselines.generate("pd_linear", workload, {"capacity": {}})


def test_cli_baseline_gen_writes_validatable_plan(tmp_path: Path,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    from akbench import cli

    out = tmp_path / "pd.json"
    assert cli.main(["baseline", "gen", "pd", "--workload", "moe-offload",
                     "-o", str(out)]) == 0
    captured = capsys.readouterr().out
    assert "validate    : OK（R1–R5 通过）" in captured
    assert "output      : " in captured
    plan = json.loads(out.read_text(encoding="utf-8"))
    assert plan["workload"] == "moe-offload"
    report = plan_mod.validate_file(out, load_workload("moe-offload"))
    assert report.ok
