"""I3 方案两级校验测试：4 个正例 + 6 个反例，覆盖 R1–R5 与语法。"""

from __future__ import annotations

from pathlib import Path

import pytest

from akbench import cli
from akbench import plan as plan_mod
from akbench.workload import load_workload

EXAMPLES = Path("scheduler-interface/examples")
INVALID = Path("scheduler-interface/examples-invalid")


@pytest.fixture(scope="module")
def workload():
    return load_workload("moe-offload")


@pytest.mark.parametrize("name", ["pd_like", "af_like", "cold50", "cold80"])
def test_valid_examples(name: str, workload) -> None:
    report = plan_mod.validate_file(EXAMPLES / f"{name}.json", workload)
    assert report.ok, report.semantic_errors[:3]


@pytest.mark.parametrize(
    ("name", "rule"),
    [
        ("syntax_error", "syntax"),
        ("over_hbm", "R1"),
        ("bad_affinity", "R2"),
        ("stream_violation", "R3"),
        ("ghost_kernel", "R4"),
        ("missing_op", "R5"),
    ],
)
def test_invalid_examples(name: str, rule: str, workload) -> None:
    report = plan_mod.validate_file(INVALID / f"{name}.json", workload)
    assert not report.ok
    if rule == "syntax":
        assert report.syntax_errors
        assert not report.semantic_errors
    else:
        assert any(rule in e for e in report.semantic_errors)


def test_r1_sums_only_npu_weight(workload) -> None:
    report = plan_mod.validate_file(INVALID / "over_hbm.json", workload)
    assert any("HBM 预算" in e for e in report.semantic_errors)


def test_r2_rejects_out_of_range_affinity(workload) -> None:
    report = plan_mod.validate_file(INVALID / "bad_affinity.json", workload)
    assert any("越出 node0" in e for e in report.semantic_errors)


def test_r3_rejects_cross_stream_order(workload) -> None:
    report = plan_mod.validate_file(INVALID / "stream_violation.json", workload)
    assert any("跨 stream 顺序反了" in e for e in report.semantic_errors)


def test_r4_rejects_ghost_kernel(workload) -> None:
    report = plan_mod.validate_file(INVALID / "ghost_kernel.json", workload)
    assert any("不在冻结清单" in e for e in report.semantic_errors)


def test_r5_rejects_missing_op(workload) -> None:
    report = plan_mod.validate_file(INVALID / "missing_op.json", workload)
    assert any("漏掉" in e for e in report.semantic_errors)


def test_r3_rejects_stream_id_colliding_with_op_id(workload) -> None:
    """stream_id 与 op_id 重名会让顺序映射歧义（I5 复核发现的边角），R3 拒绝。"""
    plan = plan_mod.load_json(EXAMPLES / "pd_like.json")
    plan["order"]["streams"][0]["stream_id"] = "attn_0"
    metadata = plan_mod.load_json(Path("workloads/metadata/hw-910b_kp920.json"))
    kernels = plan_mod.load_json(Path("kernels/frozen.lock.json"))
    report = plan_mod.validate_plan(plan, workload, metadata, kernels)
    assert any("重名" in e for e in report.semantic_errors)


def test_cli_plan_validate(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["plan", "validate", str(EXAMPLES / "pd_like.json")]) == 0
    assert "verdict     : OK" in capsys.readouterr().out
    assert cli.main(["plan", "validate", str(INVALID / "over_hbm.json")]) == 1
    assert "REJECTED" in capsys.readouterr().out
