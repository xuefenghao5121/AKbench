"""S5 analytic 阶段模型：旋钮、约束、并行组、校准，以及不能跑在 mock 上。"""

from __future__ import annotations

import pytest

from akbench.framework import calibration
from akbench.framework.backends import create_backend
from akbench.framework.machine import load_machine
from akbench.framework.plugin import BenchmarkError
from akbench.framework.registry import registry

BENCH = "kv-offload-longctx"


@pytest.fixture(scope="module")
def machine():
    return load_machine("ref-910b_kp920")


@pytest.fixture(scope="module")
def plugin():
    return registry().plugin(BENCH)


def test_default_run_and_parallel_group(plugin, machine) -> None:
    backend = create_backend("host-sim", machine)
    run = plugin.run(backend, plugin.default_config(machine), machine)
    assert run.correctness.ok and run.tier == "simulated"
    assert all(c.median > 0 for c in run.cases)
    case = plugin.cases()[-1]
    _metric, detail = plugin.evaluate_case(case, {}, machine)
    phases = detail["phase_ms"]
    assert detail["group_ms"]["attn"] == pytest.approx(
        max(phases["npu_attn"], phases["cpu_attn"]), abs=1e-3)


def test_knob_constraints_and_expressions(plugin, machine) -> None:
    assert plugin.validate_config({"knobs": {"kv_cpu_fraction": 2}}, machine)
    assert plugin.validate_config({"knobs": {"nope": 1}}, machine)
    assert plugin.validate_config({"knobs": {"kv_cpu_fraction": "0.1"}}, machine)
    tuned = {"knobs": {"kv_cpu_fraction": "max(1/3, 1 - free_hbm / kv_bytes)"}}
    assert plugin.validate_config(tuned, machine) == []
    backend = create_backend("host-sim", machine)
    base = plugin.run(backend, plugin.default_config(machine), machine)
    peak = plugin.run(backend, tuned, machine)
    assert peak.correctness.ok
    assert peak.cases[0].median < base.cases[0].median


def test_mock_cannot_run_analytic(plugin, machine, monkeypatch) -> None:
    monkeypatch.setitem(plugin.spec.backends, "simulated", ["host-sim", "mock"])
    with pytest.raises(BenchmarkError, match="不能运行"):
        plugin.run(create_backend("mock", machine), plugin.default_config(machine), machine)


def test_analytic_calibration_gate(plugin, machine) -> None:
    backend = create_backend("host-sim", machine)
    fit, holdout = calibration.declared_sets(plugin)
    records = []
    for ref in fit + holdout:
        run = plugin.run(backend, calibration.resolve_config(plugin, ref, machine), machine)
        assert run.correctness.ok
        for case in run.cases:
            records.append({"config": ref, "case_id": case.case_id,
                            "samples": [case.median * 1.3 * (1 + 0.002 * i) for i in range(3)]})
    samples = {
        "format": calibration.SAMPLES_FORMAT,
        "benchmark": plugin.spec.id,
        "version": plugin.spec.version,
        "definition_sha256": plugin.spec.definition_sha256(),
        "machine": machine.id,
        "backend": "external-cmd",
        "dimension": plugin.spec.primary_metric.name,
        "records": records,
    }
    record = calibration.fit(plugin, machine, samples)
    assert record["gate"] == "passed", record["gate_reasons"]
    assert record["scale"] == pytest.approx(1.3, rel=0.02)
