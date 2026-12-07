"""S5 akb-agentic：摘要与并行度无关、golden 门槛、三个套件里它单独用 cpu-native 出分。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from akbench import cli, doctor
from akbench.framework.backends import create_backend
from akbench.framework.machine import load_machine
from akbench.framework.registry import load_suite, registry
from akbench.framework.suite import run_suite

ROOT_BENCH = "agentic-toolchain"


@pytest.fixture(scope="module")
def machine():
    return load_machine("ci-x86_4c")


@pytest.fixture(scope="module")
def plugin():
    return registry().plugin(ROOT_BENCH)


def test_ci_machine_metadata_matches_schema() -> None:
    doctor.load_reference(Path("workloads/metadata/hw-ci-x86_4c.json"))
    machine = load_machine("ci-x86_4c")
    assert machine.placeholder and machine.cpu_cores == 4
    assert machine.metadata["npu"]["count"] == 0


def test_digest_ignores_workers_and_matches_golden(plugin, machine) -> None:
    base = plugin.default_config(machine)
    serial = plugin.named_config("serial", machine)
    for case in plugin.cases():
        assert plugin.digest(case, base) == plugin.digest(case, serial)
    run = plugin.run(create_backend("cpu-native", machine), base, machine, repeats=1)
    assert run.correctness.ok and run.tier == "measured"
    golden = json.loads((plugin.spec.root / "golden.json").read_text(encoding="utf-8"))
    assert {c.case_id: c.details["digest"] for c in run.cases} == golden["cases"]


def test_workers_out_of_range_rejected(plugin, machine) -> None:
    assert plugin.validate_config({"knobs": {"workers": 0}}, machine)
    assert plugin.validate_config({"knobs": {"workers": 1.5}}, machine)
    assert plugin.validate_config({"knobs": {"workers": 4}}, machine) == []


def test_golden_mismatch_fails(plugin, machine, monkeypatch) -> None:
    good = json.loads((plugin.spec.root / "golden.json").read_text(encoding="utf-8"))
    bad = dict(good, cases=dict(good["cases"], fanout32="0" * 64))
    monkeypatch.setattr(
        plugin, "_golden", lambda: {str(k): str(v) for k, v in bad["cases"].items()})
    run = plugin.run(create_backend("cpu-native", machine), plugin.default_config(machine),
                     machine, repeats=1)
    assert not run.correctness.ok
    assert any("fanout32" in err for err in run.correctness.errors)


def test_more_workers_is_faster_on_this_host(plugin, machine) -> None:
    if (os.cpu_count() or 1) < 4:
        pytest.skip("需要至少 4 个核才能看出进程池加速")
    backend = create_backend("cpu-native", machine)
    base = plugin.run(backend, plugin.default_config(machine), machine, repeats=1)
    serial = plugin.run(backend, plugin.named_config("serial", machine), machine, repeats=1)
    assert all(s.median > b.median * 1.4 for b, s in zip(base.cases, serial.cases))


def test_agentic_suite_scores(machine) -> None:
    suite = load_suite("akb-agentic")
    result = run_suite(suite, create_backend("cpu-native", machine), machine,
                       repeats=1, fingerprint={"host": "ci"})
    assert result["valid"] and result["tier"] == "measured"
    assert result["score_class"] == "estimate"
    assert any("placeholder" in r for r in result["reasons"])
    assert {e["id"] for e in result["benchmarks"]} == set(suite.benchmarks)
    assert all(e["base"]["ratio"] and e["base"]["ratio"] > 0 for e in result["benchmarks"])


def test_cli_golden_and_bench_run(capsys) -> None:
    assert cli.main(["bench", "run", "agentic-rag", "--backend", "cpu-native",
                     "--machine", "ci-x86_4c", "--repeats", "1"]) == 0
    assert "correctness : OK" in capsys.readouterr().out
