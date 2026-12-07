"""S4 软件部分：external-cmd 测量协议、校准导入与校准门、参考值稳定性、指纹回填、eval 入口。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from akbench import cli, doctor
from akbench.framework import calibration
from akbench.framework.backends import BackendError, create_backend
from akbench.framework.machine import load_machine
from akbench.framework.plugin import BenchmarkError
from akbench.framework.registry import load_suite, registry
from akbench.framework.suite import SuiteError, build_reference

ROOT = Path(__file__).resolve().parents[1]
FAKE = f"{sys.executable} {ROOT / 'examples/measure/fake_measure.py'}"
BENCH = "qwen4-dense-decode"


@pytest.fixture(scope="module")
def machine():
    return load_machine("ref-910b_kp920")


@pytest.fixture(scope="module")
def plugin():
    return registry().plugin(BENCH)


@pytest.fixture(scope="module")
def samples(plugin, machine):
    backend = create_backend("external-cmd", machine, measure_cmd=FAKE)
    return calibration.measure(plugin, backend, machine, repeats=3)


def test_spearman_handles_ties() -> None:
    assert calibration.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert calibration.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert calibration._ranks([5, 1, 5, 2]) == [3.5, 1.0, 3.5, 2.0]


def test_external_cmd_samples_cover_declared_sets(samples, plugin) -> None:
    fit, holdout = calibration.declared_sets(plugin)
    assert {r["config"] for r in samples["records"]} == set(fit + holdout)
    assert all(len(r["samples"]) == 3 for r in samples["records"])
    assert samples["definition_sha256"] == plugin.spec.definition_sha256()


def test_fit_recovers_scale_and_passes_gate(samples, plugin, machine) -> None:
    record = calibration.fit(plugin, machine, samples)
    assert record["gate"] == "passed", record["gate_reasons"]
    assert record["scale"] == pytest.approx(1.3, rel=0.01)
    assert record["holdout"]["mape"] < 0.02
    assert record["spearman"]["mean"] >= 0.8

    backend = create_backend("host-sim", machine, calibrations={BENCH: record})
    plain = plugin.run(create_backend("host-sim", machine), plugin.default_config(machine),
                       machine)
    calibrated = plugin.run(backend, plugin.default_config(machine), machine)
    assert calibrated.tier == "calibrated-sim"
    assert calibrated.cases[0].median == pytest.approx(plain.cases[0].median * record["scale"])


def test_scrambled_measurements_fail_gate(samples, plugin, machine) -> None:
    bad = json.loads(json.dumps(samples))
    by_case: dict[str, list[dict]] = {}
    for rec in bad["records"]:
        by_case.setdefault(rec["case_id"], []).append(rec)
    for group in by_case.values():
        values = [r["samples"] for r in group]
        for rec, vals in zip(group, reversed(values)):
            rec["samples"] = vals
    record = calibration.fit(plugin, machine, bad)
    assert record["gate"] == "failed"
    assert any("Spearman" in r or "MAPE" in r for r in record["gate_reasons"])
    with pytest.raises(BackendError, match="未过校准门"):
        create_backend("host-sim", machine, calibrations={BENCH: record})


def test_fit_refuses_mismatched_inputs(samples, plugin, machine) -> None:
    with pytest.raises(calibration.CalibrationError, match="definition_sha256"):
        calibration.fit(plugin, machine, dict(samples, definition_sha256="0" * 64))
    with pytest.raises(calibration.CalibrationError, match="不符"):
        calibration.fit(plugin, load_machine("whatif-kp-ddr2x"), samples)
    no_holdout = dict(samples, records=[r for r in samples["records"] if r["set"] == "fit"])
    record = calibration.fit(plugin, machine, no_holdout)
    assert record["gate"] == "failed" and "无留出集" in record["gate_reasons"][0]


def test_stale_calibration_is_rejected_on_run(samples, plugin, machine) -> None:
    record = dict(calibration.fit(plugin, machine, samples), definition_sha256="f" * 64)
    backend = create_backend("host-sim", machine, calibrations={BENCH: record})
    with pytest.raises(BenchmarkError, match="旧定义"):
        plugin.run(backend, plugin.default_config(machine), machine)


def test_cli_calibrate_roundtrip(tmp_path, capsys) -> None:
    out = tmp_path / "s.json"
    assert cli.main(["calibrate", "measure", BENCH, "--measure-cmd", FAKE, "-o", str(out)]) == 0
    cal = tmp_path / "c.json"
    assert cli.main(["calibrate", "import", str(out), "-o", str(cal)]) == 0
    text = capsys.readouterr().out
    assert "gate        : passed" in text
    assert cli.main(["bench", "run", BENCH, "--calibration", str(cal)]) == 0
    assert "tier=calibrated-sim" in capsys.readouterr().out


def test_external_cmd_correctness_and_samples(plugin, machine, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AKB_FAKE_BAD_CORRECTNESS", "1")
    backend = create_backend("external-cmd", machine, measure_cmd=FAKE)
    run = plugin.run(backend, plugin.default_config(machine), machine, repeats=3)
    assert not run.correctness.ok and "correctness.ok" in run.correctness.errors[0]
    monkeypatch.delenv("AKB_FAKE_BAD_CORRECTNESS")

    bad = tmp_path / "zero.py"
    bad.write_text("import json; print(json.dumps({'samples': [0], "
                   "'correctness': {'ok': True}}))\n", encoding="utf-8")
    backend = create_backend("external-cmd", machine, measure_cmd=f"{sys.executable} {bad}")
    with pytest.raises(BackendError, match="正数样本"):
        plugin.run(backend, plugin.default_config(machine), machine)
    with pytest.raises(BenchmarkError, match="未配置测量命令"):
        plugin.run(create_backend("external-cmd", machine), plugin.default_config(machine),
                   machine)


def test_measured_reference_requires_stable_samples(machine, monkeypatch, tmp_path) -> None:
    suite_file = tmp_path / "s.yaml"
    suite_file.write_text(f"id: s\nversion: '1'\ntitle: t\ndomain: B\nbenchmarks: [{BENCH}]\n"
                          f"reference: {tmp_path / 'ref.json'}\n"
                          "run_rules: {min_repeats_measured: 3, cv_gate: 0.05}\n",
                          encoding="utf-8")
    suite = load_suite(suite_file)
    backend = create_backend("external-cmd", machine, measure_cmd=FAKE)
    ref = build_reference(suite, backend, machine)
    assert ref["provenance"] == "measured"
    monkeypatch.setenv("AKB_FAKE_NOISE", "0.4")
    with pytest.raises(SuiteError, match="CV"):
        build_reference(suite, backend, machine)
    monkeypatch.delenv("AKB_FAKE_NOISE")
    with pytest.raises(SuiteError, match="重复"):
        build_reference(suite, backend, machine, repeats=1)


def test_backfill_from_npu_fingerprint() -> None:
    meta = doctor.load_reference(ROOT / "workloads/metadata/hw-910b_kp920.json")
    report = {
        "captured_at": "2026-12-05T00:00:00+00:00", "host_arch": "aarch64",
        "cpu": {"arch": "aarch64", "model": "Kunpeng-920", "total_cores": 96, "sockets": 2,
                "cores_per_socket": 48, "threads_per_core": 1, "numa_node_count": 4,
                "numa_cpu_ranges": {"node0": "0-23"}},
        "devices": [{"id": 0, "name": "910B3", "health": "OK", "memory_total_mb": 65536},
                    {"id": 1, "name": "910B3", "health": "OK", "memory_total_mb": 65536}],
        "npu": {"driver_version": "24.1.rc2"}, "cann": "8.0.RC3", "degraded": [],
    }
    updated, changes = doctor.backfill(report, meta)
    assert updated["capacity"]["hbm_budget_gib"] == 64
    assert updated["npu"]["count"] == 2 and updated["cpu"]["total_cores"] == 96
    assert updated["software"]["cann_version"] == "8.0.RC3"
    assert updated["provenance"].startswith("measured")
    assert {c["field"] for c in changes} >= {"capacity.hbm_budget_gib", "cpu.total_cores"}
    assert meta["capacity"]["hbm_budget_gib"] == 80


def test_backfill_cli_marks_partial(tmp_path, capsys) -> None:
    out = tmp_path / "hw.json"
    assert cli.main(["doctor", "--backfill",
                     str(ROOT / "workloads/metadata/hw-910b_kp920.json"), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["provenance"].startswith(("measured", "partially measured"))


def test_eval_run_sh_dry_run() -> None:
    proc = subprocess.run(["bash", str(ROOT / "docker/eval/run.sh"), "doctor", "--json"],
                          capture_output=True, text=True, check=True,
                          env=dict(os.environ, AKB_DOCKER_DRY_RUN="1",
                                   AKB_EVAL_IMAGE="akbench/eval:test"))
    assert proc.stdout.startswith("docker run --rm")
    assert "akbench/eval:test doctor --json" in proc.stdout
