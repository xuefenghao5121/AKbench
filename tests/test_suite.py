"""S2 套件计分：参考机比值、几何平均、base/peak、来源分级、参考值过期检测。"""

from __future__ import annotations

import json
import shutil

import pytest

from akbench import cli
from akbench.framework import scorecard
from akbench.framework import suite as suite_mod
from akbench.framework.backends import create_backend
from akbench.framework.machine import load_machine
from akbench.framework.registry import load_suite, registry
from akbench.framework.spec import MetricSpec


def test_geomean_and_ratio_direction() -> None:
    assert scorecard.geomean([2.0, 8.0]) == pytest.approx(4.0)
    lower = MetricSpec("tpot_ms", "ms", "lower")
    higher = MetricSpec("tok_s", "tok/s", "higher")
    assert lower.ratio(reference=10.0, measured=5.0) == 2.0
    assert higher.ratio(reference=10.0, measured=5.0) == 0.5
    with pytest.raises(ValueError):
        scorecard.geomean([1.0, 0.0])


def test_lowest_tier_and_classification() -> None:
    assert scorecard.lowest_tier(["measured", "calibrated-sim"]) == "calibrated-sim"
    ref = {"provenance": "measured", "placeholder": False}
    cls, reasons = scorecard.classify(valid=True, tier="measured", reference=ref,
                                      estimate_reasons=[], has_fingerprint=True)
    assert (cls, reasons) == ("official-candidate", [])
    cls, reasons = scorecard.classify(valid=True, tier="measured", reference=ref,
                                      estimate_reasons=["x: CV 0.09 > 0.05"],
                                      has_fingerprint=True)
    assert cls == "estimate" and reasons == ["x: CV 0.09 > 0.05"]
    assert scorecard.classify(valid=False, tier="measured", reference=ref,
                              estimate_reasons=[], has_fingerprint=True)[0] == "invalid"


def test_measured_run_checks_repeats_and_cv() -> None:
    run = {"benchmark": "b", "tier": "measured", "correctness": {"ok": True, "basis": ""},
           "cases": [{"case_id": "c1", "samples": [10.0, 10.1]},
                     {"case_id": "c2", "samples": [10.0, 13.0, 7.0]}]}
    checks = scorecard.run_checks(run, min_repeats_measured=3, cv_gate=0.05)
    assert any("重复 2 次" in r for r in checks["estimate"])
    assert any("c2: CV" in r for r in checks["estimate"])
    assert not checks["invalid"]


@pytest.fixture(scope="module")
def infer():
    return load_suite("akb-infer")


@pytest.fixture(scope="module")
def ref_machine():
    return load_machine("ref-910b_kp920")


def test_qwen_plugin_loads_from_benchmark_dir_file() -> None:
    plugin = registry().plugin("qwen4-dense-decode")
    assert plugin.baselines.names == ("capacity_fill", "mlp_offload", "attn_offload")
    assert type(plugin).__module__ == "akbench.plugins.graph"
    assert plugin.workload.dag.kind_counts() == {"attention": 64, "mlp": 64}


def test_committed_reference_is_current(infer) -> None:
    ref = suite_mod.load_reference(infer)
    assert suite_mod.reference_problems(infer, ref) == []
    assert ref["provenance"] == "simulated" and ref["placeholder"] is True


def test_stale_reference_is_detected(infer) -> None:
    ref = json.loads(json.dumps(suite_mod.load_reference(infer)))
    ref["benchmarks"]["qwen4-dense-decode"]["definition_sha256"] = "0" * 64
    problems = suite_mod.reference_problems(infer, ref)
    assert any("qwen4-dense-decode 定义已变" in p for p in problems)


def test_reference_machine_scores_one(infer, ref_machine) -> None:
    backend = create_backend("host-sim", ref_machine)
    result = suite_mod.run_suite(infer, backend, ref_machine, fingerprint={"x": 1})
    assert result["valid"] and result["tier"] == "simulated"
    assert result["scores"]["base"] == pytest.approx(1.0, abs=1e-6)
    assert result["score_class"] == "estimate"
    assert any("simulated" in r for r in result["reasons"])


def test_whatif_ddr_attribution(infer) -> None:
    """DDR 带宽翻倍：专家 offload 与长上下文 KV 卸载变快；纯 NPU 的 dense 和默认预填充不动。"""
    machine = load_machine("whatif-kp-ddr2x")
    result = suite_mod.run_suite(infer, create_backend("host-sim", machine), machine)
    ratios = {e["id"]: e["base"]["ratio"] for e in result["benchmarks"]}
    assert ratios["deepseek-v4.1-flash-decode"] > 1.05
    assert ratios["kv-offload-longctx"] > 1.05
    assert ratios["qwen4-dense-decode"] == pytest.approx(1.0, abs=1e-6)
    assert ratios["prefill-mixed"] == pytest.approx(1.0, abs=1e-6)
    assert result["scores"]["base"] == pytest.approx(scorecard.geomean(ratios.values()), rel=1e-9)


def test_peak_config_scored_and_invalid_peak_rejected(infer, ref_machine, tmp_path) -> None:
    peak = tmp_path / "peak"
    peak.mkdir()
    shutil.copy("scheduler-interface/examples/cold50.json",
                peak / "deepseek-v4.1-flash-decode.json")
    backend = create_backend("host-sim", ref_machine)
    result = suite_mod.run_suite(infer, backend, ref_machine, peak_dir=peak)
    entry = {e["id"]: e for e in result["benchmarks"]}
    assert entry["deepseek-v4.1-flash-decode"]["peak"]["ratio"] < 1.0
    assert entry["qwen4-dense-decode"]["peak"] is None
    assert result["scores"]["peak"] < result["scores"]["base"]

    shutil.copy("scheduler-interface/examples-invalid/over_hbm.json",
                peak / "deepseek-v4.1-flash-decode.json")
    bad = suite_mod.run_suite(infer, backend, ref_machine, peak_dir=peak)
    assert not bad["valid"] and bad["score_class"] == "invalid"
    assert bad["scores"] == {"base": None, "peak": None}
    assert any("[R1]" in r for r in bad["invalid_reasons"])


def test_cli_suite_run_writes_package(tmp_path, capsys) -> None:
    code = cli.main(["suite", "run", "akb-infer", "--backend", "host-sim", "-o",
                     str(tmp_path), "--no-fingerprint"])
    assert code == 0
    out = capsys.readouterr().out
    assert "score base  : 1.0000" in out and "class       : estimate" in out
    [pkg] = list(tmp_path.iterdir())
    assert {p.name for p in pkg.iterdir()} == {"result.json", "report.md", "configs",
                                               "SHA256SUMS"}
    assert "AKbench 套件结果" in (pkg / "report.md").read_text(encoding="utf-8")


def test_cli_bench_list_and_run(capsys) -> None:
    assert cli.main(["bench", "list"]) == 0
    out = capsys.readouterr().out
    assert "deepseek-v4.1-flash-decode" in out and "qwen4-dense-decode" in out
    assert cli.main(["bench", "run", "qwen4-dense-decode", "--backend", "mock"]) == 0
    assert "tier=simulated" in capsys.readouterr().out


def test_unsupported_backend_is_reported(capsys) -> None:
    assert cli.main(["bench", "run", "qwen4-dense-decode", "--backend", "cpu-native"]) == 1
    assert "不支持后端 cpu-native" in capsys.readouterr().err


def test_three_suites_score_independently(ref_machine) -> None:
    infer, train = load_suite("akb-infer"), load_suite("akb-train")
    assert set(infer.benchmarks).isdisjoint(train.benchmarks)
    backend = create_backend("host-sim", ref_machine)
    for suite in (infer, train):
        result = suite_mod.run_suite(suite, backend, ref_machine, fingerprint={"x": 1})
        assert result["valid"] and result["scores"]["base"] == pytest.approx(1.0, abs=1e-6)
        assert {e["id"] for e in result["benchmarks"]} == set(suite.benchmarks)


def test_whatif_ddr_moves_train_step_not_rollout() -> None:
    """训练步的优化器在 CPU 上吃 DDR；RL 迭代的时间几乎全在 NPU rollout 上。"""
    suite = load_suite("akb-train")
    machine = load_machine("whatif-kp-ddr2x")
    result = suite_mod.run_suite(suite, create_backend("host-sim", machine), machine)
    ratios = {e["id"]: e["base"]["ratio"] for e in result["benchmarks"]}
    assert ratios["train-step-moe"] > 1.1
    assert ratios["rl-rollout-switch"] == pytest.approx(1.0, abs=2e-3)
    assert result["scores"]["base"] == pytest.approx(scorecard.geomean(ratios.values()), rel=1e-9)
