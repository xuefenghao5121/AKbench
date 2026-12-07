"""S3 外部调度器子进程协议：两轮闭环、外部计时、拒绝方案的反馈、坏输出。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from akbench import cli
from akbench.framework import tuning
from akbench.framework.backends import create_backend
from akbench.framework.machine import load_machine
from akbench.framework.plugin import BenchmarkError
from akbench.framework.registry import registry

GREEDY = f"{sys.executable} examples/schedulers/greedy_hot.py"


@pytest.fixture(scope="module")
def env():
    machine = load_machine("ref-910b_kp920")
    return registry().plugin("deepseek-v4.1-flash-decode"), create_backend("host-sim",
                                                                           machine), machine


def test_request_is_self_describing(env) -> None:
    plugin, _backend, machine = env
    req = tuning.build_request(plugin, machine, 1, None)
    assert req["protocol"] == "akb-scheduler/0.1"
    assert len(req["nodes"]) == len(plugin.workload.dag.nodes)
    assert req["constraints"]["rules"] == ["R0", "R1", "R2", "R3", "R4", "R5"]
    assert req["kernels"]["cpu_moe_gemv"] == {"device": "kunpeng_cpu",
                                               "kinds": ["expert", "shared_expert"]}
    json.dumps(req)


def test_two_rounds_improve_with_feedback(env, tmp_path) -> None:
    plugin, backend, machine = env
    summary = tuning.run_tuning(plugin, backend, machine, GREEDY, rounds=2, out_dir=tmp_path)
    r1, r2 = summary["rounds"]
    assert r1["verdict"] == r2["verdict"] == "accepted"

    def mean(r):
        return sum(c["speedup_vs_reference_baseline"] for c in r["cases"]) / len(r["cases"])

    assert mean(r2) > mean(r1)
    assert summary["best_round"] == 2
    assert r1["decision_latency_ms"] > 0 and r1["delay_penalty"] >= 0
    assert (tmp_path / "round2" / "plan.json").is_file()
    assert json.loads((tmp_path / "summary.json").read_text())["benchmark"]["definition_sha256"]


def test_rejected_plan_is_fed_back(env, tmp_path) -> None:
    plugin, backend, machine = env
    script = tmp_path / "bad.py"
    log = tmp_path / "seen.jsonl"
    script.write_text(
        "import json, sys\n"
        "req = json.load(sys.stdin)\n"
        f"open({str(log)!r}, 'a').write(json.dumps(req['feedback']) + '\\n')\n"
        "print(json.dumps({'schema_version': '0.1.0', 'workload': req['workload']['name'],\n"
        "  'stage': 'decode', 'placement': [{'op_id': 'attn_0', 'device': 'ascend_npu',\n"
        "  'sharding': 'none'}], 'order': {'streams': [{'stream_id': 's', 'ops':"
        " ['attn_0']}]}}))\n", encoding="utf-8")
    summary = tuning.run_tuning(plugin, backend, machine, f"{sys.executable} {script}",
                                rounds=2, out_dir=tmp_path / "out")
    assert [r["verdict"] for r in summary["rounds"]] == ["rejected", "rejected"]
    assert any("[R5]" in e for e in summary["rounds"][0]["errors"])
    first, second = [json.loads(line) for line in log.read_text().splitlines()]
    assert first is None
    assert second["verdict"] == "rejected" and second["errors"]


def test_non_json_output_raises(env, tmp_path) -> None:
    plugin, backend, machine = env
    with pytest.raises(tuning.TuningError, match="不是 JSON"):
        tuning.run_tuning(plugin, backend, machine, "echo not-json", rounds=1, out_dir=tmp_path)


def test_tune_requires_graph_and_sim_backend(env) -> None:
    plugin, _backend, machine = env
    with pytest.raises(BenchmarkError, match="仿真后端"):
        tuning.run_tuning(plugin, create_backend("cpu-native", machine), machine, GREEDY)


def test_cli_tune(tmp_path: Path, capsys) -> None:
    code = cli.main(["tune", "qwen4-dense-decode", "--scheduler", GREEDY, "--rounds", "2",
                     "-o", str(tmp_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "round 2     : accepted" in out and "bench 外部计时" in out
