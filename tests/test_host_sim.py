"""I5.5 host-sim 适配层测试（docs/host-sim.md）。

覆盖：张量元数据推导、亲和解析、事件序不变量、与 mock 的严格数值对齐、
主机段实测分栏、确定性、overlap provisional 开关、CLI 互斥、管线与 trace。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from akbench.cli import main
from akbench.executor.host_sim import (
    AffinityHint,
    HostSimAdapter,
    HostSimParams,
    TensorSpec,
    build_timeline,
)
from akbench.executor.host_sim import tensors as T
from akbench.executor.mock_adapter import MockAdapter
from akbench.plan import load_json
from akbench.workload import DagNode, load_workload

METADATA = Path("workloads/metadata/hw-910b_kp920.json")
KERNELS = Path("kernels/frozen.lock.json")
EXAMPLES = Path("scheduler-interface/examples")


@pytest.fixture(scope="module")
def workload():
    return load_workload("moe-offload")


@pytest.fixture(scope="module")
def ctx(workload):
    return workload, load_json(METADATA), load_json(KERNELS)


# -- T5s.2 张量元数据与亲和 ---------------------------------------------------


def test_tensor_spec_bytes_match_mock_conventions() -> None:
    act = T.activation_spec(64, 2)
    assert isinstance(act, TensorSpec)
    assert act.shape == (2, 64) and act.dtype == "fp16"
    assert act.bytes == 256  # 2 × hidden × batch（mock io_bytes 的一半）
    kv = T.kv_spec(64, 8, 1)
    assert kv.bytes == 4 * 64 * 8  # 与 mock kv_bytes 同口径
    node = DagNode(id="x", kind="expert", layer=0, expert=0, weight_params=100,
                   weight_bytes=50, compute_flops=200, memory_bytes=50,
                   memory_bound=True, activation_frequency=1.0)
    assert T.weight_spec(node).bytes == 50


def test_parse_affinity() -> None:
    hint = T.parse_affinity("numa3-cores48-63")
    assert isinstance(hint, AffinityHint)
    assert hint.numa == 3 and hint.core_start == 48 and hint.core_end == 63
    assert hint.core_count == 16
    for bad in ("numa3-cores63-48", "cores0-15", "numaX-cores0-15"):
        with pytest.raises(ValueError):
            T.parse_affinity(bad)


# -- T5s.3 事件序不变量 -------------------------------------------------------


@pytest.mark.parametrize("name", ["cold50", "pd_linear"])
def test_timeline_event_invariants(name, workload, ctx) -> None:
    if name == "cold50":
        plan = load_json(EXAMPLES / "cold50.json")
    else:
        from akbench import baselines

        plan = baselines.generate("pd_linear", workload, ctx[1])
    adapter = HostSimAdapter(HostSimParams(host_repeat=1))
    ops = adapter.translate(plan, workload)
    timeline = build_timeline(ops, workload.cases[0], adapter.params)
    assert len(timeline.events) == len(ops.ops) + timeline.device_simulated["transfer_events"]
    assert timeline.device_simulated["compute_events"] == len(ops.ops)
    for stream_events in timeline.streams.values():
        for prev, nxt in zip(stream_events, stream_events[1:]):
            assert nxt.start_ms + 1e-12 >= prev.start_ms + prev.duration_ms
            assert nxt.duration_ms >= 0
    dual_layers = {op.layer for op in ops.ops if op.device == "ascend_npu"} & \
        {op.layer for op in ops.ops if op.device == "kunpeng_cpu"}
    assert timeline.device_simulated["transfer_events"] == 2 * len(dual_layers)
    assert timeline.overlap_modeled is False and timeline.provisional is False


# -- 与 MockAdapter 的严格数值对齐（关 overlap） ------------------------------


@pytest.mark.parametrize("plan_source", ["cold50", "pd", "af"])
def test_host_sim_matches_mock_when_ordered(plan_source, workload, ctx) -> None:
    from akbench import baselines

    if plan_source == "cold50":
        plan = load_json(EXAMPLES / "cold50.json")
    else:
        plan = baselines.generate(plan_source, workload, ctx[1])
    mock = MockAdapter()
    host_sim = HostSimAdapter(HostSimParams(host_repeat=1))
    mock_ops = mock.translate(plan, workload)
    sim_ops = host_sim.translate(plan, workload)
    mock_metrics = mock.execute(mock_ops, workload.cases)
    sim_metrics = host_sim.execute(sim_ops, workload.cases)
    assert [m.case_id for m in sim_metrics] == [m.case_id for m in mock_metrics]
    for got, exp in zip(sim_metrics, mock_metrics):
        assert got.tpot_ms == pytest.approx(exp.tpot_ms, rel=1e-12)
        assert got.tok_s == pytest.approx(exp.tok_s, rel=1e-12)
        for key in ("npu_ms", "cpu_ms", "transfer_ms"):
            assert got.stage[key] == pytest.approx(exp.stage[key], rel=1e-12)
        for key in ("npu_hbm", "cpu_ddr", "link"):
            assert got.utilization[key] == pytest.approx(exp.utilization[key], rel=1e-12)
        assert got.interaction["crossings"] == exp.interaction["crossings"]
        assert got.output == exp.output  # golden 钩子同源


def test_simulation_is_deterministic_across_executes(workload, ctx) -> None:
    from akbench import baselines

    plan = baselines.generate("pd", workload, ctx[1])
    adapter = HostSimAdapter(HostSimParams(host_repeat=2))
    ops = adapter.translate(plan, workload)
    first = adapter.execute(ops, workload.cases)
    second = adapter.execute(ops, workload.cases)
    for a, b in zip(first, second):
        assert a.tpot_ms == b.tpot_ms and a.tok_s == b.tok_s  # 仿真时间线与墙钟无关


# -- T5s.4 主机段实测分栏 -----------------------------------------------------


def test_host_measured_fields_are_real_wall_clock(workload, ctx) -> None:
    from akbench import baselines

    plan = baselines.generate("af", workload, ctx[1])
    adapter = HostSimAdapter(HostSimParams(host_repeat=3))
    metrics = adapter.execute(adapter.translate(plan, workload), workload.cases)
    for m in metrics:
        h = m.host_measured
        assert h["provenance"] == "measured (wall clock)"
        assert h["repeats"] == 3
        assert h["dispatch_ms"] >= 0 and h["recycle_ms"] >= 0
        assert h["simulate_wall_ms"] >= 0 and h["host_total_ms"] >= 0
        assert h["cv"] >= 0
        assert m.device_simulated["provenance"].startswith("simulated")
        assert m.synthetic is True  # 顶层仍是 synthetic，实测只在分栏里


# -- T5s.7 overlap provisional ------------------------------------------------


def test_overlap_provisional_speeds_up_timeline(workload, ctx) -> None:
    from akbench import baselines

    plan = baselines.generate("pd", workload, ctx[1])
    ordered = HostSimAdapter(HostSimParams(host_repeat=1))
    overlapped = HostSimAdapter(HostSimParams(host_repeat=1, overlap_enabled=True))
    m0 = ordered.execute(ordered.translate(plan, workload), workload.cases)
    m1 = overlapped.execute(overlapped.translate(plan, workload), workload.cases)
    for a, b in zip(m1, m0):
        assert a.tpot_ms <= b.tpot_ms
        assert a.interaction["overlap_masked_ms"] > 0
        assert a.device_simulated["provisional"] is True


def test_pipeline_marks_overlap_modeled(ctx, workload, tmp_path: Path) -> None:
    from akbench.executor import pipeline

    adapter = HostSimAdapter(HostSimParams(host_repeat=1, overlap_enabled=True))
    result = pipeline.run_evaluation(
        EXAMPLES / "cold50.json", workload, ctx[1], ctx[2],
        adapter=adapter, write=False)
    assert result.ok
    # write=False 不产报告；用一次 write=True 检查 summary 与 schema
    result2 = pipeline.run_evaluation(
        EXAMPLES / "cold50.json", workload, ctx[1], ctx[2],
        adapter=HostSimAdapter(HostSimParams(host_repeat=1, overlap_enabled=True)),
        out_dir=tmp_path, write=True)
    perf = json.loads(Path(result2.reports["performance"][0]).read_text(encoding="utf-8"))
    assert perf["summary"]["overlap_hints"]["modeled"] is True
    assert perf["fingerprint"]["host_sim_params"]["overlap_enabled"] is True
    assert "decode_comparison" not in perf["summary"]


# -- T5s.5 管线接入：评分与 mock 同排名、报告分栏过 schema ---------------------


def test_pipeline_host_sim_score_matches_mock(ctx, workload, tmp_path: Path) -> None:
    from akbench import baselines
    from akbench.executor import pipeline

    mock_result = pipeline.run_evaluation(
        EXAMPLES / "cold50.json", workload, ctx[1], ctx[2], write=False)
    sim_result = pipeline.run_evaluation(
        EXAMPLES / "cold50.json", workload, ctx[1], ctx[2],
        adapter=HostSimAdapter(HostSimParams(host_repeat=2)),
        out_dir=tmp_path, write=True)
    assert sim_result.ok
    assert sim_result.score["plan_score"] == pytest.approx(
        mock_result.score["plan_score"], rel=1e-9)
    perf = json.loads(Path(sim_result.reports["performance"][0]).read_text(encoding="utf-8"))
    case = perf["cases"][0]
    assert case["host_measured"]["provenance"] == "measured (wall clock)"
    assert case["device_simulated"]["overlap_enabled"] is False
    assert perf["synthetic"] is True
    comparison = perf["summary"]["decode_comparison"]
    assert comparison == sim_result.decode_comparison
    assert comparison["baseline"] == "pd_linear"

    adapter = HostSimAdapter(HostSimParams(host_repeat=1))
    baseline = baselines.generate("pd_linear", workload, ctx[1])
    baseline_cases = adapter.execute(adapter.translate(baseline, workload), workload.cases)
    assert len(comparison["cases"]) == len(perf["cases"]) == len(baseline_cases)
    for row, plan_case, baseline_case in zip(comparison["cases"], perf["cases"], baseline_cases):
        assert row["case_id"] == plan_case["case_id"] == baseline_case.case_id
        assert row["seq_len"] == plan_case["seq_len"] == baseline_case.seq_len
        assert row["batch"] == plan_case["batch"] == baseline_case.batch
        assert round(row["plan_tpot_ms"], 4) == plan_case["tpot_ms"]
        assert row["baseline_tpot_ms"] == baseline_case.tpot_ms
        assert row["speedup"] == pytest.approx(
            plan_case["tok_s"] / baseline_case.tok_s, rel=1e-4)
    md = Path(sim_result.reports["performance"][1]).read_text(encoding="utf-8")
    assert "主机段实测" in md and "pd_linear TPOT (ms)" in md


def test_trace_file_written_when_enabled(ctx, workload, tmp_path: Path) -> None:
    adapter = HostSimAdapter(HostSimParams(host_repeat=1), trace_dir=tmp_path)
    adapter.execute(adapter.translate(
        load_json(EXAMPLES / "pd_like.json"), workload), workload.cases)
    traces = list(tmp_path.glob("akb_trace_*.json"))
    assert len(traces) == 1
    payload = json.loads(traces[0].read_text(encoding="utf-8"))
    assert set(payload["cases"]) == {c["id"] for c in workload.cases}


# -- CLI 互斥与占位 -----------------------------------------------------------


def test_cli_flags_are_mutually_exclusive(capsys) -> None:
    assert main(["run", "x.json", "--mock", "--host-sim"]) == 1
    assert "互斥" in capsys.readouterr().err


def test_cli_overlap_requires_host_sim(capsys) -> None:
    assert main(["run", "x.json", "--mock", "--overlap"]) == 1
    assert "--host-sim" in capsys.readouterr().err


def test_cli_without_adapter_flag_still_returns_not_implemented(capsys) -> None:
    assert main(["run", "x.json"]) == 2
    assert "未实现" in capsys.readouterr().err
