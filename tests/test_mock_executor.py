"""I5 mock 执行器测试（T5.2/T5.3/T5.4/T5.8）。

测的是**模型单调性与管线行为**，不是预测精度：offload 应快于全 CPU、
长序列应变慢、权重主导时利用率应饱和、compute-bound 时利用率应低于 1。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from akbench import baselines
from akbench.executor import pipeline
from akbench.executor.mock_adapter import MockAdapter
from akbench.plan import load_json
from akbench.workload import load_workload

METADATA = Path("workloads/metadata/hw-910b_kp920.json")
KERNELS = Path("kernels/frozen.lock.json")
CPU = "kunpeng_cpu"

PARAMS_YAML = """\
schema_version: "0.1.0"
name: tiny
model: tiny-model
provenance: constructed
stage: decode
quantization: w4a16
parameters:
  num_layers: 1
  num_experts: 4
  num_active_experts: 2
  hidden_size: 64
  moe_intermediate_size: 32
  shared_expert_intermediate_size: 32
  vocab_size: 100
  weight_bits: 4
"""

DAG_YAML = """\
schema_version: "0.1.0"
nodes:
  - id: attn_0
    kind: attention
    weight_shape: [4, "{hidden_size}", "{hidden_size}"]
    activation_frequency: 1.0
    kv_cache: true
{extra_node}
edges:
  - from: attn_0
    to: exp_0
"""

EXPERT_NODE = """\
  - id: exp_0
    kind: expert
    weight_shape: [3, "{hidden_size}", "{moe_intermediate_size}"]
    activation_frequency: 0.5
"""


@pytest.fixture(scope="module")
def workload():
    return load_workload("moe-offload")


@pytest.fixture(scope="module")
def metadata():
    return load_json(METADATA)


@pytest.fixture(scope="module")
def adapter():
    return MockAdapter()


def _metrics(adapter, workload, plan):
    return adapter.execute(adapter.translate(plan, workload), workload.cases)


def _by_case(metrics):
    return {m.case_id: m for m in metrics}


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


# -- 结构与 synthetic 纪律 --------------------------------------------------


def test_translate_follows_stream_order(adapter, workload, metadata) -> None:
    plan = baselines.generate("pd", workload, metadata)
    ops = adapter.translate(plan, workload)
    expected = [op for stream in plan["order"]["streams"] for op in stream["ops"]]
    assert [op.op_id for op in ops.ops] == expected
    devices = {item["op_id"]: item["device"] for item in plan["placement"]}
    assert all(op.device == devices[op.op_id] for op in ops.ops)


def test_all_metrics_marked_synthetic(adapter, workload, metadata) -> None:
    for m in _metrics(adapter, workload, baselines.generate("af", workload, metadata)):
        assert m.synthetic is True
        assert m.ttft_ms is None  # decode-only：prefill 未建模
        assert m.decision_latency_ms is None  # T5.8：mock 记 null


# -- T5.3 模型单调性 --------------------------------------------------------


def test_offload_beats_all_cpu(adapter, workload, metadata) -> None:
    """冷专家 offload（pd 基线）应快于全 CPU 方案：NPU 服务密集路径 + 热数据。"""
    offload = _by_case(_metrics(adapter, workload,
                                baselines.generate("pd", workload, metadata)))
    all_cpu_plan = baselines.build_plan(workload, metadata, lambda node: CPU)
    all_cpu = _by_case(_metrics(adapter, workload, all_cpu_plan))
    for cid in offload:
        assert offload[cid].tok_s > all_cpu[cid].tok_s, f"case {cid} 违反单调性"


def test_longer_sequence_is_slower(adapter, workload, metadata) -> None:
    metrics = _by_case(_metrics(adapter, workload,
                                baselines.generate("pd", workload, metadata)))
    assert metrics["case_0003"].tok_s < metrics["case_0001"].tok_s  # KV 随 seq_len 增长


def test_utilization_saturates_on_weight_heavy_side(adapter, workload, metadata) -> None:
    """权重流量主导（roofline 记忆侧）时利用率饱和到 1.0。"""
    metrics = _by_case(_metrics(adapter, workload,
                                baselines.generate("pd_linear", workload, metadata)))
    assert metrics["case_0001"].utilization["npu_hbm"] == 1.0


def test_utilization_below_one_when_compute_bound(tmp_path: Path) -> None:
    """算术强度拉高（显式 compute_flops >> memory_bytes）时利用率低于 1。"""
    heavy_node = EXPERT_NODE.replace(
        "activation_frequency: 0.5",
        "activation_frequency: 0.5\n    compute_flops: 2000000000\n    memory_bytes: 512")
    heavy = DAG_YAML.replace("{extra_node}", heavy_node)
    wdir = tmp_path / "tiny-compute"
    _write_workload(wdir, dag=heavy, golden=False)
    w = load_workload(str(wdir), root=tmp_path)
    meta = load_json(METADATA)
    adapter = MockAdapter()
    plan = baselines.build_plan(w, meta, lambda node: "ascend_npu")
    metrics = _by_case(_metrics(adapter, w, plan))
    assert metrics["case_0001"].utilization["npu_hbm"] < 0.5


# -- T5.4 golden 校验位 -----------------------------------------------------


def _write_workload(wdir: Path, dag: str = DAG_YAML.replace("{extra_node}", EXPERT_NODE),
                    golden: bool = False, tolerance: float | None = None,
                    golden_output: list[float] | None = None) -> None:
    cases = [
        {"id": "case_0001", "seq_len": 8, "batch": 1, "seed": 1,
         "golden": "case_0001.json" if golden else None},
    ]
    (wdir / "golden").mkdir(parents=True, exist_ok=True)
    lines = [PARAMS_YAML]
    if tolerance is not None:
        lines.append(f"golden_tolerance:\n  abs: {tolerance}\n")
    lines.append("dag: dag.yaml\ncases: cases.yaml\ngolden_dir: golden\n")
    (wdir / "workload.yaml").write_text("".join(lines), encoding="utf-8")
    (wdir / "dag.yaml").write_text(dag, encoding="utf-8")
    (wdir / "cases.yaml").write_text(
        "schema_version: \"0.1.0\"\ncases:\n"
        + "".join(f"  - {{id: {c['id']}, seq_len: {c['seq_len']}, batch: {c['batch']}, "
                  f"seed: {c['seed']}, golden: {c['golden']!r}}}\n".replace("None", "null")
                  for c in cases),
        encoding="utf-8")
    if golden:
        out = golden_output if golden_output is not None else []
        (wdir / "golden" / "case_0001.json").write_text(
            json.dumps({"case_id": "case_0001", "output": out,
                        "provenance": "constructed（单测构造）"}) + "\n",
            encoding="utf-8")


def test_golden_pass_when_output_matches(tmp_path: Path) -> None:
    wdir = tmp_path / "tiny-golden"
    _write_workload(wdir)
    w = load_workload(str(wdir), root=tmp_path)
    meta = load_json(METADATA)
    adapter = MockAdapter()
    plan = baselines.build_plan(w, meta, lambda node: "ascend_npu")
    metrics = adapter.execute(adapter.translate(plan, w), w.cases)
    # golden 内容 = mock 实际输出 → 全部通过
    _write_workload(wdir, golden=True, golden_output=metrics[0].output)
    w2 = load_workload(str(wdir), root=tmp_path)
    result = pipeline.check_golden(w2, metrics)
    assert result["declared"] == 1 and result["passed"] == 1 and result["failed"] == 0


def test_golden_fail_when_out_of_tolerance(tmp_path: Path) -> None:
    wdir = tmp_path / "tiny-golden-bad"
    _write_workload(wdir)
    w = load_workload(str(wdir), root=tmp_path)
    meta = load_json(METADATA)
    adapter = MockAdapter()
    plan = baselines.build_plan(w, meta, lambda node: "ascend_npu")
    metrics = adapter.execute(adapter.translate(plan, w), w.cases)
    perturbed = [x + 1.0 for x in metrics[0].output]  # abs 1e-2 容差外
    _write_workload(wdir, golden=True, golden_output=perturbed)
    w2 = load_workload(str(wdir), root=tmp_path)
    result = pipeline.check_golden(w2, metrics)
    assert result["failed"] == 1


def test_golden_tolerance_reads_workload_config(tmp_path: Path) -> None:
    wdir = tmp_path / "tiny-golden-loose"
    _write_workload(wdir, tolerance=10.0)
    w = load_workload(str(wdir), root=tmp_path)
    assert pipeline.golden_tolerance(w)["abs"] == 10.0
    meta = load_json(METADATA)
    adapter = MockAdapter()
    plan = baselines.build_plan(w, meta, lambda node: "ascend_npu")
    metrics = adapter.execute(adapter.translate(plan, w), w.cases)
    perturbed = [x + 1.0 for x in metrics[0].output]
    _write_workload(wdir, golden=True, golden_output=perturbed, tolerance=10.0)
    w2 = load_workload(str(wdir), root=tmp_path)
    assert pipeline.check_golden(w2, metrics)["passed"] == 1


def test_golden_tolerance_accepts_bare_number(tmp_path: Path) -> None:
    """workload.yaml 写 `golden_tolerance: 5.0`（裸数字）按 {abs: 5.0} 解析，不炸 dict()。"""
    wdir = tmp_path / "tiny-tol-bare"
    _write_workload(wdir, tolerance=0.01)
    wl = wdir / "workload.yaml"
    text = wl.read_text(encoding="utf-8")
    replaced = text.replace("golden_tolerance:\n  abs: 0.01\n", "golden_tolerance: 5.0\n")
    assert replaced != text
    wl.write_text(replaced, encoding="utf-8")
    w = load_workload(str(wdir), root=tmp_path)
    assert pipeline.golden_tolerance(w)["abs"] == 5.0


# -- T5.8 决策延迟位 + 拒绝路径 ----------------------------------------------


def test_decision_latency_stays_null_in_mock(workload, metadata) -> None:
    result = pipeline.run_evaluation(
        Path("scheduler-interface/examples/cold50.json"), workload, metadata,
        load_json(KERNELS), out_dir=Path("reports"), write=False)
    assert result.ok
    assert result.score["decision_latency_ms"] is None
    assert result.score["delay_measured"] is False
    assert result.score["delay_penalty"] == 0.0


def test_rejected_plan_short_circuits(workload, metadata, tmp_path: Path) -> None:
    result = pipeline.run_evaluation(
        Path("scheduler-interface/examples-invalid/over_hbm.json"), workload, metadata,
        load_json(KERNELS), out_dir=tmp_path, write=True)
    assert result.verdict == "rejected"
    assert result.score is None
    assert list(result.reports) == ["correctness"]  # 拒绝方案只产 correctness 报告
    assert len(list(tmp_path.glob("akb_correctness_eval_*.json"))) == 1
    assert not list(tmp_path.glob("akb_final_eval_*.json"))
