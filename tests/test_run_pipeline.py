"""I5 端到端冒烟（T5.9）：4 示例 + 3 基线全链路，final 报告含 SAP 表。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from akbench import baselines
from akbench.plan import load_json
from akbench.workload import load_workload

METADATA = Path("workloads/metadata/hw-910b_kp920.json")
KERNELS = Path("kernels/frozen.lock.json")
EXAMPLES = Path("scheduler-interface/examples")


@pytest.fixture(scope="module")
def workload():
    return load_workload("moe-offload")


@pytest.fixture(scope="module")
def ctx(workload):
    return workload, load_json(METADATA), load_json(KERNELS)


EXAMPLE_NAMES = ["pd_like", "af_like", "cold50", "cold80"]


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_plans_run_full_chain(name, ctx) -> None:
    from akbench.executor import pipeline

    workload, metadata, kernels = ctx
    result = pipeline.run_evaluation(EXAMPLES / f"{name}.json", workload, metadata,
                                     kernels, write=False)
    assert result.ok, result.reports
    assert result.score["plan_score"] > 0
    assert set(result.score["baseline_medians"]) == set(baselines.NAMES)


@pytest.mark.parametrize("name", baselines.NAMES)
def test_baseline_plans_run_full_chain(name, ctx, tmp_path: Path) -> None:
    """基线自己当被测方案跑：分母管线必须复现自身 tok/s；R 与手算逐 case 比值一致。"""
    from akbench import scoring
    from akbench.executor import pipeline
    from akbench.executor.mock_adapter import MockAdapter

    workload, metadata, kernels = ctx
    plan = baselines.generate(name, workload, metadata)
    plan_path = tmp_path / f"{name}.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    result = pipeline.run_evaluation(plan_path, workload, metadata, kernels,
                                     write=False)
    assert result.ok
    score = result.score
    # 同一方案走两条路径（被测 + 分母）数字必须一致
    assert score["plan_median_tok_s"] == score["baseline_medians"][name]

    # 手算：逐 case 比值的中位数（scoring 模块直接作用于同一 mock 数据）
    adapter = MockAdapter()
    plan_toks = {m.case_id: m.tok_s
                 for m in adapter.execute(adapter.translate(plan, workload), workload.cases)}
    baseline_toks = {}
    for other in baselines.NAMES:
        other_plan = baselines.generate(other, workload, metadata)
        baseline_toks[other] = {
            m.case_id: m.tok_s
            for m in adapter.execute(adapter.translate(other_plan, workload),
                                     workload.cases)}
    expected_r, expected_best = scoring.revenue_ratio(plan_toks, baseline_toks)
    assert score["best_baseline"] == expected_best
    assert score["revenue_ratio"] == pytest.approx(expected_r, rel=1e-4)
    assert score["sap"] == pytest.approx(scoring.sap(expected_r), rel=1e-4)


def test_reports_written_and_schema_valid(ctx, tmp_path: Path) -> None:
    from akbench import report as report_mod
    from akbench.executor import pipeline

    workload, metadata, kernels = ctx
    result = pipeline.run_evaluation(EXAMPLES / "cold50.json", workload, metadata,
                                     kernels, out_dir=tmp_path, write=True)
    assert result.ok
    assert set(result.reports) == {"correctness", "performance", "final"}
    for stage, (paths_json, _md) in result.reports.items():
        payload = json.loads(Path(paths_json).read_text(encoding="utf-8"))
        report_mod.validate_payload(payload)  # 报告过自身 schema
        assert payload["synthetic"] is True
        assert payload["stage"] == stage
    final = json.loads(Path(result.reports["final"][0]).read_text(encoding="utf-8"))
    assert isinstance(final["score"]["plan_score"], float)
    assert final["score"]["golden_declared"] == 0  # moe-offload 未声明 golden（vacuous）
    perf = json.loads(Path(result.reports["performance"][0]).read_text(encoding="utf-8"))
    assert perf["summary"]["overlap_hints"]["modeled"] is False  # 不静默忽略
    assert "decode_comparison" not in perf["summary"]
    md = Path(result.reports["final"][1]).read_text(encoding="utf-8")
    assert "PlanScore" in md and "synthetic" in md


def test_self_reported_decision_latency_is_comment_only(ctx, tmp_path: Path) -> None:
    """design §5.1 修订 2：方案自报 decision_latency_ms 仅注释，不进评分。"""
    from akbench.executor import pipeline

    workload, metadata, kernels = ctx
    plan = json.loads((EXAMPLES / "cold50.json").read_text(encoding="utf-8"))
    plan["scheduler_meta"]["decision_latency_ms"] = 999.0  # 自报巨大延迟
    plan_path = tmp_path / "self-report.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    scored = pipeline.run_evaluation(plan_path, workload, metadata, kernels, write=False)
    baseline = pipeline.run_evaluation(EXAMPLES / "cold50.json", workload, metadata,
                                       kernels, write=False)
    assert scored.score["delay_measured"] is False
    assert scored.score["delay_penalty"] == 0.0
    assert scored.score["self_reported_decision_latency_ms"] == 999.0
    # 自报值不影响分数：与不自报的同方案同分
    assert scored.score["plan_score"] == baseline.score["plan_score"]


def test_external_decision_latency_is_penalized(ctx) -> None:
    """外部计时入参（T5.8 位）一旦提供即计惩罚。"""
    from akbench.executor import pipeline

    workload, metadata, kernels = ctx
    base = pipeline.run_evaluation(EXAMPLES / "cold50.json", workload, metadata,
                                   kernels, write=False)
    penalized = pipeline.run_evaluation(EXAMPLES / "cold50.json", workload, metadata,
                                        kernels, decision_latency_ms=1e9, write=False)
    assert penalized.score["delay_measured"] is True
    assert penalized.score["delay_penalty"] == 1.0  # 饱和
    assert penalized.score["plan_score"] < base.score["plan_score"]


def test_empty_baselines_rejected(ctx) -> None:
    """SAP 分母至少一条基线：空集显式报错，不让 scoring 层炸裸 ValueError。"""
    from akbench.executor import pipeline

    workload, metadata, kernels = ctx
    with pytest.raises(pipeline.PipelineError):
        pipeline.run_evaluation(EXAMPLES / "cold50.json", workload, metadata, kernels,
                                baseline_names=(), write=False)
