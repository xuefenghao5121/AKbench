"""S1 验收：核心代码不出现 MoE 专有字段；MoE 语义只在插件与数据里。"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from akbench import plan as plan_mod
from akbench.framework.registry import registry
from akbench.workload import WorkloadError, load_workload

SRC = Path("src/akbench")
CORE = [
    *sorted((SRC / "framework").glob("*.py")),
    *sorted((SRC / "executor").rglob("*.py")),
    SRC / "workload.py",
    SRC / "plan.py",
    SRC / "expr.py",
    SRC / "paths.py",
    SRC / "scoring.py",
    SRC / "report.py",
]
FORBIDDEN = re.compile(r"expert|router|num_experts|\bmoe\b|pd_linear", re.IGNORECASE)


@pytest.mark.parametrize("path", CORE, ids=lambda p: str(p.relative_to(SRC)))
def test_core_module_is_model_neutral(path: Path) -> None:
    hits = [f"{i}: {line.strip()}" for i, line in
            enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if FORBIDDEN.search(line)]
    assert not hits, f"{path} 含模型专有字段：{hits[:5]}"


def _dense(root: Path, dag: str) -> Path:
    w = root / "dense"
    (w / "golden").mkdir(parents=True)
    (w / "workload.yaml").write_text(
        'schema_version: "0.1.0"\nname: dense\nstage: decode\n'
        "parameters: {num_layers: 2, hidden_size: 8, ffn: 16}\n", encoding="utf-8")
    (w / "dag.yaml").write_text(dag, encoding="utf-8")
    (w / "cases.yaml").write_text("cases:\n  - {id: c1, seq_len: 4, batch: 1, seed: 1}\n",
                                  encoding="utf-8")
    return w


DENSE_DAG = """\
layer_template:
  nodes:
    - {id: "attn_{layer}", kind: attention, weight_shape: [4, "{hidden_size}",
       "{hidden_size}"], activation_frequency: 1.0, kv_cache: true}
    - {id: "mlp_{layer}_{shard}", kind: mlp, repeat: 2, repeat_as: shard,
       weight_shape: [3, "{hidden_size}", "{ffn}"], activation_frequency: 1.0}
  edges:
    - {from: "attn_{layer}", to: "mlp_{layer}_{shard}", fanout: 2, fanout_as: shard}
    - {from: "mlp_{layer}_{shard}", to: "attn_{layer+1}", fanout: 2, fanout_as: shard}
"""


def test_generic_dag_without_moe_parameters(tmp_path: Path) -> None:
    w = load_workload(_dense(tmp_path, DENSE_DAG))
    assert w.dag.kind_counts() == {"attention": 2, "mlp": 4}
    assert w.dag.nodes["attn_0"].kv_cache and not w.dag.nodes["mlp_0_1"].kv_cache
    assert w.dag.nodes["mlp_1_1"].index == 1
    assert ("mlp_0_1", "attn_1") in w.dag.edges
    assert w.dag.edge_count == 2 * 2 + 2


def test_dag_constraints_and_required_parameters(tmp_path: Path) -> None:
    bad = "required_parameters: [missing_param]\n" + DENSE_DAG
    with pytest.raises(WorkloadError, match="missing_param"):
        load_workload(_dense(tmp_path / "a", bad))
    violated = 'constraints:\n  - {expr: "ffn < hidden_size", message: "ffn 太大"}\n' + DENSE_DAG
    with pytest.raises(WorkloadError, match="ffn 太大"):
        load_workload(_dense(tmp_path / "b", violated))


def test_boolean_fanout_is_rejected(tmp_path: Path) -> None:
    dag = DENSE_DAG.replace("fanout: 2, fanout_as: shard}", "fanout: true}", 1)
    with pytest.raises(WorkloadError, match="展开计数"):
        load_workload(_dense(tmp_path, dag))


def test_rules_are_composable() -> None:
    w = load_workload("moe-offload")
    plan = plan_mod.load_json(Path("scheduler-interface/examples-invalid/over_hbm.json"))
    meta = plan_mod.load_json(Path("workloads/metadata/hw-910b_kp920.json"))
    kernels = plan_mod.load_json(Path("kernels/frozen.lock.json"))
    full = plan_mod.validate_plan(plan, w, meta, kernels)
    assert any("[R1]" in e for e in full.semantic_errors)
    no_r1 = plan_mod.validate_plan(plan, w, meta, kernels, rules=("R0", "R3", "R5"))
    assert no_r1.ok
    with pytest.raises(ValueError, match="未知校验规则"):
        plan_mod.validate_plan(plan, w, meta, kernels, rules=("R9",))


def test_stage_mismatch_is_semantic_r0() -> None:
    w = load_workload("moe-offload")
    plan = plan_mod.load_json(Path("scheduler-interface/examples/pd_like.json"))
    plan["stage"] = "prefill"
    meta = plan_mod.load_json(Path("workloads/metadata/hw-910b_kp920.json"))
    kernels = plan_mod.load_json(Path("kernels/frozen.lock.json"))
    report = plan_mod.validate_plan(plan, w, meta, kernels)
    assert not report.syntax_errors
    assert any("[R0] plan.stage" in e for e in report.semantic_errors)


def test_extension_section_requires_declared_schema() -> None:
    w = load_workload("moe-offload")
    plan = plan_mod.load_json(Path("scheduler-interface/examples/pd_like.json"))
    meta = plan_mod.load_json(Path("workloads/metadata/hw-910b_kp920.json"))
    kernels = plan_mod.load_json(Path("kernels/frozen.lock.json"))
    plan["extensions"] = {"some-bench": {"x": 1}}
    assert plan_mod.validate_plan(plan, w, meta, kernels).syntax_errors
    schema = {"type": "object", "required": ["x"],
              "properties": {"x": {"type": "integer", "maximum": 3}}}
    ok = plan_mod.validate_plan(plan, w, meta, kernels, extension_key="some-bench",
                                extension_schema=schema)
    assert ok.ok
    plan["extensions"]["some-bench"]["x"] = 9
    bad = plan_mod.validate_plan(plan, w, meta, kernels, extension_key="some-bench",
                                 extension_schema=schema)
    assert any("extensions.some-bench.x" in e for e in bad.syntax_errors)


def test_moe_baselines_come_from_plugin_registry() -> None:
    bench = registry().plugin("deepseek-v4.1-flash-decode")
    assert bench.baselines.names == ("pd", "af", "pd_linear")
    assert bench.baselines.reference == "pd_linear"
