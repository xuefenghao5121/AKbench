"""I2 workload 数据层测试：格式、校验、展开、golden 约定与 CLI 摘要。"""

from __future__ import annotations

from pathlib import Path

import pytest

from akbench import cli
from akbench.workload import WorkloadError, load_workload


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _minimal(root: Path, *, dag: str | None = None, cases: str | None = None) -> Path:
    w = root / "demo"
    (w / "golden").mkdir(parents=True)
    _write(
        w / "workload.yaml",
        """schema_version: "0.1.0"
name: demo
model: synthetic
provenance: constructed
stage: decode
quantization: w4a16
parameters:
  num_layers: 1
  num_experts: 2
  num_active_experts: 1
  hidden_size: 8
  moe_intermediate_size: 4
  shared_expert_intermediate_size: 8
  weight_bits: 4
dag: dag.yaml
cases: cases.yaml
golden_dir: golden
""",
    )
    _write(
        w / "dag.yaml",
        dag
        or """nodes:
  - id: op_a
    kind: attention
    weight_shape: [1, 8, 8]
    activation_frequency: 1.0
  - id: op_b
    kind: expert
    weight_shape: [1, 8, 4]
    activation_frequency: 0.5
edges:
  - {from: op_a, to: op_b}
""",
    )
    _write(
        w / "cases.yaml",
        cases
        or """cases:
  - {id: case_0001, seq_len: 8, batch: 1, seed: 1, golden: null}
""",
    )
    return w


def test_load_minimal_workload(tmp_path: Path) -> None:
    _minimal(tmp_path)
    w = load_workload("demo", root=tmp_path)
    assert len(w.dag.nodes) == 2
    assert w.dag.edge_count == 1
    assert w.dag.nodes["op_a"].weight_params == 64
    assert w.dag.nodes["op_b"].activation_frequency == 0.5
    assert w.dag.total_weight_bytes() > 0


def test_duplicate_op_id_rejected(tmp_path: Path) -> None:
    dag = """nodes:
  - {id: same, kind: attention, weight_shape: [1, 8, 8], activation_frequency: 1.0}
  - {id: same, kind: expert, weight_shape: [1, 8, 4], activation_frequency: 0.5}
edges: []
"""
    _minimal(tmp_path, dag=dag)
    with pytest.raises(WorkloadError, match="重复 op_id"):
        load_workload("demo", root=tmp_path)


def test_missing_attribute_rejected(tmp_path: Path) -> None:
    dag = """nodes:
  - {id: op_a, kind: attention, activation_frequency: 1.0}
edges: []
"""
    _minimal(tmp_path, dag=dag)
    with pytest.raises(WorkloadError, match="weight_shape"):
        load_workload("demo", root=tmp_path)


def test_activation_frequency_out_of_range_rejected(tmp_path: Path) -> None:
    dag = """nodes:
  - {id: op_a, kind: attention, weight_shape: [1, 8, 8], activation_frequency: 1.5}
edges: []
"""
    _minimal(tmp_path, dag=dag)
    with pytest.raises(WorkloadError, match=r"\[0,1\]"):
        load_workload("demo", root=tmp_path)


def test_cycle_rejected(tmp_path: Path) -> None:
    dag = """nodes:
  - {id: a, kind: attention, weight_shape: [1, 8, 8], activation_frequency: 1.0}
  - {id: b, kind: expert, weight_shape: [1, 8, 4], activation_frequency: 0.5}
edges:
  - {from: a, to: b}
  - {from: b, to: a}
"""
    _minimal(tmp_path, dag=dag)
    with pytest.raises(WorkloadError, match="有环"):
        load_workload("demo", root=tmp_path)


def test_declared_but_missing_golden_rejected(tmp_path: Path) -> None:
    cases = """cases:
  - {id: case_0001, seq_len: 8, batch: 1, seed: 1, golden: case_0001.json}
"""
    _minimal(tmp_path, cases=cases)
    with pytest.raises(WorkloadError, match="golden 但文件不存在"):
        load_workload("demo", root=tmp_path)


def test_real_moe_workload_summary() -> None:
    w = load_workload("moe-offload", root=Path("workloads"))
    s = w.summary()
    assert s["nodes"] == 52 * (3 + 192)
    assert s["kinds"] == {"attention": 52, "expert": 9984, "router": 52, "shared_expert": 52}
    assert 130 <= s["total_weight_gib"] <= 145
    assert all(0.0 <= n.activation_frequency <= 1.0 for n in w.dag.nodes.values())
    assert s["warnings"] and "constructed" in s["warnings"][0]


def test_cli_workload_show(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["workload", "show", "moe-offload"])
    assert code == 0
    out = capsys.readouterr().out
    assert "moe-offload" in out
    assert "nodes/edges" in out
    assert "136.68" in out or "GiB" in out
