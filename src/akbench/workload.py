"""workload 数据层：load/expand/validate/show（workplan I2）。

数据包格式（docs/dag-format.md）：
  workload.yaml  场景参数（模型、stage、量化、batch/序列、非调度旋钮）
  dag.yaml       阶段感知 DAG（v0 用 layer_template 展开，支持显式 nodes/edges）
  cases.yaml     输入变体（seq_len/batch/seed，可选 golden）
  golden/        按 case 组织的参考输出；M0 允许为空，声明了但缺文件必须报错
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from akbench import expr as expr_mod

SCHEMA_VERSION = "0.1.0"
DEFAULT_WORKLOAD_ROOT = Path("workloads")


class WorkloadError(ValueError):
    """workload 数据包格式/语义错误；消息里带文件与字段路径。"""


@dataclass(frozen=True)
class DagNode:
    """通用算子节点：kind 是不透明字符串，语义由 benchmark 插件解释。"""

    id: str
    kind: str
    layer: int | None
    index: int | None
    weight_params: int
    weight_bytes: int
    compute_flops: int
    memory_bytes: int
    memory_bound: bool
    activation_frequency: float
    kv_cache: bool = False


@dataclass
class Dag:
    nodes: dict[str, DagNode]
    edges: list[tuple[str, str]]
    parameters: dict[str, Any]

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def kind_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for node in self.nodes.values():
            out[node.kind] = out.get(node.kind, 0) + 1
        return dict(sorted(out.items()))

    def total_weight_bytes(self) -> int:
        return sum(n.weight_bytes for n in self.nodes.values())

    def total_weight_gib(self) -> float:
        return self.total_weight_bytes() / (1024**3)

    def activation_histogram(self, bins: int = 5) -> dict[str, int]:
        hist = {f"{i / bins:.1f}-{(i + 1) / bins:.1f}": 0 for i in range(bins)}
        for node in self.nodes.values():
            v = min(0.999999, max(0.0, node.activation_frequency))
            idx = min(bins - 1, int(v * bins))
            key = f"{idx / bins:.1f}-{(idx + 1) / bins:.1f}"
            hist[key] += 1
        return hist


@dataclass
class Workload:
    root: Path
    config: dict[str, Any]
    dag: Dag
    cases: list[dict[str, Any]]
    golden_dir: Path
    warnings: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return str(self.config.get("name") or self.root.name)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.config.get("model"),
            "provenance": self.config.get("provenance"),
            "stage": self.config.get("stage"),
            "quantization": self.config.get("quantization"),
            "parameters": self.dag.parameters,
            "nodes": len(self.dag.nodes),
            "edges": self.dag.edge_count,
            "kinds": self.dag.kind_counts(),
            "total_weight_gib": round(self.dag.total_weight_gib(), 2),
            "activation_histogram": self.dag.activation_histogram(),
            "cases": len(self.cases),
            "golden_declared": sum(1 for c in self.cases if c.get("golden")),
            "warnings": list(self.warnings),
        }


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise WorkloadError(f"{path}: 读不到文件：{exc}") from exc
    except yaml.YAMLError as exc:
        raise WorkloadError(f"{path}: YAML 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise WorkloadError(f"{path}: 顶层必须是 mapping")
    return data


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise WorkloadError(f"{where}.{key}: 必填字段缺失")
    return mapping[key]


def _as_int(value: Any, where: str, minimum: int = 1) -> int:
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkloadError(f"{where}: 必须是整数（收到 {value!r}）")
    if value < minimum:
        raise WorkloadError(f"{where}: 必须 >= {minimum}（收到 {value}）")
    return value


def _fmt(value: Any, params: dict[str, Any], **extra: Any) -> str:
    if not isinstance(value, str):
        return str(value)
    # 支持层模板里的 {layer+1} / {layer-1}
    if "layer" in extra:
        value = re.sub(
            r"\{layer([+-]\d+)\}",
            lambda m: str(int(extra["layer"]) + int(m.group(1))),
            value,
        )
    try:
        return value.format(**params, **extra)
    except KeyError as exc:
        raise WorkloadError(f"模板占位符无法解析：{value}（缺 {exc.args[0]!r}）") from exc


def _shape(value: Any, where: str, params: dict[str, Any], **extra: Any) -> list[int]:
    if not isinstance(value, list) or not value:
        raise WorkloadError(f"{where}: weight_shape 必须是非空数组")
    out = []
    for i, item in enumerate(value):
        raw = _fmt(item, params, **extra)
        out.append(_as_int(raw if isinstance(raw, int) else int(raw), f"{where}.weight_shape[{i}]"))
    return out


def _param_number(value: Any, params: dict[str, Any], where: str) -> float:
    raw = _fmt(value, params) if isinstance(value, str) else value
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise WorkloadError(f"{where}: 必须是数字或参数占位（收到 {value!r}）") from exc


def _activation(value: Any, params: dict[str, Any], index: int | None, where: str) -> float:
    """[0,1] 数字，或按 repeat 下标取值的分布 {distribution: zipf, s, count, active}。"""
    if isinstance(value, dict):
        dist = value.get("distribution")
        if dist != "zipf":
            raise WorkloadError(f"{where}.activation_frequency.distribution: 只支持 zipf"
                                f"（收到 {dist!r}）")
        if index is None:
            raise WorkloadError(f"{where}: 分布型 activation_frequency 只能用于 repeat 节点")
        s = _param_number(value.get("s", 1.15), params, f"{where}.activation_frequency.s")
        count = int(_param_number(_require(value, "count", where), params, f"{where}.count"))
        active = _param_number(_require(value, "active", where), params, f"{where}.active")
        if active > count:
            raise WorkloadError(f"{where}.activation_frequency: active {active:g} > count {count}")
        raw = [1.0 / ((i + 1) ** s) for i in range(count)]
        v = (raw[index] / sum(raw)) * active
        if v > 1.0:
            raise WorkloadError(f"{where}: zipf 激活频率 {v:.3f} > 1；减小 s 或 active")
        return v
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkloadError(
            f"{where}: activation_frequency 必须是 [0,1] 的数字或分布 mapping（收到 {value!r}）")
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise WorkloadError(f"activation_frequency 必须在 [0,1]（收到 {v}）")
    return v


def _node_from_spec(spec: dict[str, Any], params: dict[str, Any], layer: int,
                    index: int | None, where: str) -> DagNode:
    kind = str(_require(spec, "kind", where))
    extra: dict[str, Any] = {"layer": layer}
    if index is not None:
        extra[str(spec.get("repeat_as", "index"))] = index
    node_id = _fmt(_require(spec, "id", where), params, **extra)
    shape = _shape(spec.get("weight_shape", spec.get("shape")), f"{where}.weight_shape",
                    params, **extra)
    weight_params = math.prod(shape)
    weight_bits = int(params.get("weight_bits", 4))
    if weight_bits <= 0 or weight_bits > 64:
        raise WorkloadError(f"parameters.weight_bits: 必须在 1..64（收到 {weight_bits}）")
    weight_bytes = math.ceil(weight_params * weight_bits / 8)
    compute_flops = int(spec.get("compute_flops", 2 * weight_params))
    if compute_flops <= 0:
        raise WorkloadError(f"{where}.compute_flops: 必须 > 0")
    memory_bytes = int(spec.get("memory_bytes", weight_bytes))
    if memory_bytes <= 0:
        raise WorkloadError(f"{where}.memory_bytes: 必须 > 0")
    activation = _activation(spec.get("activation_frequency", spec.get("activation", 0.0)),
                             params, index, where)
    kv_cache = spec.get("kv_cache", False)
    if not isinstance(kv_cache, bool):
        raise WorkloadError(f"{where}.kv_cache: 必须是布尔值（收到 {kv_cache!r}）")
    return DagNode(
        id=node_id, kind=kind, layer=layer, index=index,
        weight_params=weight_params, weight_bytes=weight_bytes,
        compute_flops=compute_flops, memory_bytes=memory_bytes,
        memory_bound=(compute_flops / memory_bytes) < 8.0,
        activation_frequency=activation,
        kv_cache=kv_cache,
    )


def _expanded_nodes(spec: dict[str, Any], params: dict[str, Any], where: str) -> list[DagNode]:
    if "nodes" in spec:
        nodes = []
        for i, raw in enumerate(_require(spec, "nodes", where)):
            if not isinstance(raw, dict):
                raise WorkloadError(f"{where}.nodes[{i}]: 必须是 mapping")
            nodes.append(_node_from_spec(raw, params, -1, None, f"{where}.nodes[{i}]"))
        return nodes

    template = _require(spec, "layer_template", where)
    if not isinstance(template, dict):
        raise WorkloadError(f"{where}.layer_template: 必须是 mapping")
    raw_nodes = _require(template, "nodes", f"{where}.layer_template")
    num_layers = int(params["num_layers"])
    nodes = []
    for layer in range(num_layers):
        for i, raw in enumerate(raw_nodes):
            if not isinstance(raw, dict):
                raise WorkloadError(f"{where}.layer_template.nodes[{i}]: 必须是 mapping")
            repeat = raw.get("repeat")
            if repeat is not None:
                count = _as_int(_fmt(repeat, params, layer=layer), f"{where}.nodes[{i}].repeat")
                for index in range(count):
                    nodes.append(_node_from_spec(raw, params, layer, index,
                                                 f"{where}.nodes[{i}]"))
            else:
                nodes.append(_node_from_spec(raw, params, layer, None, f"{where}.nodes[{i}]"))
    return nodes


def _expanded_edges(spec: dict[str, Any], params: dict[str, Any], node_ids: set[str],
                    where: str) -> list[tuple[str, str]]:
    if "edges" in spec:
        raw_edges = _require(spec, "edges", where)
        edges = []
        for i, raw in enumerate(raw_edges):
            if not isinstance(raw, dict):
                raise WorkloadError(f"{where}.edges[{i}]: 必须是 mapping")
            a = _fmt(_require(raw, "from", f"{where}.edges[{i}]"), params)
            b = _fmt(_require(raw, "to", f"{where}.edges[{i}]"), params)
            edges.append((a, b))
        return edges

    template = _require(spec, "layer_template", where)
    raw_edges = _require(template, "edges", f"{where}.layer_template")
    num_layers = int(params["num_layers"])
    edges = []
    for layer in range(num_layers):
        for i, raw in enumerate(raw_edges):
            if not isinstance(raw, dict):
                raise WorkloadError(f"{where}.edges[{i}]: 必须是 mapping")
            fanout = raw.get("fanout")
            if isinstance(fanout, bool):
                raise WorkloadError(f"{where}.edges[{i}].fanout: 需写展开计数（如 \"{{count}}\"）"
                                    "并用 fanout_as 指定模板变量名")
            var = str(raw.get("fanout_as", "index"))
            targets: list[int | None] = (
                list(range(_as_int(_fmt(fanout, params, layer=layer),
                                   f"{where}.edges[{i}].fanout", minimum=0)))
                if fanout is not None else [None])
            for index in targets:
                extra: dict[str, Any] = {"layer": layer}
                if index is not None:
                    extra[var] = index
                a = _fmt(_require(raw, "from", f"{where}.edges[{i}]"), params, **extra)
                b = _fmt(_require(raw, "to", f"{where}.edges[{i}]"), params, **extra)
                # layer boundary: last-layer edges to layer+1 simply do not exist
                if a in node_ids and b in node_ids:
                    edges.append((a, b))
    return edges


def _assert_acyclic(nodes: dict[str, DagNode], edges: list[tuple[str, str]], where: str) -> None:
    indeg = {n: 0 for n in nodes}
    out: dict[str, list[str]] = {n: [] for n in nodes}
    for a, b in edges:
        if a not in nodes:
            raise WorkloadError(f"{where}: edge from 未定义节点 {a}")
        if b not in nodes:
            raise WorkloadError(f"{where}: edge to 未定义节点 {b}")
        out[a].append(b)
        indeg[b] += 1
    queue = [n for n, d in indeg.items() if d == 0]
    seen = 0
    while queue:
        n = queue.pop()
        seen += 1
        for nxt in out[n]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if seen != len(nodes):
        raise WorkloadError(f"{where}: DAG 有环（拓扑排序覆盖 {seen}/{len(nodes)} 个节点）")


def load_dag(path: Path, params: dict[str, Any]) -> Dag:
    spec = _read_yaml(path)
    where = str(path)
    if "parameters" in spec:
        merged = dict(params)
        merged.update(spec["parameters"])
        params = merged
    required = list(spec.get("required_parameters") or [])
    if "layer_template" in spec:
        required.append("num_layers")
    for key in required:
        if key not in params:
            raise WorkloadError(f"{where}.parameters: 缺 {key}")
        _as_int(params[key], f"{where}.parameters.{key}")
    for i, raw in enumerate(spec.get("constraints") or []):
        text = raw.get("expr") if isinstance(raw, dict) else raw
        message = raw.get("message", text) if isinstance(raw, dict) else raw
        try:
            ok = expr_mod.evaluate(text, params)
        except expr_mod.ExprError as exc:
            raise WorkloadError(f"{where}.constraints[{i}]: {exc}") from exc
        if not ok:
            raise WorkloadError(f"{where}.parameters: 约束不满足：{message}")

    nodes_list = _expanded_nodes(spec, params, where)
    nodes: dict[str, DagNode] = {}
    for node in nodes_list:
        if node.id in nodes:
            raise WorkloadError(f"{where}: 重复 op_id {node.id}")
        nodes[node.id] = node
    edges = _expanded_edges(spec, params, set(nodes), where)
    _assert_acyclic(nodes, edges, where)
    return Dag(nodes=nodes, edges=edges, parameters=params)


def load_cases(path: Path, golden_dir: Path) -> list[dict[str, Any]]:
    spec = _read_yaml(path)
    where = str(path)
    raw_cases = _require(spec, "cases", where)
    if not isinstance(raw_cases, list) or not raw_cases:
        raise WorkloadError(f"{where}.cases: 必须是非空数组")
    cases = []
    seen = set()
    for i, raw in enumerate(raw_cases):
        if not isinstance(raw, dict):
            raise WorkloadError(f"{where}.cases[{i}]: 必须是 mapping")
        cid = str(_require(raw, "id", f"{where}.cases[{i}]"))
        if cid in seen:
            raise WorkloadError(f"{where}.cases: 重复 case id {cid}")
        seen.add(cid)
        for key in ("seq_len", "batch", "seed"):
            _as_int(raw.get(key), f"{where}.cases[{i}].{key}")
        golden = raw.get("golden")
        if golden:
            gp = golden_dir / str(golden)
            if not gp.is_file():
                raise WorkloadError(f"{where}.cases[{i}].golden: 声明了 golden 但文件不存在：{gp}")
        cases.append(dict(raw))
    return cases


def load_workload(ref: str | Path, root: str | Path = DEFAULT_WORKLOAD_ROOT) -> Workload:
    root = Path(root)
    path = Path(ref)
    if not path.is_absolute() and not path.exists():
        path = root / str(ref)
    if not path.is_dir():
        raise WorkloadError(f"workload 目录不存在：{path}")
    config = _read_yaml(path / "workload.yaml")
    where = str(path / "workload.yaml")
    if str(config.get("schema_version", "")) != SCHEMA_VERSION:
        raise WorkloadError(
            f"{where}.schema_version: 期望 {SCHEMA_VERSION}"
            f"（收到 {config.get('schema_version')!r}）")
    params = config.get("parameters") or {}
    dag = load_dag(path / str(config.get("dag", "dag.yaml")), params)
    golden_dir = path / str(config.get("golden_dir", "golden"))
    if not golden_dir.exists():
        raise WorkloadError(f"{where}.golden_dir: 目录不存在：{golden_dir}")
    cases = load_cases(path / str(config.get("cases", "cases.yaml")), golden_dir)
    warnings = []
    if config.get("provenance") == "constructed":
        warnings.append("provenance=constructed：参数与权重是构造值，不是上靶实测")
    return Workload(root=path, config=config, dag=dag, cases=cases,
                    golden_dir=golden_dir, warnings=warnings)


def summarize(workload: Workload) -> dict[str, Any]:
    return workload.summary()


def format_summary(summary: dict[str, Any]) -> str:
    p = summary["parameters"]
    lines = [
        f"workload    : {summary['name']}",
        f"model       : {summary.get('model')} ({summary.get('provenance')})",
        f"stage/quant : {summary.get('stage')} / {summary.get('quantization')}",
        "parameters  : " + "  ".join(
            f"{k}={v}" for k, v in p.items() if isinstance(v, int) and not isinstance(v, bool)),
        f"nodes/edges : {summary['nodes']} / {summary['edges']}",
        "kinds       : " + ", ".join(f"{k}={v}" for k, v in summary["kinds"].items()),
        f"weight      : {summary['total_weight_gib']:.2f} GiB (w{p.get('weight_bits', 4)})",
        "activation  : " + ", ".join(
            f"{k}:{v}" for k, v in summary["activation_histogram"].items()),
        f"cases       : {summary['cases']} (golden declared: {summary['golden_declared']})",
    ]
    for w in summary.get("warnings") or []:
        lines.append(f"warning     : {w}")
    return "\n".join(lines)
