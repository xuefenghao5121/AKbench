# DAG / workload 数据格式 v0（I2）

I2 的 workload 包由四个文件/目录组成：

```
workloads/<name>/
├── workload.yaml   # 场景固定参数：模型、stage、量化、batch/序列、block size、DAG 维度
├── dag.yaml        # 阶段感知 DAG（节点/边；v0 支持 layer_template 展开）
├── cases.yaml      # 输入变体：seq_len / batch / seed，可选 golden
└── golden/         # 按 case 组织的参考输出；M0 允许为空
```

## workload.yaml

必填：`schema_version: "0.1.0"`、`name`、`parameters`、`dag`、`cases`、`golden_dir`。
`parameters` 是**非调度旋钮**，由 workload 固定，调度方案不能改它：

| 字段 | 含义 |
|---|---|
| `num_layers` | Transformer 层数 |
| `num_experts` | 每层 MoE 专家数 |
| `num_active_experts` | 每个 token 激活的专家数 |
| `hidden_size` / `moe_intermediate_size` / `shared_expert_intermediate_size` | 权重形状 |
| `vocab_size` / `attention_heads` | 模型规模 |
| `weight_bits` | 量化权重位宽（v0：4） |
| `expert_activation_zipf` | 构造激活频率分布的指数；仅 `provenance: constructed` 时使用 |

`provenance`：`constructed`（构造/占位）或 `measured`（上靶实测）。构造值不得写成实测。

## dag.yaml

两种写法：

### 1. `layer_template`（v0 MoE 默认）

```yaml
layer_template:
  nodes:
    - id: "attn_{layer}"
      kind: attention
      weight_shape: [4, "{hidden_size}", "{hidden_size}"]
      activation_frequency: 1.0
    - id: "expert_{layer}_{expert}"
      kind: expert
      repeat: "{num_experts}"
      weight_shape: [3, "{hidden_size}", "{moe_intermediate_size}"]
      activation_frequency: zipf
  edges:
    - from: "attn_{layer}"
      to: "router_{layer}"
    - from: "router_{layer}"
      to: "expert_{layer}_{expert}"
      fanout: true
```

加载器按 `num_layers` 展开每个模板；`repeat` 节点再按专家数展开。占位符：
`{layer}`、`{expert}`、`{layer+1}`、`{num_layers}`、`{num_experts}`、`{hidden_size}` 等。
跨层边指向不存在的 `attn_{layer+1}` 时，加载器在最后一层跳过它——这是层边界，不是错误。

### 2. 显式 `nodes` / `edges`

用于小 fixture 或非 MoE DAG：

```yaml
nodes:
  - id: op_a
    kind: attention
    weight_shape: [4, 128, 128]
    activation_frequency: 1.0
edges:
  - {from: op_a, to: op_b}
```

显式节点必须给出 `weight_shape`（或 `shape`）与 `activation_frequency`（或 `activation`）。

## 节点属性（加载后）

| 字段 | 来源 |
|---|---|
| `id` | 模板 `id` 展开，保持中性（`expert_17`，不带 hot/cold） |
| `kind` | `attention` / `router` / `shared_expert` / `expert` |
| `layer` / `expert` | 展开位置；显式 DAG 为 `-1` / `null` |
| `weight_params` | `prod(weight_shape)` |
| `weight_bytes` | `weight_params * weight_bits / 8` 向上取整 |
| `compute_flops` | 默认 `2 * weight_params`（每 token 一次矩阵乘） |
| `memory_bytes` | 默认等于 `weight_bytes`；可显式覆盖 |
| `memory_bound` | `compute_flops / memory_bytes < 8` |
| `activation_frequency` | 固定值或 `zipf`（按专家分布归一，总和 = `num_active_experts`） |

## 加载与校验

`akbench.workload.load_workload(name, root="workloads")`：

- 必填字段缺失 → `WorkloadError`，消息带 `文件.字段`；
- 重复 `op_id` → 报错；
- 边引用不存在节点 → 报错；
- DAG 有环 → 报错（拓扑排序覆盖数不足）；
- `activation_frequency` 越界 → 报错；
- `num_active_experts > num_experts` → 报错；
- `cases[].golden` 声明了但文件不存在 → 报错；`null` 允许；
- `golden_dir` 不存在 → 报错。

## 展示

```bash
akb workload show moe-offload
akb workload show moe-offload --json
akb workload validate moe-offload
```

摘要包含：模型/规模、节点/边数、算子类型分布、总权重 GiB、激活频率直方图、case 数、声明了但尚未生成的 golden 数。
