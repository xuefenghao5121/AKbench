# 调度方案格式与两级校验（v0，I3）

提交物是一份 JSON 方案；范围只覆盖 MoE offload / decode。字段定义以
`scheduler-interface/schema/plan.schema.json` 为准，本页解释语义和校验规则。

## 方案结构

```json
{
  "schema_version": "0.1.0",
  "workload": "moe-offload",
  "stage": "decode",
  "placement": [
    {"op_id": "attn_0", "device": "ascend_npu", "sharding": "none", "kernel_id": "npu_attn_w4"},
    {"op_id": "expert_0_17", "device": "kunpeng_cpu", "sharding": "row_wise",
     "kernel_id": "cpu_moe_gemv", "cpu_affinity": "numa1-cores16-31"}
  ],
  "order": {
    "streams": [
      {"stream_id": "l0_npu", "ops": ["attn_0", "router_0", "shared_0"]},
      {"stream_id": "l0_cpu", "ops": ["expert_0_17"]}
    ],
    "overlap_hints": []
  },
  "scheduler_meta": {"decision_latency_ms": null, "far_focus_steps": null}
}
```

- `placement`：每个 DAG 算子一条；`device` 为 `ascend_npu` / `kunpeng_cpu`；
  `sharding` 为 `none` / `column_wise` / `row_wise`。CPU 放置必须给 `cpu_affinity`。
- `kernel_id` 可选，但一旦出现必须能在 `kernels/frozen.lock.json` 解析，且适用 kind。
- `order.streams`：数组顺序表示跨 stream 的先后；同一 stream 内 `ops` 的数组顺序表示先后。
- `scheduler_meta`：自报值只作注释；评分用的决策延迟由 bench 外部计时（M3）。
- 所有 op_id 必须中性（`expert_0_17`），冷热由 workload 的 `activation_frequency` 表达，不写进 id。

## 两级校验

### 语法（JSON Schema）

必填、枚举、字段类型、`cpu_affinity` 格式、stream 结构；错误带 JSON 路径。

### 语义

| 规则 | 检查 | 失败示例 |
|---|---|---|
| R1 容量 | 所有 `ascend_npu` 放置的权重 `weight_bytes` 之和 ≤ `metadata.capacity.hbm_budget_gib` | 全专家放 NPU：136.68 GiB > 80 GiB |
| R2 亲和 | CPU 放置有 `cpu_affinity`；`numaN-coresA-B` 在 metadata 的 NUMA 范围内；去重核数 ≤ `cpu_cores_available` | `numa0-cores0-999` 越界 |
| R3 依赖 | 每个 placement 恰好出现在一个 stream；同一 stream 内依赖顺序正确；跨 stream 时，依赖方所在 stream 必须更早；overlap hint 引用存在的 stream | 把 CPU 流放到 NPU 流之前 |
| R4 清单 | `kernel_id` 在冻结清单中，且 kind 适用 | `ghost_kernel` |
| R5 完整性 | placement 覆盖 DAG 全部算子，无遗漏/重复/DAG 外算子 | 删掉 `attn_0` |

`metadata.capacity.hbm_budget_gib` 当前是 I1 的 **constructed 80 GiB 占位**（910B3 真实值需 T1.6
上靶回填）。校验器在字段缺失时拒绝，不会把“无预算”当成“无限预算”。

## 示例

`scheduler-interface/examples/`：

- `pd_like`：专家全部 CPU，attention/router/shared NPU
- `af_like`：attention/router NPU，shared/expert CPU
- `cold50`：前 50% 专家 CPU，其余 NPU
- `cold80`：前 80% 专家 CPU，其余 NPU

反例在 `scheduler-interface/examples-invalid/`：语法、R1–R5 各一条。

## CLI

```bash
akb plan validate scheduler-interface/examples/pd_like.json --workload moe-offload
akb plan validate scheduler-interface/examples-invalid/over_hbm.json --workload moe-offload
akb plan validate ... --json
```

退出码：`0` 全部通过；`1` 语法/语义拒绝或文件错误。

## Q1 状态

v0 只实现**静态方案**（无触发条件字段）。如果 G0 裁决要动态调度，v0 是动态方案的子集，
不需要废弃；动态字段在后续 schema 版本增加。
