# I3 迭代报告：方案 schema + 两级校验器

- **日期**：2026-12-02
- **硬件环境**：本机（x86_64，无 NPU；I3 标注 `[无NPU]`）
- **tag**：`i3-done`
- **工期**：计划 5 天 / 实际 1 天

## 功能目标

一份方案 JSON 能被机器判“合法/非法 + 为什么”：语法（JSON Schema）与 R1–R5 语义校验全部落地，
为 G0 硬门提供可执行契约。

## 任务清单

- [x] T3.1 `scheduler-interface/schema/plan.schema.json` v0：placement / order / scheduler_meta，仅 MoE offload
- [x] T3.2 语法校验器：JSON Schema + 字段路径错误
- [x] T3.3 R1 容量：NPU 侧权重 ≤ metadata HBM 预算
- [x] T3.4 R2 亲和：CPU affinity 在 NUMA 拓扑内、去重核数不超可用核
- [x] T3.5 R3 依赖：stream 内/跨 stream 顺序尊重 DAG 依赖边
- [x] T3.6 R4 清单：kernel_id 在 `kernels/frozen.lock.json` 且 kind 适用
- [x] T3.7 R5 完整性：placement 覆盖 DAG 全部算子，无遗漏/重复/多余
- [x] T3.8 手写示例 4 份：pd_like / af_like / cold50 / cold80
- [x] T3.9 反例 6 份：语法、R1、R2、R3、R4、R5 各一条
- [x] T3.10 `akb plan validate <file> --workload moe-offload`
- [x] T3.11 单测：每条规则至少 1 正 1 反；示例全量验收
- [x] 附：`scheduler-interface/docs/plan-format.md`、`kernels/frozen.lock.json` 占位清单

## 验收命令与实际输出

**验收 1**：4 个正例全部通过

```bash
$ for f in scheduler-interface/examples/*.json; do akb plan validate $f --workload moe-offload || exit 1; done
plan        : scheduler-interface/examples/pd_like.json
verdict     : OK
...
```

**验收 2**：6 个反例全部拒绝

```bash
$ for f in scheduler-interface/examples-invalid/*.json; do
    akb plan validate $f --workload moe-offload && exit 1 || true
  done
```

实际拒绝原因：

| 文件 | 规则 | 输出摘要 |
|---|---|---|
| `syntax_error.json` | 语法 | `stage: 'prefill' is not one of ['decode']` |
| `over_hbm.json` | R1 | `NPU 侧权重 136.68 GiB > HBM 预算 80 GiB` |
| `bad_affinity.json` | R2 | `affinity numa0-cores0-999 越出 node0 范围 0-15` |
| `stream_violation.json` | R3 | `依赖 router_0->expert_0_0 跨 stream 顺序反了` |
| `ghost_kernel.json` | R4 | `kernel_id ghost_kernel 不在冻结清单` |
| `missing_op.json` | R5 | `placement 漏掉 1 个算子（如 ['attn_0']）` |

**验收 3**：方案校验单测 + 全量测试

```bash
$ python3 -m pytest tests/test_plan_validate.py -q
................                                                         [100%]
16 passed
$ bash scripts/run_tests.sh
== ruff check ==
All checks passed!
== pytest ==
............................................                             [100%]
44 passed
== all green ==
```

## 设计决定

- **R1 用 metadata 的 `hbm_budget_gib`**：当前是 I1 constructed 的 80 GiB 占位（910B3 真实 64 GiB
  需 T1.6 回填）。校验器在字段为 null 时拒绝，不把“无预算”当“无限预算”。
- **R2 affinity 语义**：`numaN-coresA-B` 必须是 metadata 中该 NUMA 节点的子区间；跨 placement 去重
  后的核数不能超过 `cpu_cores_available`。同一 CPU 池可被多条 placement 引用（例如一层专家共享
  16 核），不被误判为“重复占用”。
- **R3 stream 语义**：stream 数组顺序是全局的跨 stream 顺序；stream 内 ops 顺序是局部顺序。这样
  每层 `npu → cpu → 下一层 npu` 的交替依赖可被机械检查。
- **R4 占位清单**：`kernels/frozen.lock.json` 标 `provenance: tentative`；I4 补来源，G0 裁决。
- **Q1 静态 v0**：schema 无触发条件字段；动态调度若在 G0 被裁决，v0 是它的子集，不废弃。

## 开放问题状态

Q1 在 I3 按静态方案实现（未裁决动态）；Q2/Q3/Q4/Q5/Q6 仍悬置，裁决时点 G0/I7。

## 结论

- 验收：**通过**（4 正例、6 反例、16 项单测、全量 44 passed）
- 进入 I4 的前置满足：I4 三个基线生成器可以直接复用 `akb.plan.validate_file`，输出必须过同一套
  R1–R5 校验；`kernels/frozen.lock.json` 格式已定
- 风险：示例方案基于 136.68 GiB constructed workload 和 80 GiB constructed HBM 上限；T1.6 上靶后
  必须重跑示例（尤其 R1 的边界）
