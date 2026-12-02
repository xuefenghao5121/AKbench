# I2 迭代报告：workload 数据层

- **日期**：2026-12-02
- **硬件环境**：本机（x86_64，无 NPU；I2 标注 `[无NPU]`）
- **tag**：`i2-done`
- **工期**：计划 5 天 / 实际 1 天

## 功能目标

MoE offload workload 以纯数据文件完整描述并可被程序加载校验：DAG、算子属性、输入变体、
golden 目录约定全部落盘；新增变体不改代码。

## 任务清单

- [x] T2.1 `dag.yaml` 格式 + `docs/dag-format.md`
- [x] T2.2 DAG 加载/校验：无环、属性完备、激活频率 ∈ [0,1]、op_id 唯一
- [x] T2.3 `workload.yaml` + `cases.yaml`
- [x] T2.4 MoE offload 初版数据：52 层 × 192 专家，每层激活 8；层数/专家数/激活数全部参数化
- [x] T2.5 `golden/` 目录约定；声明了 golden 但文件缺失会报错
- [x] T2.6 `akb workload show moe-offload`：节点/边、类型分布、权重总量、激活直方图
- [x] T2.7 校验器单测：合法样例 + 重复 op_id / 缺属性 / 频率越界 / 有环 / golden 缺失五类反例

## 验收命令与实际输出

**验收 1**：workload 摘要

```bash
$ akb workload show moe-offload
workload    : moe-offload
model       : deepseek-v4-flash (constructed)
stage/quant : decode / w4a16
layers      : 52  experts/layer: 192  active: 8
nodes/edges : 10140 / 19931
kinds       : attention=52, expert=9984, router=52, shared_expert=52
weight      : 136.68 GiB (w4)
activation  : 0.0-0.2:9880, 0.2-0.4:104, 0.4-0.6:0, 0.6-0.8:0, 0.8-1.0:156
cases       : 4 (golden declared: 0)
warning     : provenance=constructed：参数与权重是构造值，不是上靶实测
```

**验收 2**：workload 单测

```bash
$ python3 -m pytest tests/test_workload.py -q
........                                                                 [100%]
8 passed
```

**验收 3**：全量测试入口

```bash
$ bash scripts/run_tests.sh
== ruff check ==
All checks passed!
== pytest ==
............................                                             [100%]
28 passed
== all green ==
```

## 设计决定

- **模板展开而不是 1 万行 DAG**：`layer_template` + `num_layers/num_experts` 展开，文件可读、可替换规模；
  显式 `nodes/edges` 仍支持，供小 fixture 和非 MoE DAG 使用。
- **中性 op_id**：`expert_{layer}_{index}`，不带 hot/cold；冷热只由 `activation_frequency` 表达。
- **激活频率用 Zipf 构造**：默认 `expert_activation_zipf: 0.5`，保证每个专家频率 ≤1 且每层总和 = 8。
  原先把指数设成 1.15 时头部专家会超过 1，已在加载器里加了上限校验。
- **权重是形状算术**：`weight_params = prod(weight_shape)`，w4 下 `weight_bytes = params * 4 / 8`；
  136.68 GiB 是构造参数的结果，不是上靶实测。
- **golden 只定结构**：`cases.yaml` 的 `golden` 为 `null`；一旦声明路径，加载器强制检查存在。

## Q5 处理

新增 `docs/q5-scale-options.md`：全量 136.7 GiB、缩专家 70.9/54.4 GiB、缩层 68.3/63.1 GiB 等选项，
以及对“单卡 64 GiB 全 NPU 对照”的影响。**Q5 仍悬置，G0 裁决**；I2 只交付参数化与对比依据。

## 开放问题状态

Q1–Q6 均未在 I2 裁决；Q5 已给出参数化方案与选项，裁决点仍为 G0/I7。

## 结论

- 验收：**通过**（命令实际输出如上）
- I2 交付了数据格式、加载/校验器、MoE offload 初版数据、`akb workload` 子命令与单测
- 进入 I3 的前置满足：`dag.yaml` 可被 I3 语义校验器读取；`workload.yaml` 提供非调度旋钮；
  `metadata` 容量字段仍为空，I3 的 R1 容量校验会在字段缺失时明确报错，而不是静默通过
- 风险：所有 MoE 规模与权重是 `constructed`；T1.6 上靶后才可把真实指纹/容量/性能锚点回填
