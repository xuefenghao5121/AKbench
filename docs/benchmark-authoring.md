# 编写一个 AKbench benchmark

> 目标：新增 benchmark 不改核心代码。只加一个 `benchmarks/<id>/` 目录，必要时附带插件
> Python 文件。核心代码中不出现模型专有算子类型。

## 1. 目录约定

```
benchmarks/<id>/
  benchmark.yaml     必需：声明（见 §2）
  golden.json        agentic 类必需：每个 case 的输出摘要
  baselines.py       graph 类可选：本 benchmark 的基线方案生成器
  ...                graph 类的 workload 可放在 workloads/<name>/，由 benchmark.yaml 引用
```

发现顺序如下，后发现的同 id 会报冲突：

1. 仓库内 `benchmarks/*/benchmark.yaml`；
2. 环境变量 `AKB_BENCHMARK_PATH`（冒号分隔的目录列表）；
3. Python entry point 组 `akbench.benchmarks`：返回 benchmark 目录路径的可调用对象。

## 2. `benchmark.yaml` 公共字段

```yaml
schema_version: "1.0"
id: qwen4-dense-decode           # 全局唯一，小写加连字符
version: "1.0.0"                 # 改定义必须升版本，参考值随之重生成
title: Qwen4 dense decode
domain: B                        # A = 纯 CPU；B = CPU+NPU
phase: decode                    # decode | prefill | mixed | train | rl | agentic
kind: graph                      # graph | analytic | agentic（决定用哪个内置插件）
plugin: null                     # 可选："module:Class" 或 "./file.py:Class"，覆盖 kind 默认实现
model:
  name: qwen4-32b
  provenance: constructed        # 未经确认的规模参数必须标 constructed
primary_metric:
  name: tpot_ms
  unit: ms
  better: lower                  # lower | higher
backends:
  simulated: [host-sim, mock]
  measured: [vllm-ascend, external-cmd]
calibration:
  dimension: tpot_ms             # 真机校准的唯一维度
measurement: >-                  # 真机测法（给上靶人员看）
  ...
```

## 3. 三种内置 kind

### 3.1 `graph`：算子图 + 调度方案

```yaml
kind: graph
workload: workloads/qwen4-dense      # 目录，格式见 docs/dag-format.md
metadata: workloads/metadata/hw-910b_kp920.json
kernels: kernels/frozen.lock.json
baselines: ./baselines.py            # 或 "akbench.plugins.moe:BASELINES"
base_plan: capacity_fill             # base 配置所用的基线名
reference_baseline: capacity_fill    # 调优层逐 case TPOT 对照
plan_rules: [R0, R1, R2, R3, R4, R5]
plan_extension_schema: null          # 可选：plan.extensions.<id> 的 JSON Schema
```

基线模块需要导出 `BASELINES: dict[str, Callable[[Workload, dict], dict]]`。每个函数返回一份
方案 JSON，可借助 `akbench.framework.planning.build_layer_plan(workload, metadata, device_of,
kernel_for, stream_order=(NPU, CPU))` 生成。`stream_order` 是每层两条设备流的顺序。一层里的依赖
若从 CPU 流指向 NPU 流（attention 在 CPU、mlp 留在 NPU），传 `(CPU, NPU)`，否则 R3 会拒绝。

`kernels/frozen.lock.json` 的每个 kernel 带 `device`（`ascend_npu` 或 `kunpeng_cpu`）。
R4 核对方案里的 kernel 和算子所在设备是否一致。

校准用 `calibration.fit`（基线名或预设名）和 `calibration.holdout`（通常是
`./calibration/*.yaml`，相对 benchmark 目录，算进定义哈希）。

DAG 节点的通用属性：

| 属性 | 含义 |
|------|------|
| `kind` | 任意字符串（attention / mlp / expert / optimizer / comm …），核心不解释 |
| `repeat` + `repeat_as` | 按计数展开，`repeat_as` 是模板变量名（默认 `index`） |
| `kv_cache: true` | 该算子每步读全量 KV cache（字节随 seq_len 增长） |
| `activation_frequency` | `[0,1]` 数字，或 `{distribution: zipf, s, count, active}` |

### 3.2 `analytic`：表达式描述的阶段模型（只写 YAML）

```yaml
kind: analytic
variables:                 # 按顺序求值，可引用 case 变量、旋钮、机器常数和前面的变量
  kv_bytes: "num_layers * kv_bytes_per_token_layer * seq_len * batch"
knobs:
  kv_cpu_fraction: {default: "max(0, 1 - free_hbm / kv_bytes)", min: 0, max: 1}
constraints:
  - expr: "npu_resident_bytes <= hbm_budget_bytes"
    message: "NPU 驻留超出 HBM 预算"
phases:                    # device: npu | cpu | link；同 parallel 组取 max，组间相加
  - {name: npu_attn, device: npu, bytes: "kv_bytes * (1 - kv_cpu_fraction)", parallel: attn}
  - {name: cpu_attn, device: cpu, bytes: "kv_bytes * kv_cpu_fraction", parallel: attn}
  - {name: merge, device: link, bytes: "...", transfers: "num_layers * step(kv_cpu_fraction)"}
cases:
  - {id: case_0001, seq_len: 32768, batch: 4}
```

- 每个阶段的耗时 = max(字节/带宽, FLOP/算力) + transfers × 链路固定时延。
- 表达式是受限语法：数字、变量、`+ - * / ** //`、比较、`min max ceil floor log2 step`。
  不支持属性访问和任意函数调用。
- 机器常数变量：`npu_hbm_bw_gbps npu_compute_tops cpu_ddr_bw_gbps cpu_compute_tops
  link_bw_gbps link_latency_us hbm_budget_bytes cpu_cores`。

### 3.3 `agentic`：纯 CPU 任务（Domain A）

```yaml
kind: agentic
task: toolchain          # toolchain | rag（内置任务生成器）
knobs:
  workers: {default: 4, min: 1, max: 512}
cases:
  - {id: case_0001, tasks: 64, records: 400, seed: 11}
```

输出摘要与并行度无关；`golden.json`（`akb-golden/0.1`）用 `akb bench golden <id>` 生成，生成后需人工复核再提交。
`timing_loops` 是定义的一部分（所有提交者相同，不是旋钮）：预热 1 轮之后，每次重复把整批任务跑这么多遍再读墙钟。

## 4. 自定义插件

需要内置 kind 之外的行为时，写一个类继承 `akbench.framework.BenchmarkPlugin`，实现：

| 方法 | 返回 |
|------|------|
| `load()` | 读取数据（构造时调用） |
| `cases()` | case 列表 |
| `build_graph()` | DAG 或 `None` |
| `default_config()` | base 配置 |
| `validate_config(config)` | 错误列表 |
| `run(backend, config, repeats)` | `BenchmarkRun`（逐 case 样本 + 正确性 + 来源） |
| `check_correctness(run)` | 由 `run` 调用，可单独复用 |
| `primary_metric()` | `MetricSpec` |

然后在 `benchmark.yaml` 中写 `plugin: ./my_plugin.py:MyBenchmark`。

## 5. 提交前自检

```bash
akb bench list
akb bench run <id> --backend host-sim      # 或 cpu-native
akb suite reference <suite> --backend host-sim   # 新增或改版后重生成参考值
bash scripts/run_tests.sh
```
