# AKbench 套件规格（v1.0）

> 适用范围：AKbench 从「单一 MoE 调度方案评测」升级后的 SPEC 式基准套件。
> 对客户出具的 A+K 推理系列以第 8 节为准：真实 trace 回放上的 TTFT 与 TPOP。
> 姊妹文档：[运行规则](run-rules.md)、[benchmark 编写指南](benchmark-authoring.md)、
> [结果复现](reproduce.md)。

## 1. 参评对象与两层计分

| 层 | 参评对象 | 产出 | 是否主分 |
|----|----------|------|----------|
| **系统套件层** | 「鲲鹏 CPU + 昇腾 NPU + 软件栈」这台系统（SUT） | 每个 benchmark 的 ratio、套件几何平均分 | **是** |
| **调度调优层** | 一份调度方案 `plan.json`（放置/顺序/亲和） | R1–R5 校验结论、相对 PD/AF/PD+Linear 的 SAP、瓶颈分析 | 否（peak 的合法调优手段） |

- 系统套件分回答「这台机器跑这组模型有多快」。
- 调度调优层回答「这份放置方案好在哪、瓶颈在哪」。它的产物 `plan.json` 可以作为
  graph 类 benchmark 的 **peak 配置**提交，但 SAP 本身不进入套件分。

## 2. 计分公式

对 benchmark \(b\) 的每个 case \(c\)，取主指标中位数 \(m_{b,c}\)（重复次数见运行规则）。

- 越小越好（时延、每步耗时）：\(r_{b,c} = \mathrm{ref}_{b,c} / m_{b,c}\)
- 越大越好（吞吐）：\(r_{b,c} = m_{b,c} / \mathrm{ref}_{b,c}\)

benchmark ratio 是 case 几何平均，套件分是 benchmark 几何平均：

\[
R_b = \Big(\prod_{c} r_{b,c}\Big)^{1/|C_b|}, \qquad
S = \Big(\prod_{b} R_b\Big)^{1/|B|}
\]

- 参考机自身跑分恒为 1.000。比 1 大表示 SUT 比参考机快。
- 任一 benchmark 无效（正确性失败、配置违规、后端不可用），套件分不产出，结果标 `invalid`。

## 3. base 与 peak

| 配置 | 含义 | graph 类 | analytic 类 | agentic 类 |
|------|------|----------|-------------|------------|
| `base` | 统一默认配置，所有提交者相同 | benchmark 声明的 `base_plan` 基线方案 | 旋钮默认值 | 旋钮默认值 |
| `peak` | 受规则约束的调优 | 提交者的 `plan.json`（过 R1–R5） | 旋钮覆盖值（过边界与约束） | 旋钮覆盖值（如 workers） |

- peak 可选，不提交时只报 base。
- peak 配置随结果包归档（含 sha256），审核时复算。

## 4. 来源分级（provenance tiers）

| 等级 | 产生方式 | 可否进入正式结果 |
|------|----------|------------------|
| `simulated` | host-sim / mock / analytic 解析模型，常数为构造值 | 否 |
| `calibrated-sim` | 仿真 + 真机校准系数（`akb calibrate import`） | 否 |
| `measured` | 真机或真实运行时计时（cpu-native、vllm-ascend、external-cmd） | 是（还需满足运行规则） |

- 结果的等级取所有 benchmark 中**最低**的一级。
- `score_class`：
  - `official-candidate`：全部 measured，参考值也是 measured，且满足重复次数、CV 门和正确性。
  - `estimate`：其余情况，`reasons` 字段逐条写明不满足的条件。

## 5. 套件清单（v1）

| 套件 | 域 | benchmark | 类型 | 主指标 |
|------|----|-----------|------|--------|
| `akb-infer` | B（CPU+NPU） | `deepseek-v4.1-flash-decode` | graph | TPOT ms ↓ |
| | | `qwen4-dense-decode` | graph | TPOT ms ↓ |
| | | `kv-offload-longctx` | analytic | TPOT ms ↓ |
| | | `prefill-mixed` | analytic | 请求端到端 ms ↓ |
| `akb-train` | B | `train-step-moe` | analytic | 每步 ms ↓ |
| | | `rl-rollout-switch` | analytic | 每轮迭代 ms ↓ |
| `akb-agentic` | A（纯 CPU） | `agentic-toolchain` | agentic | 任务完成 ms ↓ |
| | | `agentic-rag` | agentic | 任务完成 ms ↓ |

- 模型规模（DeepSeek V4.1 Flash、Qwen4 等）在用户确认前全部标 `provenance: constructed`。

## 6. 组件与数据流

```
suites/<id>.yaml ──► SuiteRunner ──► BenchmarkRegistry ──► benchmarks/<id>/benchmark.yaml
       │                 │                                   (kind = graph | analytic | agentic)
       │                 ├─► Backend（host-sim / mock / cpu-native / external-cmd / vllm-ascend / torch-npu）
       │                 ├─► machines/<id>.yaml（SUT 描述：metadata + 仿真常数）
       │                 └─► reference/<suite>.json（参考机逐 case 主指标 + 定义哈希）
       ▼
results/<suite>-<machine>-<ts>/result.json ──► akb audit（复算 ratio、核对哈希与规则）
```

- 核心代码（`akbench.framework`、`workload`、`plan`、`executor`）不出现 expert / router 等
  模型专有字段。算子类型语义只出现在插件与 benchmark 数据里。
- `tests/test_core_neutral.py` 对核心模块做静态检查，回归防护这一点。

## 7. 版本与兼容

- 套件 `version` 或任一 benchmark `version` 变化，参考值必须重新生成。
- 参考文件里记录每个 benchmark 的 `definition_sha256`。不一致时 SuiteRunner 拒绝出分，
  并提示 `akb suite reference`。
- 旧入口 `akb run / akb baseline / akb plan validate` 保留，作为调度调优层入口。

## 8. 对客户的 A+K 推理系列

我们卖鲲鹏和昇腾。客户决定机器的数，是他们自己的流量上的 TTFT 和 TPOP。
A+K 推理系列的每个 benchmark 都按客户已经跑通的方法产生这两个数。

一个场景固定这六件事：

1. **负载**是客户的 trace。请求何时到、输入多长、输出多长、哪些请求共享前缀，都与业务一致。
2. **运行时**是原生 vLLM。调度、组批、KV 块管理和前缀缓存按这段代码真实执行。
3. **计算换成等待。** 等待多久由被测硬件决定：昇腾的计算和 HBM、鲲鹏的 DDR、机器之间的链路。换代硬件时复用全部场景，只改这份等待。
4. **KV 的格式和编排**与该业务场景相同，块大小、布局和占用与线上一致。
5. **token id 按 token0 规则分配**，前缀命中和缓存复用与业务相同，该走到的复用路径会走到。
6. **通信算进端到端时间**：当前的 EP、PP，以及池化之后传输 KV。

主指标是 TTFT 和 TPOP，越小越好。套件分仍是各场景相对参考机的比值的几何平均。
参考机和被测机使用同一条 trace、同一套 token id、同一种 EP/PP/池化拓扑。

系列按业务场景展开：一条 trace 加上一种服务拓扑（EP、PP、是否池化 KV）就是一个 benchmark。
推理系列对客户出具的分以本节为准。第 5 节里已经能跑的 graph / analytic 条目是内部实现，
它们的 TPOT 几何平均不代替 TTFT/TPOP。

这条路径的运行时开发和校验工作量大。场景、token id 规则、拓扑和两个主指标由本仓库定义并版本化；
执行接在原生 vLLM 上，计算实现为等待。阶段模型不用来复刻 KV 布局、前缀命中和集合通信。
