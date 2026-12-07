# a+k-bench 系统架构设计

**文档定位**：a+k-bench 的长期架构地图。v1.0 的范围、阶段划分和验收门以 `task.md` 为准，场景与里程碑的对应见第九节。

下面按你的架构逻辑——**Kunpeng 作为 Host，两大核心职责 = Agentic Workflow 编排 + NPU 算子调度下发**——画出分层系统架构图，并给出场景到 recipe 的映射关系。

---

## 一、顶层系统架构图

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          报告与 CI 层  (Reports & CI)                          │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│   │ JSON 报告     │  │ Markdown 报告 │  │ HTML 可视化   │  │ CI 流水线 (run.sh)│  │
│   └──────────────┘  └──────────────┘  └──────────────┘  └──────────────────┘  │
├──────────────────────────────────────────────────────────────────────────────┤
│                       指标与评分层  (Metrics & Scoring)                        │
│   ┌─────────────────────┐  ┌─────────────────────┐  ┌──────────────────────┐  │
│   │ Domain A 指标        │  │ Domain B 指标        │  │ 跨域归因 / 对比       │  │
│   │ · 编排延迟 / 吞吐    │  │ · 下发时延 / HostBound│  │ · 瓶颈定位            │  │
│   │ · 工具调用成功率     │  │ · 算子利用率 / 重叠率 │  │ · 调度决策质量         │  │
│   │ · 上下文管理效率     │  │ · Offload 搬运效率    │  │ · 相对基线收益         │  │
│   └─────────────────────┘  └─────────────────────┘  └──────────────────────┘  │
├──────────────────────────────────────────────────────────────────────────────┤
│                        执行引擎层  (Executor / Runtime)                        │
│   ┌───────────────────────────────┐  ┌─────────────────────────────────────┐  │
│   │ Domain A 执行器                │  │ Domain B 执行器                       │  │
│   │ · 纯 CPU 运行时（无 NPU 依赖）  │  │ · vLLM-ascend / xlite 适配层         │  │
│   │ · 工具 Mock / 真实 API 网关    │  │ · CANN Graph / Eager 双模式          │  │
│   │ · 多线程 / 多进程编排 Harness   │  │ · 多流并发 / Host-Callback Harness   │  │
│   └───────────────────────────────┘  └─────────────────────────────────────┘  │
├──────────────────────────────────────────────────────────────────────────────┤
│                    Recipes 层  (场景配置 / Workload 定义)                      │
│   ┌──────────────────────────────────────────────────────────────────────┐    │
│   │  每个 recipe = YAML 配置（场景参数 + 硬件约束 + 指标采集点 + 校验规则） │    │
│   │  例：agentic_tool_orchestration.yaml / moe_offload_dispatch.yaml ...   │    │
│   └──────────────────────────────────────────────────────────────────────┘    │
├──────────────────────────────────────────────────────────────────────────────┤
│                    两大评测域  (Two Evaluation Domains)                        │
│                                                                              │
│   ┌────────────────────────────────────┐  ┌────────────────────────────────┐ │
│   │  Domain A: Agentic Workflow        │  │  Domain B: NPU Operator        │ │
│   │  Orchestration（Host 自身负载）      │  │  Dispatch & Scheduling         │ │
│   │  ≈ SPEC CPU 2026 Agentic 场景       │  │  （Host 驱动 NPU 的调度下发）   │ │
│   │                                     │  │                                │ │
│   │  A1 工具调用编排                    │  │  B1 算子下发 / Host Bound       │ │
│   │  A2 多步推理链调度                  │  │  B2 图模式 vs Eager 混合调度    │ │
│   │  A3 记忆 / 上下文管理               │  │  B3 异构 Offload 调度           │ │
│   │  A4 RAG 检索编排                    │  │  B4 多流并发 / 通信重叠         │ │
│   │  A5 API 网关 / 外部服务协同         │  │  B5 PD/AF 阶段调度              │ │
│   │                                     │  │  B6 训练 / RL 生命周期调度      │ │
│   └────────────────────────────────────┘  └────────────────────────────────┘ │
├──────────────────────────────────────────────────────────────────────────────┤
│                    硬件抽象层  (HAL: Kunpeng + Ascend)                         │
│   ┌────────────────────┐  ┌────────────────────┐  ┌────────────────────────┐  │
│   │ CPU 抽象            │  │ NPU 抽象            │  │ 拓扑 / 亲和抽象         │  │
│   │ · 核绑定 / NUMA     │  │ · 设备可见性        │  │ · CPU↔NPU 链路          │  │
│   │ · 缓存 / 带宽探针   │  │ · CANN 版本         │  │ · NUMA↔HBM 亲和         │  │
│   └────────────────────┘  └────────────────────┘  └────────────────────────┘  │
├──────────────────────────────────────────────────────────────────────────────┤
│                        物理硬件层  (Physical Hardware)                         │
│   ┌────────────────────────────────────┐  ┌────────────────────────────────┐ │
│   │   Kunpeng CPU (Host)                │  │   Ascend NPU (Device)          │ │
│   │   · 多核 / 多 NUMA                  │  │   · 910B / A3 系列             │ │
│   │   · DDR 带宽 / 大容量内存            │  │   · HBM / 多卡互联             │ │
│   └────────────────────────────────────┘  └────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 二、两大评测域的职责边界

你的架构逻辑最核心的一点是：**Domain A 和 Domain B 的"被评测对象"完全不同**。这决定了它们的执行环境和指标设计必须解耦。

| 维度 | **Domain A：Agentic Workflow 编排** | **Domain B：NPU 算子调度下发** |
|---|---|---|
| **被评测对象** | Host CPU 的**编排能力**（工具调用、状态管理、多步推理链） | Host 驱动 NPU 的**调度下发能力**（算子放置、时序、Offload） |
| **执行环境** | **纯 CPU**，NPU 可缺席或仅作被动参考 | **CPU + NPU 真实异构**，NPU 是执行主体 |
| **对标基准** | SPEC CPU 2026 Agentic 探针（SWE Agent / Web-Augmented Agent） | vLLM-ascend 调度栈、Bifocal 的 operator placement |
| **瓶颈画像** | 分支密集、长依赖链、前端压力、内存层次 | Host Bound、算子下发时延、多流重叠、DDR↔HBM 搬运 |
| **调度决策空间** | 工具选择、执行顺序、上下文裁剪、重试策略 | 算子→设备放置、流分配、Offload 粒度、图/Eager 路由 |
| **核心指标** | 端到端编排延迟、工具调用成功率、上下文命中率 | 下发时延、Host Bound 消除率、NPU 利用率、重叠掩盖率 |
| **Recipe 特征** | 工具集定义 + 任务 DAG + 状态管理策略 | 算子 DAG + 放置策略 + 硬件约束 + 量化格式 |

**关键设计原则**：Domain A 的 recipe **不依赖 NPU**，可以独立运行和复现；Domain B 的 recipe **必须绑定 NPU 型号和 CANN 版本**。两者共享 HAL 层和报告层，但执行引擎和指标采集管线是分开的。

---

## 三、Domain A 展开：Agentic Workflow 编排场景

```
Domain A: Agentic Workflow Orchestration（纯 CPU 执行）
│
├── A1 工具调用编排 (Tool Calling Orchestration)
│   ├── 场景：多工具串行/并行调用（搜索→计算→总结）
│   ├── 决策：工具选择、调用顺序、失败重试、结果聚合
│   └── Recipe: agentic_tool_chain.yaml
│
├── A2 多步推理链调度 (Multi-step Reasoning Chain)
│   ├── 场景：ReAct / CoT 循环，每步依赖前步输出
│   ├── 决策：步数预算、提前终止、分支探索
│   └── Recipe: agentic_react_loop.yaml
│
├── A3 记忆 / 上下文管理 (Memory & Context Management)
│   ├── 场景：长对话历史裁剪、摘要、检索注入
│   ├── 决策：保留窗口、摘要时机、检索触发
│   └── Recipe: agentic_context_window.yaml
│
├── A4 RAG 检索编排 (RAG Retrieval Orchestration)
│   ├── 场景：多路检索→重排→拼接→生成
│   ├── 决策：检索路数、重排策略、上下文预算分配
│   └── Recipe: agentic_rag_pipeline.yaml
│
└── A5 API 网关 / 外部服务协同 (API Gateway)
    ├── 场景：并发请求路由、限流、序列化/反序列化
    ├── 决策：连接池大小、批处理策略、超时回退
    └── Recipe: agentic_api_gateway.yaml
```

**Domain A 的评测逻辑**：所有场景在 **Kunpeng CPU 上纯软件执行**，外部工具和 API 用 Mock 服务或本地轻量服务替代，确保可复现。指标聚焦在 **Host CPU 的编排效率**——这恰好对应 SPEC CPU 2026 Agentic 探针"剥离 LLM 推理、只测 CPU 编排"的设计哲学。

---

## 四、Domain B 展开：NPU 算子调度下发场景

```
Domain B: NPU Operator Dispatch & Scheduling（CPU + NPU 异构执行）
│
├── B1 算子下发 / Host Bound (Operator Dispatch)
│   ├── 场景：逐算子下发 vs 图模式，测量 Host 侧下发开销
│   ├── 决策：下发批大小、流分配、是否启用轻量运行时
│   └── Recipe: npu_dispatch_hostbound.yaml
│
├── B2 图模式 vs Eager 混合调度 (Graph/Eager Hybrid)
│   ├── 场景：静态图重放、动态 shape 回退、携图请求排除
│   ├── 决策：请求路由到图还是 Eager、动态补图时机
│   └── Recipe: npu_graph_eager_hybrid.yaml
│
├── B3 异构 Offload 调度 (Heterogeneous Offload)
│   ├── 子场景 B3.1：MoE 专家 Offload（权重→CPU）
│   ├── 子场景 B3.2：KV Cache Offload（状态→CPU）
│   ├── 子场景 B3.3：长上下文稀疏 KV 分层 Offload
│   ├── 决策：放置目标、Offload 粒度、预取时机、热缓冲大小
│   └── Recipe: npu_moe_offload.yaml / npu_kv_offload.yaml / npu_sparse_kv_offload.yaml
│
├── B4 多流并发 / 通信重叠 (Multi-stream Concurrency)
│   ├── 场景：计算流与通信流并发、Host-Callback 重叠
│   ├── 决策：流划分、同步点插入、重叠安全边界
│   └── Recipe: npu_multistream_overlap.yaml
│
├── B5 PD/AF 阶段调度 (Phase Disaggregation)
│   ├── 场景：Prefill/Decode 分离、Attention/FFN 分离
│   ├── 决策：阶段间资源分配、KV 传输策略、负载均衡
│   └── Recipe: npu_pd_af_scheduling.yaml
│
└── B6 训练 / RL 生命周期调度 (Training/RL Lifecycle)
    ├── 场景：Sleep Mode 权重 Offload、FPDT 流水线
    ├── 决策：迁移时机、显存释放粒度、引擎切换策略
    └── Recipe: npu_rl_sleep_mode.yaml / npu_training_fpdt.yaml
```

**Domain B 的评测逻辑**：每个场景都是 **Host（Kunpeng）驱动 NPU（Ascend）** 的真实异构执行。调度器提交声明式方案（placement / order / sharding），bench 翻译为 vLLM-ascend 或 xlite 指令后执行。指标同时采集 **NPU 侧利用率** 和 **Host 侧下发开销**，核心是量化"调度决策是否让两侧硬件都跑得更满、且 Host 开销没有抵消收益"。

---

## 五、场景 → Recipe 映射总表

| 域 | 场景 ID | Recipe 文件 | 执行环境 | 核心指标 | 对标参考 |
|---|---|---|---|---|---|
| A | A1 工具调用编排 | `agentic_tool_chain.yaml` | 纯 CPU | 编排延迟、调用成功率 | SPEC CPU 2026 SWE Agent |
| A | A2 多步推理链 | `agentic_react_loop.yaml` | 纯 CPU | 步数效率、分支命中率 | SPEC CPU 2026 Web-Augmented |
| A | A3 上下文管理 | `agentic_context_window.yaml` | 纯 CPU | 上下文命中率、裁剪开销 | — |
| A | A4 RAG 检索编排 | `agentic_rag_pipeline.yaml` | 纯 CPU | 检索延迟、重排效率 | — |
| A | A5 API 网关 | `agentic_api_gateway.yaml` | 纯 CPU | 并发吞吐、序列化开销 | — |
| B | B1 算子下发 | `npu_dispatch_hostbound.yaml` | CPU+NPU | 下发时延、HostBound 占比 | vLLM-ascend |
| B | B2 图/Eager 混合 | `npu_graph_eager_hybrid.yaml` | CPU+NPU | 图重放命中率、回退开销 | TorchAir / GE |
| B | B3.1 MoE Offload | `npu_moe_offload.yaml` | CPU+NPU | tok/s、CPU MoE 占比、搬运开销 | Bifocal / DeepSeek-V4 |
| B | B3.2 KV Offload | `npu_kv_offload.yaml` | CPU+NPU | 预取命中率、KV 搬运带宽 | vLLM-ascend CPU offload |
| B | B3.3 稀疏 KV 分层 | `npu_sparse_kv_offload.yaml` | CPU+NPU | top-K 命中率、1M 上下文吞吐 | 稀疏注意力分层缓存 |
| B | B4 多流重叠 | `npu_multistream_overlap.yaml` | CPU+NPU | 重叠掩盖率、气泡占比 | 多流并发实践 |
| B | B5 PD/AF 调度 | `npu_pd_af_scheduling.yaml` | CPU+NPU | 阶段切换开销、负载均衡 | PD/AF 异构协同 |
| B | B6 训练/RL | `npu_rl_sleep_mode.yaml` | CPU+NPU | 迁移停顿、显存利用率 | UniOpt / MindSpeed-MM |

---

## 六、Recipe 的统一结构（YAML 模板）

每个 recipe 遵循同一结构，便于执行引擎统一解析：

```yaml
recipe:
  id: npu_moe_offload
  domain: B                    # A = 纯 CPU 编排；B = CPU+NPU 异构
  description: "MoE 专家 CPU Offload 调度评测"

environment:
  cpu:
    model: kunpeng-920
    cores: 128
    numa: 8
    bind_policy: numa_aware
  npu:
    model: ascend-910b
    count: 1
    cann_version: "8.x"
  topology:
    cpu_npu_link: pcie            # 或 hccs
    ddr_bandwidth_gbps: 0

workload:
  model: deepseek-v4-flash
  stage: decode
  quant: mxfp4
  expert_placement_space: [all_npu, cold_offload, hot_50, hot_80]
  sharding: [row_wise, column_wise]

scheduler_interface:
  schema: scheduler-interface/schema.json
  baselines: [pd, af, pd_linear]

metrics:
  e2e: [tpot, tokens_per_sec, p99]
  stage: [prefill_ms, decode_ms, cpu_moe_ms, npu_compute_ms]
  interaction: [cpu_npu_transfer_ms, overlap_ratio, callback_wait_ms]
  utilization: [cpu_ddr_bw_pct, npu_hbm_bw_pct]
  scheduler: [decision_latency_ms, far_focus_ratio]

validation:
  golden: workloads/moe-offload/golden/
  tolerance: 1e-2
  repeat: 5
  cv_threshold: 0.05
```

---

## 七、架构的分层数据流

```
                        ┌─────────────────┐
                        │  调度器 / Agent  │  ← 提交声明式方案或直接运行
                        └────────┬────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              │                                     │
     ┌────────▼────────┐                  ┌─────────▼─────────┐
     │  Domain A 执行器 │                  │  Domain B 执行器   │
     │  （纯 CPU）      │                  │  （vLLM-ascend）   │
     └────────┬────────┘                  └─────────┬─────────┘
              │                                     │
     ┌────────▼────────┐                  ┌─────────▼─────────┐
     │ 工具 Mock / API │                  │ CANN Graph/Eager  │
     │ 多线程编排 Harness│                 │ 多流 / Host-CB    │
     └────────┬────────┘                  └─────────┬─────────┘
              │                                     │
     ┌────────▼────────┐                  ┌─────────▼─────────┐
     │  Kunpeng CPU    │                  │  Kunpeng + Ascend │
     │  （无 NPU 依赖） │                  │  （真实异构执行）  │
     └────────┬────────┘                  └─────────┬─────────┘
              │                                     │
              └──────────────────┬──────────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  统一指标采集 + 归因层   │
                    │  （分域指标 + 跨域对比）  │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  分阶段报告 + CI 输出    │
                    └─────────────────────────┘
```

---

## 八、关键架构决策说明

**① Domain A 必须与 NPU 解耦。** 如果 Domain A 的 recipe 依赖 NPU 存在，它就失去了对标 SPEC CPU 2026 的意义——SPEC 的 Agentic 探针的核心价值恰恰是**在纯 CPU 上量化编排开销**。Domain A 的 CI 应该能在**没有 NPU 的 Kunpeng 机器**上独立跑通。

**② Domain B 的 recipe 必须绑定硬件指纹。** CANN 版本、NPU 型号、CPU-NPU 链路类型（PCIe vs HCCS）、NUMA 拓扑都会显著影响下发时延和 Offload 效率。recipe 中不锁定这些变量，结果不可比。

**③ 两域共享 HAL 和报告层，但执行引擎分离。** HAL 层统一暴露 CPU 核绑定、NUMA 亲和、NPU 设备可见性等原语；报告层统一 JSON/Markdown/HTML 输出格式。但 Domain A 的执行引擎是**纯 CPU 多线程 Harness**，Domain B 的是 **vLLM-ascend 适配层**，两者不共用代码路径，避免 Domain A 被 NPU 依赖污染。

**④ Recipe 是场景的唯一入口。** 同一场景族内新增变体 = 新增一个 YAML + 可选的 golden 输出，**不改执行引擎代码**；新增场景族（执行语义不同）则需要新的执行器代码和方案 schema 扩展，再由 YAML 暴露其参数。这是保证 bench 可扩展性的关键——你列出的 11 个场景执行语义各不相同，如果每个变体都要改代码，维护成本会迅速失控。

**⑤ 跨域归因是差异化价值。** 单个场景的指标只能回答"这个场景快不快"；跨域对比才能回答"Kunpeng 作为 Host，在编排负载和调度负载之间的资源竞争如何"——例如，当 Agentic 编排（Domain A）与 NPU 下发（Domain B）**并发运行**时，CPU 核争抢如何影响下发时延。这个**混合负载场景**（A+B 同时跑）可以作为 v1.0 之后的一个高阶 recipe，但它依赖两域先各自独立跑通。

**⑥ 套件化（v1.0 起）：两层计分 + 插件契约。** 参评对象升级为「鲲鹏 + 昇腾 + 软件栈」系统。
- 主分是 SPEC 式套件分：每个 benchmark 相对参考机的 ratio，再取几何平均，区分 base 和 peak。
- 原调度方案评测（plan.json、R1–R5、PD/AF/PD+Linear、SAP）退为可选的调优与分析层，是 graph 类 benchmark 的 peak 调优手段。
- Domain A、B 共用同一个 benchmark 插件接口（`benchmarks/<id>/benchmark.yaml` + `akbench.framework`）、同一套来源分级（simulated / calibrated-sim / measured）和同一种结果包。执行后端仍然分离：A 域走 `cpu-native`，B 域走 host-sim 或 vllm-ascend。
- ④ 中「新增变体只加 YAML」由插件契约在代码层兑现：analytic 类 benchmark 只写 YAML；graph 类只加 DAG 数据和可选的基线文件；核心代码不感知 expert 等算子类型。

规格见 `docs/suite-spec.md`、`docs/run-rules.md`、`docs/benchmark-authoring.md`。

**⑦ 对客户的推理分按客户的评估逻辑出。** 客户用真实 trace 回放原生 vLLM，把 GPU 计算换成等待，用 token0 的 id 分配保住前缀命中，并把 EP、PP 和池化后的 KV 传输算进端到端时间，从而得到 TTFT 和 TPOP。A+K 推理系列按这六件事定义每个场景。被卖的硬件只出现在等待和带宽里：同一条 trace、同一套 token id、同一种拓扑，换昇腾与鲲鹏的参数，TTFT 和 TPOP 的比值就是硬件差。详见 `docs/suite-spec.md` 第 8 节。

## 九、与 task.md 的里程碑映射

**原则**：v1.0 的范围、阶段划分和验收门以 `task.md` 为准，本节只说明本文档的 11 个场景分别落在哪个阶段。v1.0 之后的顺序是建议，待评审；其中每个场景启动前，需按 task.md 的形式补充各自的验收门。task.md 的 G2（区分度 ≥ 15%）不通过时，不启动任何 v1.0 后场景。

**术语对应**：本文档的 recipe 即 task.md 的 workload 配置（YAML）；本文档 B 域的"适配层"即 task.md 的 `runtime-adapter/`。

| 场景 | 对应 task.md 内容 | 阶段 | 说明 |
|---|---|---|---|
| **B3.1 MoE Offload** | M0–M2（G0–G2） | v1.0 | v1.0 主线，G2 区分度的验证对象 |
| **B3.2 KV Offload** | M3 "长序列 KV swap 与通信重叠" | v1.0 | |
| **B4 多流重叠** | 各 workload 的决策维度与指标（`order.streams`、overlap 掩盖率） | v1.0 | 不作为独立场景 |
| **B5 PD/AF** | M0 三种静态基线（PD / AF / PD+Linear） | v1.0（作为基线） | 在 v1.0 中是收益的分母，不是场景 |
| **B3.3 稀疏 KV 分层** | 无 | v1.0 后 · 1 | 复用 KV offload 的运行时与指标管线 |
| **B1 算子下发 / Host Bound**、**B2 图/Eager 混合** | 无 | v1.0 后 · 2 | 同一硬件，需新建下发微基准 |
| **A1–A5 Agentic 编排** | 无 | v1.0 后 · 3 | 纯 CPU，可与 1–2 并行；被评测对象待定 |
| **B5 作为独立场景** | 无 | v1.0 后 · 4 | 需多卡或多实例 |
| **A+B 混合负载** | 无 | v1.0 后 · 5 | 依赖 A、B 两域各自跑通（第八节⑤） |
| **B6 训练 / RL** | 无 | v1.0 后 · 6 | 需训练集群，硬件等级不同 |

task.md 中有、本文档尚未覆盖的两项：

- **M3 "Decode memory-bound 算子放置"**（GEMM 留 NPU、MHA 下沉 CPU）：最接近 B3，需补一个子场景。
- **M3 dense 模型对照**（Qwen/Llama）：验证归因干净性的对照场景，不单独占场景 ID。

**v1.0 期间建议提前带入的最小项**（为后续场景铺路，待评审）：

1. workload YAML 增加 `domain` 字段和环境指纹（硬件拓扑、CANN/驱动、运行时与 torch_npu 版本）。
2. HAL 把纯 CPU 原语（核绑定、NUMA 亲和）与 NPU 原语（设备可见性、CANN 版本）分开，使 A 域将来能跑在无 NPU 的机器上。
3. 指标管线记录按线程/核的 CPU 占用与绑核情况，供混合负载场景做资源争抢归因。

---

**一句话收束**：这张架构图的核心是**用 Domain A / Domain B 的二分法，把"Kunpeng 作为 Host 的两大职责"映射为两套解耦的评测管线**——A 域纯 CPU 对标 SPEC 2026 Agentic，B 域 CPU+NPU 对标算子调度下发；两域共享 HAL、recipe 格式和报告层，但执行引擎和指标采集各自独立，最终通过 recipe 矩阵覆盖 11 个具体场景。
