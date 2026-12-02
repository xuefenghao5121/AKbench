# a+k-bench 任务路书

**文档版本**：v0.1（立项版）  
**定位**：评测模型/调度器在 Kunpeng CPU + Ascend NPU 异构底座上的算子级调度决策质量  
**状态**：待 G0 评审  
**维护人**：待定  
**更新日期**：2026-12-02

---

## 0. 文档信息

| 项 | 内容 |
|---|---|
| 项目名称 | **a+k-bench**（Ascend + Kunpeng Bench） |
| 一句话定位 | 在 Kunpeng CPU + Ascend NPU 真实硬件上，评测“模型/调度器”做出算子级放置、切分与编排决策的质量，而非评测 kernel 生成本身。 |
| 评测对象 | 一个调度器（Scheduler/Planner）：输入阶段感知 DAG + 算子属性 + 硬件状态，输出声明式调度方案（placement / order / sharding）。 |
| 核心交付物 | 调度方案 JSON（标准化 schema），由 bench 翻译为运行时指令并执行。 |
| 核心指标 | 相对静态基线（PD / AF / PD+Linear）的端到端收益、决策稳定性、Host Bound 消除程度、CPU/NPU 利用率剖面、调度决策延迟。 |
| 明确非目标 | 不评 AI 生成 Ascend C kernel 的质量（cann-bench / AscendGYM 的范畴）；不评单算子 HAP；不追求全局理论协同最优上界。 |
| Kernel 策略 | **冻结 kernel 实现库**，调度器只能选、不能改。这是指标可归因的前提。 |

**M0 硬门槛**：调度接口 schema 未定稿、静态基线未跑通、kernel 冻结清单未确认，**不进入 M1**。

---

## 1. 设计依据与关键参考

a+k-bench 的设计依赖以下核心参考基线与学术依据。所有“借鉴”“对标”“差异化”说法均以此为准。

### 1.1 cann-bench：工程框架的主要借鉴对象

| 项 | 地址/引用 |
|---|---|
| CANN 开源社区 | `https://gitcode.com/cann` |
| cann-bench 仓库 | `https://atomgit.com/cann/cann-bench` |
| 评测平台 | `https://cannbench.com` |
| 论文 | *CANN Bench: Benchmarking Agent Generated Kernels against Real NPU and Algorithmic Limits*，arXiv:2607.20518 |

**借鉴点**：三层框架（数据层/评测层/应用层）、Docker 化评测入口、分阶段报告输出（`cann_correctness_eval_*` / `cann_performance_eval_*` / `cann_final_eval_*`）、HAP 锚定式指标思想。  
**切割点**：cann-bench 评测对象是 **AI 生成 Ascend C kernel 的质量**；a+k-bench 评测对象是 **调度决策质量**，kernel 必须冻结。

### 1.2 Bifocal / DOPS：调度决策抽象的核心学术依据

| 项 | 地址/引用 |
|---|---|
| 论文 | *Beyond Prefill-Decode Disaggregation: Dissecting LLM Inference for Heterogeneous Platforms via Dynamic Operator Scheduling*，arXiv:2607.25498，MICRO 2026 |
| 开源代码 | `https://github.com/YIAI-02/TriForm` |

**借鉴点**：阶段感知 DAG、operator-to-device placement、far-focus（远视）决策概念；NPU+PIM 上相对 PD 基线 1.20×–2.23× 几何平均加速，可作为 a+k-bench 初期合理性参照。  
**迁移点**：设备抽象从 NPU+PIM 迁移到 **Kunpeng CPU + Ascend NPU**，并补充 CPU 侧 offload 表示。

### 1.3 Agent.xpu：异构 SoC 调度问题定义的关键参考

| 项 | 地址/引用 |
|---|---|
| 论文 | *Agent.xpu: Efficient Scheduling of Agentic LLM Workloads on Heterogeneous SoC*，arXiv:2506.24045 |

**借鉴点**：operator-accelerator affinity、asymmetric DDR contention、加速器状态可见性不足导致调度困难；其 1.2–4.9× 主动吞吐提升和 91% 反应延迟降低，说明细粒度调度上限，同时警示调度开销必须与收益同框衡量。  
**落地要求**：a+k-bench 必须把 **调度决策延迟** 纳入指标。

### 1.4 AscendGYM：kernel 能力评测的对照边界

| 项 | 地址/引用 |
|---|---|
| 论文 | *AscendGYM: A Cost-Aware Kernel Optimization Benchmark for Real-World Workloads on Ascend NPUs*，arXiv:2611.17621 |
| 开源代码 | `https://github.com/SLAI-AITP/AscendGYM` |

**边界**：AscendGYM 评 Agent 对已有 Ascend kernel 的优化能力（48 个 kernel，STS 指标）；a+k-bench 不评 kernel 实现，kernel 冻结。AscendGYM 是**对照边界**，不是借鉴对象。

### 1.5 vLLM-ascend：执行后端的主要对接目标

| 项 | 地址 |
|---|---|
| 仓库 | `https://github.com/vllm-project/vllm-ascend` |

**要求**：M1 运行时适配层优先围绕 vLLM-ascend 的算子下发与调度接口展开，避免自建运行时带来的不可复现性。

---

## 2. 总体阶段图

```
M0 立项与契约      M1 执行后端与基线     M2 首个 workload 端到端    M3 扩展与调度器接入    M4 报告与 CI 化
(1–1.5 月)         (2 月)                (2 月)                     (2 月)                 (1–1.5 月)
    │                  │                     │                          │                      │
 schema 定稿 ──► 静态基线可复现 ──► MoE offload 跑通 ──► 3 类 workload + 外部调度器 ──► v1.0 发布
 kernel 冻结       Docker 环境固化     归因剖面可用         决策质量指标成型            CI + 报告模板
```

假设核心团队 2–3 人（1 人系统/运行时、1 人 workload/指标、0.5 人基础设施），总周期 **8–10 个月到 v1.0**。硬件资源排队严重时，M1/M2 各加 0.5–1 月缓冲。

---

## 3. 分阶段任务与验收门

### 3.1 M0：立项与契约（1–1.5 月）

**目标**：把“评什么、怎么交、怎么判”写成不可再争议的契约。

**核心任务**

1. **调度接口 schema 定稿**（最高优先级）。定义 `placement`（算子→设备/切分方式）、`order`（执行序列与流划分）、`sharding`（column-wise/row-wise 及所需通信顶点）三个字段组。以 Bifocal 的 stage-aware DAG + operator-to-device placement 为结构参照，但必须扩展 CPU offload：placement 目标增加 `kunpeng_cpu`，sharding 覆盖 CPU 侧 MoE 专家切分。
2. **Kernel 冻结清单**。选定经过验证的 NPU 算子实现（CANN 基线）和 CPU 侧 kernel（NEON/SVE GEMV、MoE 专家计算），锁定版本号。调度器只能从清单内选择，禁止提交物修改 kernel。可复用 cann-bench Season2 中部分经过验证的 Ascend C 算子作为 NPU 侧冻结项。
3. **静态基线定义**。至少实现 PD 分离、AF 分离、PD+Linear 三种规则基线，明确各自放置策略，作为后续所有收益指标的分母。Bifocal 在 NPU+PIM 上报告的 1.20×–2.23× vs PD 可作为初期合理性检查参照量级。
4. **硬件环境清单**。锁定 Kunpeng 型号/核数、Ascend 型号/卡数、CANN 与驱动版本、NUMA 拓扑、DDR 容量与带宽，全部写入配置，不可隐式依赖。
5. **仓库骨架与 Docker 基础镜像**。建立 `workloads/ scheduler-interface/ executor/ metrics/ reports/` 目录；Docker 镜像完成 CPU 绑核、NUMA 亲和、NPU 设备挂载标准化；沿用 cann-bench 的 Docker 化评测入口思路与分阶段报告命名规范。

**验收门（全部满足才进 M1）**

- [ ] schema 有 JSON Schema 文件 + 至少 3 个手写示例方案通过校验；
- [ ] kernel 冻结清单有版本锁定文件；
- [ ] 三种静态基线在纸面推演层面能覆盖 MoE offload 场景的放置空间；
- [ ] Docker 镜像能在目标机器上跑通空 workload 并正确报告设备可见性。

**G0 硬门**：schema 与 kernel 清单未定稿，不进 M1。

**风险与对策**：schema 过早追求完备会导致 M1 拖延。v0 schema 只覆盖 MoE offload 一个场景，预留扩展字段但不实现。

---

### 3.2 M1：执行后端与静态基线跑通（2 月）

**目标**：让 bench 能“接收一份调度方案 → 在真实硬件上执行 → 产出可复现的端到端指标”。

**核心任务**

1. **运行时适配层**。优先对接 vLLM-ascend，实现“声明式方案 → vLLM-ascend 调度指令”翻译。初期只支持单卡 910B + 单路 Kunpeng。适配层内部做薄抽象，隔离 vLLM-ascend 版本升级影响。
2. **指标采集管线**。端到端（TTFT/TPOT/tok/s/P99）、阶段分解（prefill/decode/CPU MoE/NPU compute）、交互开销（CPU↔NPU 传输、host-callback 等待、overlap 掩盖率）、单侧利用率（CPU 内存带宽、NPU HBM 带宽）。**调度决策延迟必须同步记录**，依据 Agent.xpu 对调度开销抵消收益的警示。
3. **静态基线实测**。在 MoE offload 场景下跑通 PD/AF/PD+Linear 三组基线，产出可复现 tok/s 数字并记录方差。目标先复现社区已知量级（单卡 decode 约 13–22 tok/s），验证环境正确性。
4. **可复现性协议**。固化绑核策略、NUMA 配置、page cache 预热（138 GiB 权重常驻）、NPU 驱动版本，写成 `reproduce.md`。同一配置连跑 5 次，tok/s 变异系数需 < 5%。

**验收门**

- [ ] 三种静态基线在同一 workload 上的 tok/s 可稳定复现（CV < 5%）；
- [ ] 指标管线能输出完整四层剖面，各层时间加总与端到端误差 < 3%；
- [ ] 一份手写调度方案能通过 schema 校验并被正确执行；
- [ ] `reproduce.md` 能让第二个人在另一台同配置机器上复现结果。

**风险与对策**：运行时接口不稳定导致适配层反复重写。适配层与运行时之间加薄抽象（`runtime-adapter/`），运行时升级只改适配层内部。

---

### 3.3 M2：首个 workload 端到端 + 归因剖面（2 月）——成败关键门

**目标**：以 MoE offload 为唯一场景，打通“调度方案 → 执行 → 归因”完整闭环，验证 bench 对调度决策有**区分度**。

**核心任务**

1. **MoE offload workload 正式化**。定义 DAG（attention / shared expert / router / 热专家 / 冷专家）、算子属性（计算量、内存访问量、memory-bound 标记）、硬件约束（NPU HBM 占用、CPU 可用核、DDR 带宽）。以 DeepSeek-V4-Flash 为参照模型。Bifocal 的 DAG 构造方法可直接参照。
2. **区分度实验（G2 硬门，本阶段最关键）**。构造至少 4 组差异明显的调度方案（全 NPU、冷专家全 offload、热专家比例 50%/80%、不同 sharding 方式），测量端到端差异。参照 Bifocal 的 far-focus vs near-focus 对比设计，区分“短视调度”与“远视调度”的收益差。**若差异不显著，说明 workload 选择或指标设计有问题，必须在本阶段解决，不得带入 M3。**
3. **归因剖面成型**。对每组方案输出“瓶颈在 CPU 侧 / NPU 侧 / 交互侧”判定，并与实测剖面交叉验证。至少完成一次“调度决策 → 瓶颈转移”的完整归因案例。
4. **决策延迟纳入指标**。记录调度器生成方案本身耗时，评估其是否抵消放置收益。

**G2 门（最关键）**

- [ ] 4 组方案端到端 tok/s 差异 ≥ 15%，且归因剖面能解释差异来源；
- [ ] 至少一份“调度决策改变瓶颈位置”的归因报告；
- [ ] 调度决策延迟被记录并纳入报告；
- [ ] workload 配置可通过 YAML 完整描述，无需改代码即可新增变体。

**不通过处理**：换 workload 或修 kernel 清单，不带病进 M3。优先排查 kernel 冻结清单质量不够或 overlap 未生效，必要时缩小到“单层 MoE”做微基准定位。

---

### 3.4 M3：扩展 workload 与外部调度器接入（2 月）

**目标**：从“一个场景能跑”扩展到“三类场景能区分”，并让外部调度器（含模型驱动）公平接入。

**核心任务**

1. **扩展两类 workload**：
   - **Decode memory-bound 算子放置**：GEMM 留 NPU、MHA 下沉 CPU 的决策空间，考察动态 shape 与 JIT 开销影响。Agent.xpu 的 op-level 亲和性分析可作为算子属性标注参照。
   - **长序列 KV swap 与通信重叠**：block vs token 粒度搬移、swap 触发时机、计算流与通信流并发。
   - 保留 dense 模型（Qwen/Llama）作为低调度自由度对照。
2. **调度器接入协议**。标准化“提交调度器 → bench 调用 → 返回声明式方案 → 执行评分”流程，支持子进程或 HTTP 服务方式接入，bench 不关心内部实现。**Bifocal 开源代码（TriForm）可作为首个外部调度器参考接入对象**，验证协议可用性。
3. **决策质量指标成型**：相对基线收益、跨 workload shape 稳定性（方差）、远视决策占比（诊断性指标）。
4. **一轮外部调度器试用**。至少接入 1 个非静态规则调度器（启发式或简单学习策略），验证接入协议可用，并产出第一份“调度器排行榜”雏形。

**验收门**

- [ ] 三类 workload 均能输出区分度 ≥ 15% 的方案差异；
- [ ] 外部调度器接入全程无需修改 bench 核心代码；
- [ ] dense 对照场景收益接近零（验证归因干净）；
- [ ] 决策质量指标能区分“好调度器”与“静态基线”。

**G3 门**：外部调度器接入协议若不通过，冻结新场景、先修 schema。M3 第一周先做 schema 兼容性回归。

---

### 3.5 M4：报告、CI 化与 v1.0 发布（1–1.5 月）

**目标**：让 bench 成为可被别人使用、可被 CI 调用的工具，而不是内部脚本集合。

**核心任务**

1. **分阶段报告**：单侧基线 → 协同基线 → 调度方案，每阶段独立 JSON/Markdown/HTML。沿用 cann-bench 的 `*_correctness_eval_* / *_performance_eval_* / *_final_eval_*` 命名思路，但报告内容替换为调度决策质量剖面。
2. **CI 集成**：提供 `run.sh` 一键入口，支持“提交调度器 → 自动跑全套 workload → 产出报告”流水线；Docker 镜像打 tag 发布。
3. **文档**：`README`（定位与非目标）、`reproduce.md`（可复现性协议）、`scheduler-interface.md`（接入协议）、`metrics.md`（指标定义与归因方法）。
4. **v1.0 基线数据发布**：公开静态基线和至少一个外部调度器在目标硬件上的完整结果，作为社区参照锚点。可参照 Bifocal 在 NPU+PIM 上的加速比呈现方式，但需明确 a+k-bench 硬件底座是 **Kunpeng + Ascend**，与 Bifocal 的 NPU+PIM 形成对照。

**验收门**

- [ ] 新用户按 README 能在 1 天内跑通全套流程；
- [ ] CI 流水线在无人干预下产出完整报告；
- [ ] v1.0 基线数据可被第三方复现（至少 1 次外部复现尝试）。

**G4 门**：第三方无法复现则延迟发布，补文档与环境固化。

---

## 4. 跨阶段 Go/No-Go 决策门

| 门 | 时点 | 决策问题 | 不通过处理 |
|---|---|---|---|
| **G0** | M0 末 | schema 是否足以表达 MoE offload 全部放置空间？ | 缩范围到单场景，砍扩展字段 |
| **G1** | M1 末 | 静态基线是否可复现（CV < 5%）？ | 不进入 M2，先修环境与可复现性 |
| **G2** | M2 中 | 调度方案差异是否 ≥ 15%？ | 换 workload 或修 kernel 清单，不带病进 M3 |
| **G3** | M3 中 | 外部调度器能否零改核心代码接入？ | 冻结新场景，先修接入协议 |
| **G4** | M4 前 | 第三方能否复现基线？ | 延迟发布，补文档与环境固化 |

---

## 5. 指标基线策略

- **初期锚点**：不用理论协同上界，用“当前最佳已知静态配置”作为分母；v1.0 后再逐步收紧。
- **归因优先于绝对值**：每个 tok/s 数字必须附带“瓶颈在哪一侧”的剖面，否则不录入报告。
- **方差必须报告**：任何收益数字附带 CV 和样本数，单次运行结果不作为结论。
- **调度延迟同框**：调度器生成方案耗时必须与端到端收益一起报告，避免“策略更优、端到端更慢”的假阳性。

---

## 6. 风险登记（按优先级）

| 风险 | 影响 | 缓解 |
|---|---|---|
| 运行时接口频繁变动 | M1 返工 | 适配层薄抽象隔离 |
| 硬件资源排队 | 整体延期 | M1/M2 各留 0.5–1 月缓冲；早期用单卡小规模 |
| 调度差异被 kernel 质量掩盖 | 指标失真 | kernel 冻结清单 + 禁止提交 kernel |
| 调度决策延迟抵消收益 | 假阳性 | 决策延迟纳入指标 |
| workload 区分度不足 | bench 无价值 | G2 硬门，M2 内解决 |
| 精度回归未覆盖 | 方案“快但错” | golden 输出 + 容差校验，纳入 M2 验收 |

---

## 7. 第一周就能做的五件事

1. 写 **schema v0**（只覆盖 MoE offload），找 3 个手写方案做校验；
2. 列 **kernel 冻结清单** 初稿（NPU 侧 CANN 算子 + CPU 侧 NEON GEMV/MoE）；
3. 在目标机器上跑一次 **vLLM-ascend 空跑**，记录设备可见性、驱动版本、NUMA 拓扑；
4. 实现 **PD 静态基线的纸面放置策略**，画出 MoE offload 的 DAG 草图；
5. 定 **G0 评审会** 日期，把 schema 和 kernel 清单作为唯一议题。

---

## 8. 参考资料汇总

| 名称 | 类型 | 链接/引用 |
|---|---|---|
| CANN 开源社区 | 社区 | `https://gitcode.com/cann` |
| cann-bench 仓库 | 代码 | `https://atomgit.com/cann/cann-bench` |
| cann-bench 评测平台 | 平台 | `https://cannbench.com` |
| cann-bench 论文 | 论文 | arXiv:2607.20518 |
| Bifocal / DOPS 论文 | 论文 | arXiv:2607.25498（MICRO 2026） |
| Bifocal / TriForm 代码 | 代码 | `https://github.com/YIAI-02/TriForm` |
| Agent.xpu 论文 | 论文 | arXiv:2506.24045 |
| AscendGYM 论文 | 论文 | arXiv:2611.17621 |
| AscendGYM 代码 | 代码 | `https://github.com/SLAI-AITP/AscendGYM` |
| vLLM-ascend | 代码 | `https://github.com/vllm-project/vllm-ascend` |

---

## 9. 附录：调度方案 schema 字段建议（v0 草案）

```json
{
  "workload": "moe-offload-deepseek-v4-flash",
  "stage": "decode",
  "placement": [
    {
      "op_id": "attn_0",
      "device": "ascend_npu",
      "sharding": "none"
    },
    {
      "op_id": "expert_cold_17",
      "device": "kunpeng_cpu",
      "sharding": "row_wise",
      "cpu_affinity": "numa0-cores0-31"
    }
  ],
  "order": {
    "streams": [
      {"stream_id": "npu_compute", "ops": ["attn_0", "expert_hot_3"]},
      {"stream_id": "cpu_compute", "ops": ["expert_cold_17"]}
    ],
    "overlap_hints": [
      {"producer": "npu_compute", "consumer": "cpu_compute", "type": "callback"}
    ]
  },
  "scheduler_meta": {
    "decision_latency_ms": 0.0,
    "far_focus_steps": 0
  }
}
```

**要求**：该 schema 必须能表达 MoE offload 场景的全部放置空间；v0 只实现此场景，扩展字段预留但不实现。

---

**一句话收束**：这份路书的核心节奏是 **“先契约、再可复现、再区分度、再扩展、最后工具化”**，其中 **G2（区分度 ≥15%）是整个项目的成败点**——如果 bench 无法区分好调度和坏调度，后续工程都是空转。所有引用最终服务于证明：a+k-bench 测的是**调度能力**，不是 kernel 质量。
