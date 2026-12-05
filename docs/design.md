# a+k-bench 设计方案

**文档版本**：v0.1（基于 cann-bench 架构的初版设计，待 G0 评审）
**日期**：2026-12-02
**依据**：`task.md` v0.1（v1.0 范围与验收门，以它为准）、`arch.md`（长期地图）
**参考**：cann-bench 仓库（atomgit.com/cann/cann-bench）README 与目录结构、arXiv:2607.20518 摘要。本文中 cann-bench 的细节以仓库页面所见为准；论文正文未逐条核对。

---

## 1. 设计总纲：一次"倒置"

cann-bench 评的是 **AI 生成的 kernel 代码**：提交物是源码工程，harness 冻结、任务固定，编译/正确性/性能三维加权打分。

a+k-bench 评的是 **调度决策**：提交物是一份声明式方案 JSON，kernel 库冻结、workload 固定，方案经校验、翻译、执行后按决策质量打分。

倒置发生在提交物上，框架可以同构复用：

| cann-bench | a+k-bench | 说明 |
|---|---|---|
| 提交物：kernel 源码工程（`generated_project/`） | 提交物：调度方案 JSON（`plan.json`） | **核心倒置**。提交物从"代码"变为"数据" |
| `tasks/`：`proto.yaml` + `golden.py` + `cases.yaml` | `workloads/`：`workload.yaml` + `dag.yaml` + `cases.yaml` + `golden/` | 任务定义 → 场景定义 |
| compile 阶段（w_c=0.2，失败整批作废） | validate 阶段（语法 + 语义，失败整份作废） | 编译门 → 校验门 |
| functional accuracy（w_f，逐 case 对 golden） | golden 输出对比（容差校验，防"快但错"） | 同构 |
| HAP（w_p，T_HW / T_baseline 双锚定饱和分） | SAP（最佳静态基线锚定 + 暂定上限，见 §6） | 锚定思想迁移，锚点不同 |
| `tasks/metadata/<hardware>.json`（性能基线） | `workloads/metadata/<hw>.json`（硬件指纹 + 约束 + 锚点） | 扩展为三职责 |
| Docker 三镜像 `eval/ base/ dev/`，tag=版本，docker run 即评测 | 同名三镜像，同策略 | 直接沿用 |
| 报告 `cann_{correctness,performance,final}_eval_<ts>.{json,md,html}` | `akb_{correctness,performance,final}_eval_<ts>.{json,md,html}` | 命名规范沿用 |
| 反作弊（OPS_MODE 剥离二进制等） | 结构性免疫：提交物无代码、kernel 清单锁定 | 见 §9 |
| `bench_lab/` 孵化区 | 预留 `workloads/lab/`（M4 后启用） | |

**范围声明**：本方案只覆盖 v1.0（= task.md 的 M0–M4，主场景 MoE offload）。A 域、B1/B2/B5/B6 等长期场景见 `arch.md` 第九节映射，不在本方案内。

> **v0.2 修订（套件化）**：本文描述的「调度方案评测」在套件框架中成为**调度调优层**。
> - 它不再是主分，而是 graph 类 benchmark（如 `deepseek-v4.1-flash-decode`）的 peak 调优手段与分析工具。
> - 主分改为 SPEC 式套件分：相对参考机的 ratio 取几何平均，区分 base/peak，结果按来源分级。
> - 方案 schema 拆为通用核心和 `extensions.<benchmark-id>` 扩展段；R0–R5 由 benchmark 的 `plan_rules` 按需组合；三基线随 MoE 插件提供（`akbench.plugins.moe`）。
> - §6 的 SAP 保留为调优层读数。
>
> 规格见 [suite-spec.md](suite-spec.md)、[run-rules.md](run-rules.md) 和 [benchmark-authoring.md](benchmark-authoring.md)。

---

## 2. 总体架构：三层框架

沿用 cann-bench 的数据层 / 评测层 / 应用层三分，内容替换为调度评测：

```
┌─────────────────────────── 应用层 (Reports & CI) ───────────────────────────┐
│  akb_correctness_eval_*   akb_performance_eval_*   akb_final_eval_*        │
│  (json / md / html)       (json / md / html)       (json / md / html)      │
│  scripts/run_evaluation.sh 一键入口；docker/eval 冻结镜像，tag = bench 版本  │
├─────────────────────────── 评测层 (Executor) ──────────────────────────────┤
│                                                                             │
│  plan.json ──► validate ──► translate ──► execute ──► collect ──► score    │
│              (语法+语义)   (runtime-     (vLLM-      (四层剖面+   (SAP+    │
│               失败整份作废  adapter/)     ascend@910B) 外部计时)   延迟同框) │
│                                                                             │
│  executor/baselines/：PD / AF / PD+Linear 三个内置方案生成器（同一执行路径）│
├─────────────────────────── 数据层 (Workloads) ────────────────────────────┤
│  workloads/moe-offload/：workload.yaml + dag.yaml + cases.yaml + golden/   │
│  workloads/metadata/<hw>.json：硬件指纹 + 容量约束 + 基线锚点              │
│  scheduler-interface/：plan.schema.json + 校验器 + 示例方案                │
│  kernels/frozen.lock.json：冻结 kernel 清单（版本锁定）                     │
└─────────────────────────────────────────────────────────────────────────────┘
```

关键流水线细节：

1. **validate**：两级。语法级（JSON Schema）；语义级（容量/核数/依赖合法性，读 `metadata/<hw>.json` 的约束，见 §5.2）。任何一级失败，整份方案作废并产出 rejected 报告——对应 cann-bench 编译失败整批作废。
2. **translate**：`runtime-adapter/` 把声明式方案翻译为 vLLM-ascend 指令。薄抽象，隔离运行时版本升级（task.md M1 风险对策）。
3. **collect**：指标采集与执行分离。**凡用于打分的量一律由 bench 外部测量**（墙钟、profiler、计数器），方案 JSON 里的自报字段（`scheduler_meta.*`）只作注释，不进评分（对应 task.md §5 与此前评审结论）。
4. **score**：相对静态基线的锚定收益 + 决策延迟同框（§6）。

---

## 3. 仓库骨架

```
AKbench/
├── task.md / arch.md                  # 路书与长期地图（已入库）
├── docs/
│   ├── design.md                      # 本文档
│   ├── baselines.md                   # 三基线的纸面放置表（M0 交付）
│   ├── runtime-matrix.md              # schema 字段 × vLLM-ascend 能力矩阵（M1 第一周交付）
│   └── reproduce.md                   # 可复现性协议（M1 交付）
├── workloads/                         # ── 数据层
│   ├── moe-offload/
│   │   ├── workload.yaml              # 场景参数（模型、stage、量化、批式）
│   │   ├── dag.yaml                   # 阶段感知 DAG + 算子属性（含激活频率）
│   │   ├── cases.yaml                 # 输入变体（序列长度、batch、种子）
│   │   └── golden/                    # 参考输出（按 case 组织）
│   ├── metadata/
│   │   └── hw-910b_kp920.json        # 硬件指纹 + 约束 + 锚点（§4.2）
│   └── lab/                           # 孵化区（预留，M4 前为空）
├── scheduler-interface/               # ── 提交契约
│   ├── schema/plan.schema.json        # JSON Schema（v0 只覆盖 MoE offload）
│   ├── examples/                      # ≥3 份手写示例方案（M0 验收项）
│   └── docs/scheduler-interface.md    # 接入协议（M3 扩展为子进程/HTTP）
├── executor/                          # ── 评测层
│   ├── runtime-adapter/               # vLLM-ascend 薄适配层
│   ├── baselines/                     # pd.py / af.py / pd_linear.py 方案生成器
│   ├── plan_runner.py                 # validate→translate→execute 主流程
│   └── validators/                    # 语法 + 语义校验
├── metrics/
│   ├── collectors/                    # e2e / stage / interaction / utilization
│   └── scoring.py                     # SAP 与总分（§6）
├── kernels/
│   ├── frozen.lock.json               # 冻结清单：kernel id → 实现来源 + 版本
│   └── FREEZE.md                      # 冻结策略与来源说明
├── reports/                           # 报告输出目录（评测时生成）
├── docker/
│   ├── base/                          # CANN toolkit + torch_npu + vLLM-ascend（版本锁定）
│   ├── dev/                           # base + bench 源码 + 工具（交互/CI）
│   └── eval/                          # 冻结 harness：docker run 即评测，tag = bench 版本
├── scripts/
│   ├── run_evaluation.sh              # 一键：校验→执行→报告
│   └── gen_report.sh
├── src/akbench/                       # Python 包：cli / data / eval / report / security
└── tests/
```

M0 就建骨架（task.md 3.1 任务 5 的五个目录 `workloads/ scheduler-interface/ executor/ metrics/ reports/` 全部在内），空目录用 `.gitkeep` 占位，后续里程碑逐个填充。

---

## 4. 数据层设计

### 4.1 workload 包格式（对标 cann-bench 的 task 包）

cann-bench 每个算子任务 = `proto.yaml`（规范）+ `golden.py`（参考实现）+ `cases.yaml`（测试点）。a+k-bench 每个 workload 同构：

- **`workload.yaml`**：模型与场景参数（参照模型、stage、量化格式、batch/序列策略、非调度旋钮如 block size——**这些由 workload 固定，不进方案 schema**，保证收益可归因）。
- **`dag.yaml`**：阶段感知 DAG。节点 = 算子（attention / shared expert / router / experts），边 = 依赖。算子属性：计算量、内存访问量、memory-bound 标记、**激活频率**（固定数据集上实测）。`op_id` 保持中性（`expert_17`，不带冷热前缀）——冷热划分是调度决策，不是 workload 属性。
- **`cases.yaml`**：输入变体（序列长度、batch、请求种子），复现 cann-bench 的逐 case 打分结构。
- **`golden/`**：每个 case 的参考输出，供容差校验（作用对象与绝对/相对容差待 G0 定，见 §11）。

### 4.2 `metadata/hw-910b_kp920.json`：一份文件三个职责

cann-bench 把性能基线放在 `tasks/metadata/<hardware>.json`。a+k-bench 的对应文件扩展为：

1. **硬件指纹**：CPU 架构（x86_64/aarch64，一等字段）/型号/核数/NUMA、NPU 型号/卡数、CANN/驱动/运行时/torch_npu 版本、链路拓扑。报告必须附带指纹，无指纹的结果不录入（task.md §5 归因优先）。
2. **容量约束**：HBM 预算、可用 CPU 核数、DDR 带宽——语义校验的判据（§5.2）。
3. **基线锚点**：三种静态基线在该硬件上的历史中位 tok/s 与 CV，SAP 的分母数据（§6）。初值由 M1 实测写入，之后只在受控条件下更新并记录版本。

---

## 5. 提交契约：scheduler-interface/

### 5.1 schema v0 原则

以 task.md 附录草案为起点，做四处修订：

1. **中性 `op_id`**：`expert_17` 而非 `expert_cold_17`；冷热由方案表达，激活频率由 `dag.yaml` 提供。
2. **自报字段注释化**：`scheduler_meta.decision_latency_ms`、`far_focus_steps` 保留为可选注释字段，**评分用的决策延迟由 bench 外部计时**（M3 协议下 = 发出请求到收到方案的墙钟；M0/M1 手写方案阶段记 null）。
3. **kernel 引用走清单**：placement 条目可带 `kernel_id`，必须能在 `kernels/frozen.lock.json` 中解析，否则语义校验拒绝。
4. **执行语义全覆盖原则**：schema 的每个字段，执行器要么完整执行，要么在 validate 阶段以"运行时能力不足"显式拒绝，**禁止静默忽略**。某字段若 vLLM-ascend 实测不支持，从 v0 schema 中删除（而不是留成死字段）。字段级能力矩阵落在 `docs/runtime-matrix.md`（M1 第一周任务）。

v0 只实现 MoE offload 场景，扩展字段预留不实现（task.md 风险对策）。

### 5.2 两级校验

| 级别 | 内容 | 数据来源 | 失败处理 |
|---|---|---|---|
| 语法 | JSON Schema 校验、必填字段、枚举值 | `plan.schema.json` | 拒绝，产出 rejected 报告 |
| 语义 | HBM 容量（放置后的权重占用 ≤ 预算）、CPU 核数（affinity 不越界）、DAG 依赖顺序合法、`kernel_id` 可解析、sharding 通信顶点自洽 | `dag.yaml` + `metadata/<hw>.json` + `frozen.lock.json` | 拒绝，报告给出违反的具体约束 |

语义校验让"138 GiB 全放 NPU"这类方案在提交期就死掉，而不是运行期。

---

## 6. 指标与评分

### 6.1 采集（四层剖面，M1 指标管线）

- **e2e**：TTFT / TPOT / tok/s / P99。
- **stage**：prefill / decode / CPU MoE / NPU compute 分解。各层加总与端到端误差 < 3%（M1 验收门）。
- **interaction**：CPU↔NPU 传输、host-callback 等待、overlap 掩盖率。
- **utilization**：CPU 内存带宽、NPU HBM 带宽（Agent.xpu 警示的"带宽竞争可见性"）。
- **scheduler**：决策延迟（外部计时）。

每个 tok/s 数字必须附带"瓶颈在哪一侧"的剖面，否则不录入报告（task.md §5）。

### 6.2 评分：SAP（Scheduling-anchored Performance）

cann-bench 的 HAP 是双锚定饱和分：触到解析式硬件极限 T_HW 得 ≥1，低于 PyTorch 基线得 <0.5。调度决策没有解析式上界，所以 v0 用**单锚点 + 暂定上限**的同构形式：

```
门槛：δ_c = 1 若全部 case 通过 golden 容差校验，否则 0（快但错 = 0 分）

收益比：R(w,p) = median over cases [ tok/s(p) / tok/s(best_baseline, w) ]

SAP = clamp(R / 2.0, 0, 1)
      # R = 1（等于最佳静态基线）→ 0.5，与 HAP 在基线处的取值一致
      # R ≥ 2.0（暂定上限）→ 1.0
      # 上限 2.0 是占位锚，量级参考 Bifocal 的 1.20–2.23×；v1.0 后用实测最优方案收紧

延迟惩罚：D = clamp(累计决策延迟 / 端到端时延 / 0.10, 0, 1)
      # 决策开销吃掉端到端 10% 以上，惩罚饱和

PlanScore(w,p) = δ_c · 100 · [ w_p · SAP − w_d · D ]
      # 权重提案 w_p = 0.9, w_d = 0.1，G0 定稿

跨 workload 聚合（M3+）：对 workload 集合取几何平均（同 cann-bench 跨算子聚合）
```

**稳定性不入分**：CV < 5% 是环境质量门（G1），不达标重跑或作废，而不是扣分——环境噪声不应该伪装成调度器缺陷。CV 和样本数随每个收益数字一同报告。

**分母的来源**：三种静态基线各生成方案，走与被测方案**完全相同**的 validate→translate→execute 管线。基线没有捷径，归因才干净。

---

## 7. 应用层：报告与 CI

分阶段报告，命名沿用 cann-bench 规范（`<bench>_<stage>_eval_<timestamp>.{json,md,html}`）：

| 阶段 | 报告 | 内容 |
|---|---|---|
| validate | `akb_correctness_eval_<ts>.*` | 语法/语义校验结果、golden 对比、被拒原因 |
| 性能 | `akb_performance_eval_<ts>.*` | 四层剖面、逐 case tok/s、CV、硬件指纹 |
| 汇总 | `akb_final_eval_<ts>.*` | SAP、相对各基线收益、决策延迟同框、排行榜（M3+） |

CI 入口（M4）：`scripts/run_evaluation.sh <plan.json> --workload moe-offload`，等价于 `bash docker/eval/run.sh ...`；镜像 tag = bench 版本。另设 `akb doctor` 子命令：环境自检（设备可见性、驱动/CANN 版本、NUMA 拓扑、指纹核对），M0 验收门 4（空 workload + 设备可见性报告）由它承担。

---

## 8. Docker 设计（沿用 cann-bench 三镜像）

| 镜像 | 内容 | 用途 |
|---|---|---|
| `docker/base` | CANN toolkit + torch_npu + vLLM-ascend，全部版本锁定 | 底座 |
| `docker/dev` | base + bench 源码 + lint/测试工具 | 开发与 CI |
| `docker/eval` | 冻结 harness，tag = bench 版本 | **docker run 即评测**。挂载 `plan.json`（M3 起挂载调度器），产线内不容改 |

镜像内固化：CPU 绑核策略、NUMA 亲和、NPU 设备挂载、page cache 预热（138 GiB 权重常驻）。

---

## 9. 防作弊：结构性手段

cann-bench 靠 harness 内的检查（如 OPS_MODE 剥离二进制）反作弊。a+k-bench 的提交物是纯数据，多数攻击面在结构上就不存在：

1. **无代码执行**：方案是 JSON，bench 不执行提交物中的任何代码。kernel 不可提交、不可改——只能引用 `frozen.lock.json` 内的 id。
2. **快但错 = 0 分**：golden 容差是硬门槛，"丢掉冷专家换速度"过不了正确性。
3. **打分量全部外部测量**：决策延迟、tok/s、剖面均由 bench 计时/采集，自报字段不进评分。
4. **资源约束前置校验**：容量/核数/依赖在 validate 期强制，方案无法通过超约束配置博取收益。
5. **基线同管线**：分母与分子走同一条执行路径，不存在"基线吃亏"的暗通道。

---

## 10. 与 task.md M0 验收门的对应

| M0 验收门 | 本设计的交付物 |
|---|---|
| schema 有 JSON Schema 文件 + ≥3 手写示例通过校验 | `scheduler-interface/schema/plan.schema.json` + `examples/`（示例含 pd_like / af_like / cold50 / cold80，兼作 M2 区分度实验的方案雏形） |
| kernel 冻结清单有版本锁定文件 | `kernels/frozen.lock.json` + `FREEZE.md` |
| 三基线纸面推演覆盖 MoE offload 放置空间 | `executor/baselines/` 三个生成器 + `docs/baselines.md` 放置表 |
| Docker 镜像跑通空 workload 并报告设备可见性 | `docker/eval` + `akb doctor` |

## 11. 开放问题（G0 议题清单）

1. **决策粒度**：stage 级静态方案 vs 运行中动态重决策。影响 schema（是否要触发条件/有效期字段）、接入协议与决策延迟的定义。倾向：v0 静态，动态作为 v1.0 后扩展。
2. **vLLM-ascend 字段级能力**：`order.streams` / `overlap_hints` / CPU 侧 MoE 执行的真实支持度，M1 第一周出 `runtime-matrix.md`；不支持的字段从 v0 删除。备选参考 Fiddler（arXiv:2502.07135，CPU 冷专家，未核实）。
3. **kernel 清单来源**：cann-bench Season2 算子 vs vLLM-ascend 实际下发的原生算子。倾向后者（清单必须与运行时一致），cann-bench 算子作为对照参考而非执行来源。
4. **golden 容差定义**：作用对象（logits / hidden states / 生成 token）与绝对/相对、逐层还是端到端。
5. **workload 规模**：138 GiB 全量 vs 缩小层数/专家数；"全 NPU"对照与单卡 HBM 的冲突需在此解决。
6. **SAP 参数**：暂定上限 2.0、权重 w_p/w_d、聚合方式，G0 定稿。

---

**一句话收束**：把 cann-bench 的"冻结 harness、评提交物、锚定打分、分阶段报告"整体保留，把提交物从 kernel 代码倒置为调度方案 JSON——于是 kernel 冻结、防作弊、归因干净这三件事从"靠检查"变成"靠结构"，剩下的全部工程量集中在执行器与指标管线的真实性上。
