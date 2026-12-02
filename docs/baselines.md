# 三静态基线：纸面放置表（I4，v0）

本文档是 PD / AF / PD+Linear 三种基线放置策略的**定义处**：生成器
（`src/akbench/baselines/`）以本表为准，收益指标（SAP）以这三条为分母。

命名沿用 task.md 对 TriForm/Bifocal（arXiv:2607.25498）基线的引用。**decode-only
单卡投影是本仓库的构造**（`provenance: constructed`）：原论文基线面向
prefill+decode 全程与 NPU+PIM 平台，本仓库 v0 场景是单卡 910B + 鲲鹏的 MoE
offload decode，投影映射在 G0（I7）复核，不当作已裁决事实。

## 放置空间声明（M0 验收门 3）

MoE offload decode 的放置决策空间按四个轴展开，v0 覆盖前两个轴：

| 轴 | 取值 | v0 状态 |
|---|---|---|
| 密集路径设备 | attention / router / shared 各自 → NPU 或 CPU | 三基线覆盖两种边界（全保留 / 只留 attention） |
| 专家设备 | 每个 expert → NPU（热驻留）或 CPU（offload） | 三基线覆盖两个极点 + 一个分级点 |
| 切分方式 | none / column_wise / row_wise | 全部 `none`；切分轴留给 M1（R1 只看权重总量） |
| 流拓扑 | 线性双流 / 多流重叠 | 三基线统一为每层 `npu → cpu` 线性双流；重叠是被测方案的优化空间 |

即：三基线在"密集路径 × 专家设备"两轴上张成空间（全 offload / 模块边界 offload /
容量约束下的热驻留），切分与重叠两轴在 v0 退化为常量，是**被测方案超越基线的
合法维度**，不是基线间的区分维度。

## 放置表

| 算子类别 | PD | AF | PD+Linear | kernel（NPU 侧 / CPU 侧） |
|---|---|---|---|---|
| attention | NPU | NPU | NPU | npu_attn_w4 / cpu_attn |
| router | NPU | **CPU** | NPU | npu_router_w4 / cpu_attn |
| shared_expert | NPU | **CPU** | NPU | npu_expert_w4 / cpu_moe_gemv |
| expert（全部 192×52） | **CPU** | **CPU** | 热前缀 NPU + 其余 CPU | npu_expert_w4 / cpu_moe_gemv |
| sharding | none | none | none | — |
| 流 | 每层 npu 流 + cpu 流，线性 | 同左 | 同左 | — |
| CPU 亲和 | 层 `L` → `numa{L mod 节点数}` 全核 | 同左 | 同左 | 每 NUMA 节点 16 核，8 节点轮转 |

- **PD（阶段分离投影）**：decode 阶段的稀疏专家路径（权重占 96%）整体下放，
  密集路径驻留 NPU。不使用激活频率——放置与 workload 冷热数据无关。
- **AF（模块分离投影）**：设备边界取模型模块边界，attention 块在 NPU，
  整个 MoE 块（含门控 router 与 shared）在 CPU。
- **PD+Linear（线性分级）**：PD 分工之上，专家按 `activation_frequency` 线性
  排序，热前缀驻留 NPU 直到容量预算，其余下放。"Linear" = 单一线性切分点
  （无重叠、无动态迁移），对应 MoE offload 文献的热专家常驻策略。

### 与 I3 示例的关系

I3 的 `examples/af_like.json` 把 router 留在 NPU（示意 schema），与本表基线 AF
（router 随 MoE 块下放）不同。**基线以本表为准**；示例仍是 schema 演示用途。
`examples/cold50/cold80` 是固定比例切分（50%/80%），基线 PD+Linear 是容量驱动的
分级（预算装满为止），规则不同。

## PD+Linear 装填规则（确定性）

1. 热专家预算 = `HEADROOM × hbm_budget_gib − 密集路径权重`，`HEADROOM = 0.9`
   （10% 余量给 KV cache/激活值，构造值，G0 复核）；
2. 预算**逐层均分**（层间不抢额度）；预算 ≤ 0 时生成器报错，不静默产出非法方案；
3. 层内按（激活频率降序，expert id 升序）贪心装填，装满为止；
4. 同一 workload + 同一 metadata 输出逐字节确定。

当前 moe-offload（权重 136.68 GiB，预算 80 GiB constructed）的数值：

| 量 | 值 |
|---|---|
| 密集路径（attn+router+shared） | 5.06 GiB |
| 热专家预算 | 66.94 GiB → 每层 1318 MiB |
| 每层热专家 K | 97 / 192（专家 13.5 MiB/个） |
| NPU 侧总权重 | 71.55 GiB（≤ 0.9×80） |
| 热专家激活覆盖率 | 69.6%（5.57 / 8.00） |

**依赖声明**：以上数字全部依赖 I1 的 constructed 80 GiB HBM 预算（910B3 真实
64 GiB 需 T1.6 上靶回填）。回填后 K 与 NPU 侧总量自动收紧（64 GiB × 0.9 − 5.06
≈ 52.5 GiB → K ≈ 76/层），无需改生成器。

## 用法

```bash
akb baseline gen pd        --workload moe-offload -o /tmp/pd.json
akb baseline gen af        --workload moe-offload -o /tmp/af.json
akb baseline gen pd_linear --workload moe-offload -o /tmp/pd_linear.json
```

生成器输出写出前**必须**通过 I3 校验器（R1–R5），不过即生成器 bug（退出码 1，
不写文件）。基线与被测方案走同一 validate→translate→execute 管线（design.md §6.2：
分母没有捷径）。真机 tok/s 锚点由 M1 实测回填 `workloads/metadata/`。
