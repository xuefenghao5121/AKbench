# host-sim 适配层设计：无 NPU 的 CPU 平台可评测 benchmark（I5.5 / T5s.1）

**文档版本**：v0.2（T5s.2–T5s.8 已实现并回填实现约定）
**日期**：2026-12-04
**状态**：代码已落地（16 项专项测试，全量 104 passed）；路线图归属待 G0 追认（见 §14）
**关联文档**：[design.md](design.md) §3/§5/§6、[runtime-matrix.md](runtime-matrix.md)、[workplan.md](workplan.md) §1.5、[task.md](../task.md) §3.1–3.2

---

## 1. 背景与定位

### 1.1 为什么需要这一层

项目的核心目的是做出一个 **在 CPU 平台上即可评测调度方案的 benchmark，无 NPU 是需求而非妥协**；
真实 910B+鲲鹏硬件的角色是**校准源**——用真机微基准标定仿真常数、验证预测误差，
而不是评测的唯一环境。

现有两个执行端点之间存在断层：

| 适配层 | 主机运行时 | 设备时延 | 可用环境 |
|---|---|---|---|
| `MockAdapter`（I5 已落地，`src/akbench/executor/mock_adapter.py`） | 无：`translate` 一次性纯函数转换，无队列/下发/回收动作 | 逐层聚合 roofline，无逐 op 时间线、不读 `stream_id`、overlap 恒 0 | 任意机器 |
| vLLM-ascend 真机 adapter（M1，`task.md` §3.2） | 真实下发/回收 | 真机墙钟实测 | 仅 910B+鲲鹏目标机 |

断层带来两个问题：

1. **CPU 平台评不出主机侧代价**。命令物化、按流入队、affinity 应用、跨设备 staging、
   完成出队、callback、输出装配这些"算子下发前与回收后"的真实流程完全不存在，
   而它们正是调度编排（streams/overlap/亲和）产生开销或收益的地方。
2. **M1 上靶缺少骨架预演**。`runtime-matrix.md` 能力矩阵 6 项全标"未验证"（Q2 悬置），
   流语义、host-callback、overlap 的接口形状没有任何无 NPU 环境可以打磨。

### 1.2 定位：三层 adapter 中的中间层

```
MockAdapter   方法学回归床：单调性/管线/评分正确性，不预测性能（保留不动）
HostSimAdapter 本文档：主机流程真实执行（墙钟实测）+ 设备时延逐 op 仿真（虚拟时钟）
VllmAscendAdapter M1：主机流程与设备时延全部真机实测，并作为 host-sim 的校准源
```

HostSimAdapter 实现同一个 `RuntimeAdapter` Protocol（`src/akbench/executor/__init__.py`），
通过 pipeline 已有的 `adapter=` 注入点接入（`pipeline.py` 的 `run_evaluation`），
**不改动校验、基线生成、评分、报告命名任何既有主干**。MockAdapter 原样保留，
两套数字可同方案对照。

### 1.3 真机校准的闭环（本层存在的终极理由）

```
CPU 平台：host-sim 产出调度排名（仿真时间线 + 实测主机段）
                │ 常数为 constructed，结论带 synthetic
                ▼
M1 上靶：真机微基准 → 逐 kernel/shape 实测时延 → 标定常数文件（provenance: measured）
                │
                ▼
CPU 平台：host-sim 加载标定常数重跑 → 预测误差过门后，排名升级为可信预测
```

## 2. 目标与非目标

### 2.1 目标

1. 无 NPU、无 Docker 的纯 CPU 环境（x86_64 / aarch64 均可）一条命令完成
   validate→translate→dispatch→simulate→recycle→score→report 全链路。
2. **主机段真实执行并墙钟计时**：逐 op 命令物化、按 stream 入队、`cpu_affinity`
   应用校验、跨设备传输 staging、完成出队、callback 处理、输出装配。
3. **设备段逐 op 仿真**：每个 op 独立计算 roofline 时延并推入虚拟时钟，
   多 stream 独立时间线推进，传输/callback 作为显式事件排队。
4. 张量**元数据**真实流动（shape/dtype/驻留设备/字节数），不做任何数值计算。
5. 指标严格分栏：`host_measured_*`（实测）与 `device_simulated_*`（仿真）分开落报告，
   provenance 各自标注，不可混写。
6. 与 MockAdapter 同方案、关闭 overlap 时，仿真时间线的逐层聚合结果与 mock 数值可对照
   （允许浮点误差，不允许方向性分歧）。

### 2.2 非目标

1. 不实现任何真实数值 kernel（不引入 numpy/torch 依赖，不碰 `kernels/` 冻结策略）。
2. 不做 prefill/TTFT 建模（沿用 mock 现状 `ttft_ms=None`，M1 范围）。
3. 不做功耗/温度/DRAM 竞争的微观建模；DDR 竞争只通过常数与利用率体现。
4. 不替代 M1 真机 adapter，不产出可引用为"真机性能结论"的数字。
5. v0 不实现动态重决策（Q1 已按静态 v0 落地），只消费静态方案 JSON。

## 3. 总体架构与数据流

```
plan JSON（已过 R1–R5）
  │
  ▼ translate（真实主机段开始，perf_counter 区间 D0）
命令物化：plan 条目 × DAG 节点 → 带 TensorSpec 的 HostOp 列表
  │ （D1）按 stream 入队 → StreamQueue[]；应用/校验 cpu_affinity
  │ （D2）跨设备边识别 → 生成 BufferRef staging 描述（不搬真实数据）
  ▼
虚拟时钟事件引擎（仿真段，无墙钟依赖，确定性）
  │  逐 op：compute 事件（roofline，逐 op 粒度）
  │  跨设备：transfer 事件（link 带宽计时）
  │  overlap_hints：callback/copy/event 事件（provisional，默认关闭掩盖）
  │  多 stream 时间线按依赖与 stream 顺序推进
  ▼ recycle（真实主机段，perf_counter 区间 R0）
完成事件出队 → callback 处理 → 输出 BufferRef 装配 → golden 比对钩子
  │
  ▼
CaseMetrics（host_measured / device_simulated 分栏）→ 既有评分与报告链路
```

主机段的三个计时区间（dispatch D0–D2、recycle R0、以及二者之间的仿真墙钟开销）
逐 case 记录。仿真段本身的 Python 执行耗时也实测记录（作为工具链开销），
但**不进入任何仿真时间线**。

## 4. 核心数据模型

新增包 `src/akbench/executor/host_sim/`，全部为纯数据结构与纯函数，单测可覆盖。

### 4.1 张量元数据（不持有数值缓冲）

```python
@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]      # 由 case(batch, seq_len) × workload parameters 推导
    dtype: str                  # v0: "fp16" / "w4a16"（权重）
    bytes: int                  # 显式字节数，派生自 shape×dtype，禁止隐式估算
    producer: str | None        # 产出该张量的 op_id

@dataclass(frozen=True)
class BufferRef:
    spec: TensorSpec
    location: str               # "host" | "device" | "in_transit"
    transfer_event_id: str | None
```

形状推导只使用现有数据：`workload.dag.parameters`（`hidden_size=6144` 等，
见 `workloads/moe-offload/workload.yaml`）与 case 的 `seq_len/batch`；
attention 的 KV 形状沿用 mock 既有规则（K+V fp16，随 `seq_len` 增长）。
**没有数值缓冲、没有内存分配**，BufferRef 只是位置标签，staging 是元数据状态迁移。

### 4.2 事件与时间线

```python
@dataclass(frozen=True)
class SimEvent:
    event_id: str
    kind: str                   # "compute" | "transfer" | "callback" | "event_sync"
    op_id: str | None
    stream_id: str
    start_ms: float             # 虚拟时钟时间（仿真值，非墙钟）
    duration_ms: float
    device: str                 # "ascend_npu" | "kunpeng_cpu" | "link"

@dataclass
class Timeline:
    streams: dict[str, list[SimEvent]]     # 每条 stream 一条有序事件链
    crossings: int                         # 主机↔设备往返次数（对齐 mock 口径）
```

### 4.3 主机段实测计时

```python
@dataclass(frozen=True)
class HostPhaseTiming:
    dispatch_ms: float          # D0+D1+D2：物化/入队/affinity/staging
    simulate_wall_ms: float     # 事件引擎自身的 Python 墙钟开销（工具链观测用）
    recycle_ms: float           # 出队/callback/装配
    repeats: int                # 重复次数（主机段噪声评估，见 §6.3）
```

## 5. 虚拟时钟与逐 op 时延模型

### 5.1 常数来源与复用

复用 `MockParams`（`mock_adapter.py`）的五个 constructed 常数与 roofline 公式
`max(字节/带宽, FLOP/算力)`，但：

- mock 现状按 (layer, device) 聚合后一次求 max；host-sim **逐 op 求时延再入时间线**，
  聚合口径下沉，公式与常数不变。
- **包络分配规则（实现约定）**：同 (layer, side) 的侧包络
  `envelope = max(Σ字节/带宽, ΣFLOP/算力)` 与 mock 严格同式；逐 op 事件时长按
  各 op 自身 roofline 占比分配：`d_i = envelope × raw_i / Σraw`。
  因此事件序列是逐 op 的，而侧/层聚合值与 mock 逐位对齐（单测 rel 1e-12）。
- 常数集中到新的 `HostSimParams`（字段与 `MockParams` 对齐，外加
  `overlap_enabled: bool = False`、`host_repeat: int = 5`），
  保证两套适配层可共用同一份未来的真机标定文件（见 §9）。

### 5.2 时间线推进规则（v0，overlap 关闭）

1. 同一 stream 内事件严格串行：后一事件 `start = 前一事件 end`。
2. 不同 stream 之间按 plan 的 `order.streams` 数组顺序建立跨流次序
   （R3 已保证不存在依赖违例，host-sim 不重复裁决、只消费）。
3. 同一 layer 两侧都存在算子时，在两侧 compute 事件之间插入两个 `transfer` 事件
   （激活值往返，字节数与链路带宽口径与 mock 完全一致：fp16 hidden、`link_bw_gbps`）。
4. `crossings`、三侧利用率（`npu_hbm/cpu_ddr/link`）的定义与 mock 对齐，
   保证 §2.1 第 6 条的可对照性。
5. 逐 op 仿真后，按 case 汇总 `tpot_ms = 时间线末端虚拟时间`，
   `tok_s = batch×1000/tpot_ms`，公式与 mock 相同。

### 5.3 overlap 与 callback（provisional，默认关闭）

plan schema 已定义 `order.overlap_hints`（`producer/consumer/type`，
type ∈ callback/copy/event，见 `scheduler-interface/schema/plan.schema.json`）。
host-sim 是仓库里第一个**消费**该字段的适配层：

- 默认 `overlap_enabled=False`：收到 hints 只计数、不掩盖，报告显式标注
  `modeled=false`，行为与 mock 现状一致。
- 显式开启后：同层两侧 compute 事件在各自设备流上并行（虚拟时钟不再单线串行），
  link 流传输事件自层起点并行排入；**层耗时公式**
  `layer_ms = max(env_npu, env_cpu) + max(0, xfer_ms − max(env_npu, env_cpu))`，
  被掩盖的传输量计入 `interaction.overlap_masked_ms`；`callback/event` 类 hint
  预留计数位，v0 不产生等待事件。所有 overlap 产物打 `provisional: true`，
  因为 Q2（vLLM-ascend 真实支持度）未裁决，语义可能在 G0/M1 被推翻。
- 开启 overlap 的运行在报告里必须同时给出开关状态，禁止与关闭运行混排排名。
- 实测（cold50，constructed 常数）：case_0001 TPOT 38.98→20.40 ms，
  中位 tok/s 25.263→49.008；传输 0.0399 ms 被完全掩盖。仅作机制演示，非性能结论。

## 6. 真实主机段（墙钟测量）

### 6.1 dispatch 阶段动作（对应"算子下发前"）

1. 逐 op 物化 HostOp：从 `OpCommand`（含 `kernel_id/cpu_affinity/stream_id`，
   定义于 `executor/__init__.py`）与 DAG 节点属性构造，附 TensorSpec。
2. 按 `stream_id` 入 StreamQueue；校验 `cpu_affinity` 字符串
   （`numaN-coresA-B` 格式，R2 已验合法性，这里做应用位记录，不真的调 syscall 绑核——
   v0 只记录"将应用的亲和映射"，真绑核留 M1 容器标准化）。
3. 扫描 DAG 边识别跨设备生产者-消费者，生成 BufferRef 的 staging 描述与 transfer 事件。

### 6.2 recycle 阶段动作（对应"回收后"）

1. 按时间线完成顺序出队，维护 BufferRef 的 location 状态迁移。
2. 处理 callback 事件（overlap 关闭时即时完成，仅记录动作）。
3. 装配 case 输出：沿用 mock 的确定性合成输出（SHA256 摘要，4 浮点）作为 golden 钩子占位，
   钩子接口与 `pipeline.check_golden` 对齐，M1 替换为真实输出时不改主机段骨架。

### 6.3 计时纪律

- 一律 `time.perf_counter()` 配对计时，单位 ms，逐 case 记录。
- 主机段默认重复 `host_repeat=5` 次取中位数，并报告 CV；
  仿真时间线本身确定性、不重复（重复的只是主机流程）。
- **实测值只展示、不进评分**（M1 前纪律，见 §7.3），因此主机段噪声不会污染排名，
  CV 仅用于评估主机流程自身的稳定性。

## 7. 指标分栏与报告扩展

### 7.1 CaseMetrics 扩展（向后兼容）

`CaseMetrics`（`executor/__init__.py`）现有字段保持不动，新增可选字段：

```python
host_measured: dict | None = None      # dispatch_ms / recycle_ms / simulate_wall_ms / cv
device_simulated: dict | None = None   # 逐 op 时间线摘要：事件数、各 kind 时长、overlap 状态
trace_path: str | None = None          # 完整事件轨迹文件（可选，见 7.4）
```

MockAdapter 产出的报告新字段为 `None`，旧报告与旧 schema 不受影响。
现有 `stage/interaction/utilization/tok_s/tpot_ms` 继续承载**仿真时间线的聚合值**，
评分函数 `scoring.py` 零改动。

### 7.2 report.schema.json 改动点

- `fingerprint` 增加可选 `host_sim_params`（与现有 `mock_params` 并列）。
- performance 报告的 case item 增加可选 `host_measured`、`device_simulated` 属性
  （schema 现为宽松 object，需补 required 子字段定义）。
- 顶层 `synthetic` 语义不变：**只要评分时间线来自仿真就保持 `true`**；
  实测事实通过 `host_measured.provenance = "measured (wall clock)"` 子字段表达，
  不允许把顶层标成 false 造成"整份报告已真机验证"的误读。

### 7.3 评分纪律（红线）

1. 评分只消费仿真时间线产出的 tok/s（synthetic）；`host_measured_*` 在 M1 前
   **只展示不入分**，与 design.md §5.1"凡用于打分的量一律外部测量"不冲突——
   因为仿真分本来就带 synthetic 标记，不声称是真机测量。
2. `decision_latency_ms` 仍只认 pipeline 外部计时入参，主机段计时不得灌入该字段
   （T5.8 暗道防线继续有效）。
3. M1 真机 adapter 落地后，是否把实测主机开销并入评分，属 G0 后单独裁决项，
   本设计不预设。

### 7.4 事件轨迹

完整 SimEvent 列表（万级事件）不进报告 JSON，避免膨胀；需要时用 `--trace`
单独写 `akb_trace_<ts>_<uuid6>.json`，报告 case 项回填 `trace_path`。
注意一次 `run_evaluation` 中 adapter 被调用 4 次（被测方案 + 3 基线），
因此每次 `--trace` 运行产出 4 个 trace 文件，各自包含 4 个 case 的完整事件。

## 8. pipeline 与 CLI 接入

- CLI（`src/akbench/cli.py` 的 `run` 子命令）新增 `--host-sim`，与 `--mock` 互斥；
  两者都不给时维持现状（退出码 2，提示真机 adapter 未实现）。
- `run_evaluation` 已有 `adapter=` 注入点，新增分支构造 `HostSimAdapter(HostSimParams())`；
  基线分母走同一 adapter、同一路径（design.md §6.2"分母没有捷径"）。
- fingerprint 的 `host_note` 按 adapter 名称区分；`host_arch` 继续取 `platform.machine()`。
- 三基线生成器、R1–R5 校验、报告命名与落盘逻辑零改动。

## 9. 真机校准回路（M1 回流协议）

### 9.1 标定数据的产生

M1 在目标机上对 `kernels/frozen.lock.json` 的每个 `kernel_id` 跑微基准，
按 (kernel, shape 档位, device) 实测时延与带宽，产出标定文件：

```
workloads/metadata/calibration-hw-910b_kp920.json
```

建议字段：`schema_version`、`target_hw`（引用 hw 指纹）、`provenance: "measured"`、
`constants`（五个带宽/算力常数的实测值与采集日期）、`per_kernel`（kernel_id →
shape 档位 → 实测中位时延/CV/样本数）、`cann_version`、`driver_version`。

### 9.2 标定后的模型变化

- v0：HostSimParams 五个全局常数替换为实测值（最小改动，provenance 转 measured）。
- v1：逐 op 时延从全局 roofline 切换为 `per_kernel` 查表（shape 分档），
  查表缺失时回退 roofline 并在事件上标 `fallback: true`。

### 9.3 误差门（建议值，G0 裁决）

- 同方案、同 case 下，host-sim 预测的逐层/stage 时间与真机实测的中位数相对误差，
  先以 M1 既有"各层加总与端到端误差 < 3%"（task.md §3.2 验收门）为参照；
  达不到则该 kernel/shape 档位保持 constructed 标注，不得静默替换。
- 排名一致性：7 个现有方案（4 示例 + 3 基线）在标定前后的排序 Spearman 相关
  应 ≥ 0.9（本仓库 A 测试已有完整基线数据可直接对照）。
- 主机段校准：真机上实测 dispatch/recycle 耗时，与 CPU 平台实测值对照，
  差异作为架构修正项记录，不回写仿真常数（主机段本来就是实测）。

## 10. 与现有纪律、开放问题的关系

| 项 | 关系 |
|---|---|
| Q1 决策粒度 | 不触碰，静态方案消费方 |
| Q2 vLLM-ascend 能力 | overlap 语义的第一个试验场；provisional 标记 + 默认关闭，裁决后回填 `runtime-matrix.md` |
| Q3 kernel 来源 | 不实现 kernel，只按 `kernel_id` 选时延模型；冻结清单 tentative 状态不变 |
| Q4 golden 容差 | 沿用合成输出与现有钩子，不新增容差 |
| Q6 SAP 参数 | 零改动，评分仍走 `ScoringParams` |
| synthetic 纪律 | 顶层 synthetic 恒 true 直到常数 measured 且误差过门；实测/仿真分栏标注 |
| 打分量外部测量 | 主机段实测但不入分；评分时间线显式声明仿真性质 |
| 架构双轨规则（workplan 规则 8） | 纯 Python 无架构假设，x86_64/aarch64 同路径；不涉及编译类组件 |

## 11. 文件布局（实现阶段）

```
src/akbench/executor/host_sim/
├── __init__.py
├── tensors.py        # TensorSpec / BufferRef + 形状推导
├── events.py         # SimEvent / Timeline / 事件引擎（含 overlap 开关）
├── adapter.py        # HostSimAdapter：translate/execute + 主机段计时
└── params.py         # HostSimParams
tests/test_host_sim.py                 # 事件序/单调性/分栏/与 mock 对照
reports/akb_trace_<ts>.json            # --trace 产物（gitignore 已覆盖 reports/）
```

## 12. 任务拆解（T5s.1 即本文档）

| # | 任务 | 验收要点 | 人日 | 状态 |
|---|---|---|---|---|
| T5s.1 | 本设计文档评审 | G0 追认 I5.5 路线图位置 | 0.5 | [x] 文档落库待评审 |
| T5s.2 | `tensors.py`：TensorSpec/BufferRef + 形状推导单测 | 4 case 形状推导值与手算一致 | 0.5 | [x] |
| T5s.3 | `events.py`：虚拟时钟、逐 op roofline、流时间线、transfer 事件 | 关 overlap 时与 mock 同方案逐层聚合数值对齐（rel 1e-12） | 1.5 | [x] |
| T5s.4 | 主机段：dispatch/recycle 动作 + perf_counter 分段计时 + 重复 CV | 计时非负、CV 有值、重复运行仿真结果逐位相同 | 1 | [x] |
| T5s.5 | `adapter.py` 接入 pipeline + CLI `--host-sim`（互斥校验） | 7 方案全跑通，基线同路径 | 1 | [x] |
| T5s.6 | 报告 schema 扩字段 + markdown 渲染分栏 + `--trace` | 报告过自校验 schema；mock 报告回归不变 | 1 | [x] |
| T5s.7 | overlap provisional 开关 + hints 消费 | 默认关行为=mock；开启有事件并行证据且打 provisional | 1 | [x] |
| T5s.8 | 单测补齐 + 7 方案 host-sim 横评对照 A 测试 + 迭代报告 | `run_tests.sh` 全绿；排名对照入 `docs/iterations/I5.5-report.md` | 1 | [x] |

合计约 7.5 人日，全部 `[无NPU]`，不阻塞 T1.6/I6 的目标机窗口。

## 13. 验收标准（命令级，实现完成时）

```bash
# 互斥与占位
akb run x.json --mock --host-sim; test $? -ne 0
akb run x.json; test $? -eq 2

# 单方案全链路 + 分栏证据
scripts/run_evaluation.sh scheduler-interface/examples/cold50.json \
  --workload moe-offload --host-sim -o /tmp/hs
jq '.cases[0] | {tok_s, host_measured, device_simulated, synthetic}' \
  /tmp/hs/akb_performance_eval_*.json
jq '.synthetic' /tmp/hs/akb_final_eval_*.json        # true
jq '.cases[0].host_measured.dispatch_ms' /tmp/hs/akb_performance_eval_*.json  # 实测数，非 null

# 与 mock 的数值对照（关 overlap）
pytest tests/test_host_sim.py -q
bash scripts/run_tests.sh                            # ruff + 全量单测全绿
```

## 14. 风险与对策

| 风险 | 对策 |
|---|---|
| 主机段实测耗时在万级 op 下抖动大、CV 难看 | 重复 5 次取中位；实测不入分，CV 仅作观测；必要时分批计时 |
| 逐 op 仿真与 mock 聚合值对不齐 | T5s.3 设专项对照测试，先对齐再谈 overlap；公式常数共用一份 |
| overlap provisional 语义被当成结论引用 | 开关默认关、报告水印、开启运行禁止混排排名 |
| 仿真被误读为真机性能 | 顶层 synthetic 恒 true、分栏 provenance、报告 notes 强制声明（沿用 I5 纪律） |
| 路线图外新增工作影响 G0 | 本文档先行评审，I5.5 写入 workplan §1.5 与 task.md 的动作留到评审后，G0 追认 |
| 万级事件 trace 撑爆报告 | trace 独立文件 + `--trace` 显式开启，报告只存摘要 |

## 15. 待评审/裁决点

1. 同意将 I5.5（host-sim 前置仿真层）插入 workplan，定位为 **CPU 平台主评测路径**，
   M1 真机 adapter 兼任校准源（§1.2–1.3）。
2. 主机实测值 M1 前只展示不入分（§7.3），确认。
3. overlap provisional 默认关闭的策略（§5.3），确认。
4. 校准误差门建议值（3% 参照 + 排名 Spearman ≥ 0.9，§9.3），G0 裁决。
5. 评审通过后再更新 `workplan.md`/`task.md`/`runtime-matrix.md` 的状态与矩阵，
   本文档阶段不改既有路线图文件。
