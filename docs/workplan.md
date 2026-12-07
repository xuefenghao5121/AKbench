# a+k-bench 开工计划

**文档版本**：v0.4（§2.5 增补套件化路线 S0–S6；v0.3 补充仿真优先的双环收口，见 §1.6）
**日期**：2026-12-05
**范围**：M0 全程细粒度拆解（7 个迭代，约 5–7 周）+ M1 粗粒度展望。里程碑与验收门以 `task.md` 为准，组件划分以 `docs/design.md` v0.1 为准。
**审核重点**：迭代边界是否合理、验收标准是否足够硬、开放问题的裁决时点是否正确。

---

## 0. 全局规则

1. **验收即命令**：每个迭代的验收标准写成"可执行命令 + 期望输出"，不写散文。跑不出预期输出的迭代不算完成。
2. **任务粒度**：单个任务 ≤ 1 人日；超过就继续拆。
3. **每迭代一份报告**：迭代结束时写 `docs/iterations/Ix-report.md`，贴验收命令的实际输出摘要。报告是 G0 评审的证据链。
4. **提交纪律**：一个任务至少一个 commit；迭代完成打 tag（`i0-done` …）。默认所有 commit 落 main（人少，分支开销不值）。
5. **硬件标注**：每个迭代标注硬件需求。`[无NPU]` = 本机/任意 x64 或 arm 开发机可完成；`[上靶]` = 需要 910B + 鲲鹏目标机。目标机排队不阻塞 `[无NPU]` 迭代。
6. **测试先行于上靶**：所有逻辑（校验、生成、评分、报告）在无 NPU 环境用单测和 mock 执行器覆盖；目标机时间只花在真执行上。
7. **开放问题不静默消解**：`design.md` §11 的六个开放问题（Q1 决策粒度 / Q2 运行时能力 / Q3 kernel 来源 / Q4 golden 容差 / Q5 workload 规模 / Q6 SAP 参数）在对应迭代的报告里必须显式记录"已裁决 / 仍悬置"，悬置问题不得拖过 G0。
8. **架构双轨**：本机为 x86_64 开发机，目标机鲲鹏为 **aarch64**。所有开发遵循：(a) 解析/探测代码不得假设架构，`arch` 为指纹一等字段；(b) 单测 fixture 同时覆盖 x86（本机实测）与 aarch64（鲲鹏样例先按公开真实输出构造并标注 `provenance: constructed`，上靶后实测替换）；(c) 编译执行类组件（NEON/SVE kernel、CANN、vLLM-ascend）本机只做接口与逻辑，编译与运行验证一律留上靶；(d) Docker base 镜像按 `linux/arm64` 设计。

---

## 1. 迭代总览与依赖

```
I0 工程基座 ──► I1 硬件指纹/doctor ──► I6 Docker 三镜像[上靶] ─┐
   │                                                              ├──► I7 G0 评审包
   └──► I2 workload 数据层 ──► I3 方案 schema+校验器 ──► I4 基线生成器+kernel清单 ─┤
                                 │                                │
                                 └──► I5 mock 执行器+指标+报告 ────┘
```

| 迭代 | 名称 | 工期 | 硬件 | 依赖 | 解决的开放问题 |
|---|---|---|---|---|---|
| I0 | 工程基座与目录骨架 | 2 天 | 无NPU | — | — |
| I1 | 硬件指纹与 `akb doctor` | 3 天 | 无NPU（上靶复核 0.5 天） | I0 | — |
| I2 | workload 数据层（DAG/cases/golden 格式） | 5 天 | 无NPU | I0 | Q5 给出参数化方案 |
| I3 | 方案 schema + 两级校验器 | 5 天 | 无NPU | I2 | Q1 裁决（默认静态） |
| I4 | 静态基线生成器 + kernel 冻结清单 | 5 天 | 无NPU | I3 | Q3 裁决 |
| I5 | mock 执行器 + 指标管线 + 分阶段报告 | 6 天 | 无NPU | I3, I4 | Q6 初值标定 |
| I6 | Docker 三镜像 + 空跑上靶 | 4 天 | 上靶 | I1 | — |
| I7 | G0 评审包与决议落盘 | 3 天 | 无NPU | I2–I6 | Q2/Q4/Q5/Q6 全部裁决 |

合计约 33 人日（单人）；I2/I3 与 I1 可并行（不同人时总工期压到 ~4 周）。上界符合 task.md 的 M0 = 1–1.5 月。

---

## 1.5 当前状态与遗留任务（2026-12-02 刷新）

**进度**：I0–I5 全部完成（tags `i0-done` … `i5-done`，验收输出见各迭代报告）；
全量 83 单测 + ruff 全绿；一键评测 `scripts/run_evaluation.sh <plan> --mock` 跑通
4 示例 + 3 基线。M0 剩余：I6（需目标机窗口）、I7（G0 评审）。

**遗留任务清单**（按执行顺序）：

| # | 任务 | 阻塞条件 | 连带动作 |
|---|---|---|---|
| 1 | T1.6 上靶回填：目标机跑 `akb doctor --json`，实测指纹替换 constructed | 910B+鲲鹏目标机窗口 | 回填实测可用预算，重跑 R1 边界示例和三基线（PD+Linear 的 K 自动收紧）；真机校准回灌 host-sim，mock 保留为回归工具 |
| 2 | I6 Docker 三镜像 + 空跑上靶（T6.1–T6.7） | 目标机窗口；Dockerfile 可先行（`[无NPU]` 部分） | eval 镜像 CMD 即 `scripts/run_evaluation.sh` |
| 3 | I7 G0 评审包（T7.1–T7.6） | I6 完成；Q2 需 doctor 实测 + vLLM-ascend 调研 | Q1–Q6 决议草案 → 会后 `docs/g0-minutes.md`，schema v0→v0.9 |
| 4 | 非阻塞小项（I0 报告遗留）：版本号 0.1.0 双写改 dynamic version | 无 | 低优先 |

**开放问题状态**：Q1 已按静态 v0 实现（未裁决动态）；Q3 锁格式+占位条目，裁决在 G0；
Q4 机制落地、默认 abs 1e-2 占位；Q5 参数化已交付、规模定稿在 G0；Q6 初值进
`ScoringParams`，G0 只改配置。全部悬置问题的硬截止 = G0（I7）。

### 1.6 双环收口：先仿真，后人工校准

“100%”指能复现一轮完整闭环，不按代码量估进度。先收口单卡 MoE decode，沿用同一组 case
和固定对照 `PD+Linear`。唯一主指标是 **TPOT（一个解码步的毫秒数）**；比较同一 case 的
方案与基线 TPOT，比值只用于方便阅读。本节不替代 `task.md` 的 v1.0 发布条件。

| 阶段 | 还要做什么 | 完成证据 | 当前环境能验到哪 |
|---|---|---|---|
| 内环 1：固定题目（I7/G0） | 冻结 workload、case、硬件配置、基线与版本；区分已支持和仅能校验的字段。首版只评放置，其它字段未建模就不计收益 | 固定输入可重跑；相同方案与基线自比为 1.0，非法方案明确拒绝；结果标注仿真 | 现有放置对比已验证；冻结和 G0 决议待落盘 |
| 内环 2：自动迭代（M2/G2、M3/G3、M4） | 用本地子进程接入一个外部启发式调度器：读固定输入、输出方案 JSON；计时由 bench 记录。将多方案对比、回归用例与结果归档接入 CPU CI | 一个外部调度器无需改核心代码，能按首轮结果修改方案再跑一轮；保存两轮 TPOT、方案和输入版本，区分度和原因可复现 | 无 NPU 即可实现并完整验收；目前有手写方案对比和测试脚本，还没有这轮自动闭环 |
| 共用门：人工真机校准（T1.6、I6、M1/G1、M2/G2） | 把同一 case 和放置迁到鲲鹏 + 昇腾。先回填可用 HBM、NUMA、实际算子及运行时版本，再采样 TPOT；先证实方案真正按指定设备运行，并通过实际输出正确性 | 同一环境基线可复现（现有 G1：CV < 5%）；用基线拟合，只在预留的不同放置和输入上报告 TPOT 误差、排序与测量噪声；G0 先确认容许误差 | 这里能做数据导入、校验和误差报告；不能生成或认证实测数据 |
| 外环 1：硬件假设 | 将硬件配置版本化；先支持有效 CPU DDR 带宽、可用 HBM 容量和 CPU↔NPU 链路固定时延/带宽的逐项扫掠。固定放置与按新约束重新选放置分开比较，失去可行性的方案单列 | 导出每档的绝对 TPOT、约束、假设来源及收益区间；用可控微基准区分参数，不从单个基线 TPOT 反推全部常数 | 现有 Python 接口可验证容量与带宽响应；统一配置入口、固定时延和扫掠报告待做 |
| 外环 2：验证与反馈 | 选一个硬件结论，在目标机上做可控对照，记录收益大小与不确定性；将确认或被推翻的结果交给硬件方，并用于更新下一版配置或实验 | 至少一份可复现的「假设 → 真机对照 → 决定 → 回填」记录；目标规格无法直接试验时标作待验证，不算闭环 | 必须有目标机数据与硬件团队反馈；仿真跑通不等于验证了规格收益 |

**上靶前要补的交接包**：`akb doctor --json` 指纹、两份方案 JSON、workload/case 版本、
量化与运行时版本、预热与采样方法、逐 case TPOT 原始样本和输出校验结果。测量完整解码步，
不计预填充；batch 大于 1 时仍按步计时，不除以批内 token 总数。回传数据保留来源，假设值、
用实测拟合的参数和实测 TPOT 三者不混写。G2 的区分度须在真机上复核；M1 的分段加总
误差 `<3%` 不是仿真对真机的自动合格线。

**遗留任务如何处理**：

- **T1.6 / I6**：先做可移交的复现入口；Docker 构建和空评测语义可以准备，但在设备透传、
  容器拓扑和实际运行过关前不能勾掉 I6。空评测应跳过基线评分并输出结构化空报告，
  不能走需要非空 case 的中位数计算。手工目标机校准不代替正式 I6 验收。
- **I7 / G0**：追认 I5.5 仿真优先；Q1/Q2 先定静态放置与不支持项，Q3/Q4 定实际 kernel
  版本和正确性标准，Q5 冻结 workload，Q6 明确 TPOT 是主读数、SAP 仍保留为旧报告项。
- **延后**：切分、多流重叠、更多 workload 和跨代综合评分不阻塞首个 MoE 双环。若要对
  NUMA 或 overlap 提硬件建议，先补对应实测与依赖模型。版本号双写仍是低优先级。

**本轮纯 CPU 验证（代码 `80e584d`）**：x86_64 VM 上 `akb doctor --json` 检出 4 个 CPU 核、
无 NPU、无 CANN；Ruff 全绿、104 项测试通过。在构造的 80 GiB 配置下，`pd`、`cold50`、
`cold80`、`pd_linear` 四种合法放置在同一个 case 上的吞吐最快/最慢之比为 1.260–1.308×
（四个 case 各算一次）。把构造预算降至 64 GiB 后，原 `pd_linear` 方案被拒，重生成方案
合法，驻 NPU 的路由专家从 5,044 降至 3,952。固定 `cold50` 加倍假设 DDR 带宽时，
首 case 仿真 TPOT 从 38.980 降至 28.778 ms；这只证明模型响应了参数，不证明物理收益。

```bash
akb doctor --json
akb run scheduler-interface/examples/cold50.json --host-sim
bash scripts/run_tests.sh
```

---

## 2. 迭代明细

### I0 工程基座与目录骨架（2 天，无NPU）

**功能目标**：仓库成为可安装、可测试、CLI 可调用的 Python 项目，目录与 `design.md` §3 骨架一一对应。

**任务拆解**

- [x] T0.1 建 `pyproject.toml`（包名 `akbench`，src 布局，pytest/ruff 配置），`src/akbench/__init__.py` 带 `__version__`
- [x] T0.2 按 design.md §3 建全部目录，空目录放 `.gitkeep`；`reports/` 加 `.gitignore`（评测产物不入库，基线结果例外，后议）
- [x] T0.3 CLI 骨架：`akb` 入口（`python -m akbench` 等价），子命令占位 `doctor / workload / plan / baseline / run`（全部先返回 not-implemented 退出码 2）
- [x] T0.4 `scripts/run_tests.sh`（pytest + ruff，全绿退出 0）；加 1 个冒烟测试
- [x] T0.5 `docs/iterations/` 目录 + 报告模板 `docs/iterations/_template.md`

**交付物**：可安装包、CLI 骨架、测试入口、目录树。

**验收标准**

```bash
pip install -e . && akb --version && akb doctor; test $? -eq 2        # 版本号打印，doctor 占位返回 2
bash scripts/run_tests.sh; test $? -eq 0                              # pytest+ruff 全绿
find . -name .gitkeep | wc -l                                         # ≥ 6（空目录均落地）
```

---

### I1 硬件指纹与 `akb doctor`（3 天，无NPU + 上靶复核）

**功能目标**：一条命令产出机器的硬件指纹 JSON（CPU/NPU/版本/拓扑），无 NPU 机器上以 degraded 模式给出明确缺失项——这是 M0 验收门 4（设备可见性报告）和所有"结果必须附带指纹"规则的地基。

**任务拆解**

- [x] T1.1 定义 `metadata` 自身的 JSON Schema（指纹字段、容量约束字段、锚点字段的占位），文件 `workloads/metadata/schema.json`
- [x] T1.2 采集器：`lscpu`（核数/NUMA/型号）、`npu-smi`（设备可见性/型号）、CANN 与驱动版本探测；每个采集器独立可测
- [x] T1.3 采集器单测：fixture 双架构（x86 本机实测 + 鲲鹏 aarch64 构造样例，全局规则 8），另含"无 npu-smi 命令"、"npu-smi 返回异常"两种 degraded 场景
- [x] T1.4 `akb doctor [--json]`：汇总为指纹，与 `workloads/metadata/hw-*.json` 比对，输出"一致/漂移"结论
- [x] T1.5 写入 `workloads/metadata/hw-910b_kp920.json` 初版（数值占位，上靶后由 doctor 实测覆盖）
- [ ] T1.6 `[上靶]` 在目标机跑 doctor，回填真实指纹，确认 NPU 可见性与 `npu-smi` 一致（**显式延后**：目标机窗口未开，I1 报告已记录；未完成前所有容量/带宽数字保持 constructed 标注）

**交付物**：doctor 子命令、metadata schema、本机与目标机指纹文件。

**验收标准**

```bash
akb doctor --json | jq '.devices'          # 本机：[] 且 .degraded 含 "npu-smi unavailable"
pytest tests/test_doctor.py -q             # fixture 三种场景全过
# [上靶] akb doctor --json | jq '.devices | length'   # 输出与 npu-smi info 手查一致
```

---

### I2 workload 数据层（5 天，无NPU）

**功能目标**：MoE offload workload 以纯数据文件完整描述并可被程序加载校验——DAG、算子属性、输入变体、golden 目录、非调度旋钮全部落盘，新增变体不改代码（task.md G2 门第 4 条的前置）。

**任务拆解**

- [x] T2.1 定义 `dag.yaml` 格式：节点（op_id 中性命名、类型、计算量、内存访问量、memory-bound 标记、激活频率、权重体积）、边（依赖）；附格式说明到 `docs/dag-format.md`
- [x] T2.2 DAG 加载器 + 校验器：无环（拓扑排序）、属性完备、激活频率 ∈ [0,1]、op_id 唯一
- [x] T2.3 定义 `workload.yaml`（模型、stage、量化、batch/序列策略、block size 等非调度旋钮）与 `cases.yaml`（case 列表：长度/batch/种子）
- [x] T2.4 MoE offload 初版数据：按 DeepSeek-V4-Flash 参照生成 `dag.yaml`；**层数/专家数/激活专家数做成参数**（Q5 未裁决，规模可换）
- [x] T2.5 golden 目录约定（按 case 组织，M0 允许为空但结构定死）+ 加载器对"声明了 golden 但文件缺失"报错
- [x] T2.6 `akb workload show moe-offload`：打印节点/边数、算子类型分布、权重总量、激活频率直方图
- [x] T2.7 校验器单测：合法样例通过；造环、缺属性、频率越界、重复 op_id 四类反例全部被拒且报错指明字段

**交付物**：workload 包格式、加载与校验代码、MoE offload 初版数据、`akb workload` 子命令。

**验收标准**

```bash
akb workload show moe-offload            # 打印摘要，权重总量与手算一致（评审抽查一个专家的体积）
pytest tests/test_workload.py -q         # 含 ≥4 个反例用例全过
```

**Q5 处理**：本迭代只交付参数化规模 + 一页纸的备选方案对比（全量 138 GiB vs 缩层 vs 缩专家数，各自对"全 NPU 对照可行性"的影响），**裁决留到 G0**（I7）。

---

### I3 方案 schema + 两级校验器（5 天，无NPU）—— M0 最高优先级

**功能目标**：一份方案 JSON 能被机器判"合法/非法 + 为什么"，语法与语义两级校验全部落地——这是 G0 硬门第一块的实体。

**任务拆解**

- [x] T3.1 `scheduler-interface/schema/plan.schema.json` v0：placement（device/sharding/kernel_id/cpu_affinity）、order（streams/overlap_hints）、scheduler_meta（可选注释字段）；范围仅 MoE offload，扩展字段不进来
- [x] T3.2 语法校验器：JSON Schema 校验 + 友好错误翻译（指出字段路径）
- [x] T3.3 语义校验器 R1 容量：按放置方案累加 NPU 侧权重 ≤ HBM 预算（读 metadata 容量字段）
- [x] T3.4 语义校验器 R2 亲和：cpu_affinity 引用的核在拓扑内、不重叠超额
- [x] T3.5 语义校验器 R3 依赖：order.streams 的划分尊重 dag.yaml 依赖边（无跨流反依赖违例）
- [x] T3.6 语义校验器 R4 清单：kernel_id 能在 `kernels/frozen.lock.json` 解析（此迭代 lock 可为占位格式）
- [x] T3.7 语义校验器 R5 完整性：placement 覆盖 DAG 全部算子，无遗漏无多余
- [x] T3.8 手写示例 4 份：`pd_like / af_like / cold50 / cold80`（兼作 M2 区分度实验方案雏形）
- [x] T3.9 反例集 ≥ 6 份：超 HBM、越界 affinity、流违例、幽灵 kernel_id、漏算子、语法错误
- [x] T3.10 `akb plan validate <file> --workload moe-offload` 子命令
- [x] T3.11 单测：每条规则 R1–R5 至少 1 正 1 反用例

**交付物**：schema v0、两级校验器、4 正例 + 6 反例、CLI。

**验收标准**

```bash
for f in scheduler-interface/examples/*.json; do akb plan validate $f --workload moe-offload || exit 1; done
for f in scheduler-interface/examples-invalid/*.json; do akb plan validate $f --workload moe-offload && exit 1 || true; done
pytest tests/test_plan_validate.py -q    # R1–R5 逐条覆盖
```

**Q1 处理**：v0 按静态方案实现（schema 无触发条件字段）。若 G0 裁决要动态，本迭代产物是动态的子集，不废弃。

---

### I4 静态基线生成器 + kernel 冻结清单（5 天，无NPU）

**功能目标**：三种静态基线成为"产出方案 JSON 的生成器"，与被测方案同 schema 同管线；kernel 清单有锁定文件与来源说明。

**任务拆解**

- [x] T4.1 `docs/baselines.md`：PD / AF / PD+Linear 三者在 MoE offload 上的**纸面放置表**（每类算子 → 设备/切分/流），覆盖放置空间声明（M0 验收门 3）
- [x] T4.2 `executor/baselines/pd.py`：读 workload DAG，按放置表产出方案 JSON
- [x] T4.3 `executor/baselines/af.py`、`pd_linear.py` 同上
- [x] T4.4 生成器输出必须过 I3 校验器（否则视为生成器 bug）
- [x] T4.5 `akb baseline gen <name> --workload moe-offload -o <path>` 子命令
- [x] T4.6 `kernels/frozen.lock.json` 格式：kernel_id → 来源（运行时内置/cann-bench Season2 参考）、版本、量化格式、适用算子
- [x] T4.7 `kernels/FREEZE.md`：冻结策略、来源论证、与 Q3 的关系（占位条目标注 `provenance: tentative`）
- [x] T4.8 单测：三生成器对同一 workload 的输出 diff 至少在 placement 上可区分（两两不相等）

**交付物**：三基线生成器 + 放置表 + 冻结清单（占位来源）+ CLI。

**验收标准**

```bash
for b in pd af pd_linear; do akb baseline gen $b --workload moe-offload -o /tmp/$b.json || exit 1; akb plan validate /tmp/$b.json --workload moe-offload || exit 1; done
diff <(jq -S .placement /tmp/pd.json) <(jq -S .placement /tmp/af.json) | wc -l   # > 0，基线间可区分
```

**Q3 处理**：本迭代只锁格式与占位条目；"以 vLLM-ascend 原生算子为准"的裁决放 G0（I7），裁决后回填 provenance。

---

### I5 mock 执行器 + 指标管线 + 分阶段报告（6 天，无NPU）

**功能目标**：`一条命令跑完 validate→translate→execute→collect→score→report 全链路`，执行器用解析式时延模型 mock（无 NPU），报告按 cann-bench 命名规范落地三份——M1 真实管线的全链路预演和方法学回归床。

**任务拆解**

- [x] T5.1 `executor/runtime-adapter/` 接口定义：`translate(plan, workload, fingerprint) -> RuntimeOps`、`execute(ops) -> RawMetrics`；接口文档到 `docs/runtime-matrix.md` 头部（真机能力矩阵 M1 回填）
- [x] T5.2 mock adapter：按算子属性 + 放置 + 带宽上限估算各段时延，产出四层剖面（e2e/stage/interaction/utilization），全部字段标 `synthetic: true`
- [x] T5.3 时延模型单测：冷专家 offload 方案 vs 全 CPU 方案，前者 tok/s 更高；NPU 侧放置超带宽时 utilization 饱和（模型单调性，不是预测精度）
- [x] T5.4 golden 校验位：mock 阶段对声明了 golden 的 case 执行逐 case 对比（容差读 workload 配置，Q4 未裁决则 abs 1e-2 占位并标注）
- [x] T5.5 `metrics/scoring.py`：SAP + PlanScore（design.md §6.2 公式，参数集中在一个 dataclass，便于 G0 调）
- [x] T5.6 报告生成器：`akb_{correctness,performance,final}_eval_<ts>.{json,md}` 三阶段，json 先过一份报告自身的 JSON Schema
- [x] T5.7 `scripts/run_evaluation.sh <plan> --workload <w> [--mock]`：串全链路，报告落 `reports/`
- [x] T5.8 决策延迟采集位：接口预留 `decision_latency_ms`（外部计时），mock 阶段记 null
- [x] T5.9 端到端冒烟：4 示例 + 3 基线全部跑通，final 报告含 SAP 表
- [x] T5.10 评分单测：tok/s 比值 → SAP 映射的边界（0.5/1.0 饱和点）、δ_c=0 传播、延迟惩罚饱和

**交付物**：adapter 接口 + mock 实现、评分模块、报告生成、一键脚本。

**验收标准**

```bash
scripts/run_evaluation.sh scheduler-interface/examples/cold50.json --workload moe-offload --mock
ls reports/ | grep -c 'akb_.*_eval_'          # ≥ 3（三阶段报告生成）
jq '.score.plan_score' reports/akb_final_eval_*.json | grep -v null    # 有数
pytest tests/test_scoring.py tests/test_mock_executor.py -q
```

**Q6 处理**：SAP 参数（上限 2.0、w_p/w_d）以初值进代码并集中在配置里；G0 裁决后只改配置不改代码。

---

### I6 Docker 三镜像 + 空跑上靶（4 天，上靶）

**功能目标**：目标机上 `docker run` 即评测的环境就绪：三镜像构建、版本锁定、空 workload 跑通、容器内设备可见性与宿主一致（M0 验收门 4 的正式交付）。

**任务拆解**

- [ ] T6.1 `docker/base/`：CANN toolkit + torch_npu + vLLM-ascend，版本全部 ARG 锁定并写入镜像 label
- [ ] T6.2 `docker/dev/`：base + 源码 + 测试工具，CI 用
- [ ] T6.3 `docker/eval/`：冻结 harness，入口 `run.sh <plan> --workload <w>`，镜像 tag = bench 版本号
- [ ] T6.4 容器内固化：CPU 绑核、NUMA 亲和、NPU 设备挂载的标准化参数
- [ ] T6.5 `[上靶]` 构建三镜像并在目标机验证：容器内 `akb doctor` 输出与宿主一致（设备数量/型号/版本）
- [ ] T6.6 `[上靶]` 空 workload（0 case）端到端跑通，产出三份报告（指标为空但结构完整）
- [ ] T6.7 `reproduce.md` 初版：镜像 tag、运行命令、环境要求

**交付物**：三 Dockerfile + run.sh、目标机验证记录、reproduce.md 初版。

**验收标准**

```bash
# [上靶]
docker images | grep akbench | wc -l          # ≥ 3
bash docker/eval/run.sh --doctor | jq '.devices | length'   # 与宿主 npu-smi 一致
bash docker/eval/run.sh --workload empty      # exit 0 且 reports/ 产出三阶段空报告
```

**风险**：目标机排队。缓解：T6.1–T6.4 无 NPU 可先行（Dockerfile 编写与 x86 构建检查）；上靶压缩为 1–1.5 天的验证窗口。

---

### I7 G0 评审包与决议落盘（3 天，无NPU）

**功能目标**：G0 评审会的全部材料与证据链就绪，六个开放问题全部形成决议，四条 M0 验收门逐条有命令级证据——评审通过即具备进 M1 条件。

**任务拆解**

- [ ] T7.1 汇总证据：四条 M0 验收门 ↔ 验收命令输出（链接各迭代报告）
- [ ] T7.2 Q1–Q6 决议草案各一页：选项、证据、建议（Q2 需 I6 的 doctor 实测 + vLLM-ascend 代码/文档调研补充；Q4 给出作用对象与容差建议；Q5 规模定稿；Q6 参数定稿）
- [ ] T7.3 schema v0 → v0.9：按裁决回填（字段删除/保留、golden 容差、SAP 参数）
- [ ] T7.4 `task.md`/`design.md` 版本升级，标注决议引用
- [ ] T7.5 评审会材料（10 页内：目标、倒置架构、四门证据、六决议、M1 展望）
- [ ] T7.6 会后：`docs/g0-minutes.md` 落决议；未过项回填到迭代重开

**交付物**：评审材料、决议记录、v0.9 schema、升级后的两份文档。

**验收标准**

```bash
ls docs/g0-minutes.md docs/iterations/ | wc -l        # ≥ 8（6+ 迭代报告 + 决议）
git tag | grep -c i.-done                            # = 7（七迭代全闭环）
# 评审会开完，六决议各有 owner 与结论行
```

---

## 2.5 套件化路线 S0–S6（v0.4 增补）

目标：AKbench 从单一 MoE 调度评测升级为 SPEC 式基准套件。规格见 `docs/suite-spec.md`、
`docs/run-rules.md` 和 `docs/benchmark-authoring.md`。各阶段的验收命令如下。

| 阶段 | 内容 | 验收命令 | 本 VM 可验 |
|---|---|---|---|
| S0 规格 | 两层计分、插件契约、来源分级、运行规则 | 文档评审 | 是 |
| S1 插件化 | `akbench.framework`；moe-offload 迁为插件；方案 schema 核心+扩展；R0–R5 可组合 | `pytest tests/test_core_neutral.py`；原 104 项保持通过 | 是 |
| S2 扩展性 | `qwen4-dense-decode` 不改核心；套件计分 | `akb suite run akb-infer --backend host-sim` | 是 |
| S3 调度器与 CI | 子进程调度器协议、批量回归、CPU CI | `akb tune deepseek-v4.1-flash-decode --scheduler "python examples/schedulers/greedy_hot.py" --rounds 2`；`bash scripts/regress.sh` | 是 |
| S4 真机校准 | vllm-ascend / external-cmd 后端、Docker、指纹回填、校准导入、参考机基线 | `akb calibrate import`、`akb doctor --backfill`；参考机 CV<5% | 软件部分是；实测部分需目标机 |
| S5 训练与 Agentic | akb-train 仿真插件；akb-agentic 纯 CPU 运行时 | `akb suite run akb-train --backend host-sim`；`akb suite run akb-agentic --backend cpu-native` | 仿真与 x86 运行是；鲲鹏正式分需目标机 |
| S6 发布 | 结果包、`akb audit`、复现脚本 | `bash scripts/reproduce.sh` 后 `akb audit` 输出 PASS | 是（第三方复现需外部执行） |

S0–S6 的软件部分在 0.2.0 落地，验收命令都可以在无 NPU 的机器上跑。
没有在本环境做的部分：昇腾真机测量、Docker 镜像构建、鲲鹏上的 Agentic 正式分。
这三件都需要目标机，规格分别在 `docs/reproduce.md` §4、`docker/` 和 `suites/akb-agentic.yaml`。

## 3. M1 展望（粗粒度，G0 后细化）

| 块 | 内容 | 对应本计划的接口预留 |
|---|---|---|
| 真实 adapter | vLLM-ascend 翻译层 + `runtime-matrix.md` 实测回填 | I5 的 adapter 接口与 matrix 文档头 |
| 指标采集实化 | 四层剖面从 synthetic 换真测量，误差 < 3% 验收 | I5 的 collector 接口 |
| 基线实测 | 三基线真机 tok/s + CV，回填 metadata 锚点 | I4 生成器 + I1 锚点字段 |
| 可复现协议 | 连跑 5 次 CV < 5%，reproduce.md 成稿 | I6 初版 |

---

## 4. 风险与对策（计划层面）

| 风险 | 影响 | 对策 |
|---|---|---|
| 目标机排队 | I6/I7 滑期 | I0–I5 全部无 NPU；上靶压缩为验证窗口；I6 的 Dockerfile 先行 |
| schema 过早完备 | I3 膨胀 | v0 只做 MoE offload + 5 条语义规则；新规则必须带正反例才准入 |
| mock 时延模型被误当真实 | 结论污染 | 所有 mock 报告强制 `synthetic: true` 标记；评分页醒目水印 |
| 六问题裁决拖延 | G0 开不了 | 每迭代报告显式记录问题状态；I7 是硬时点 |
| 单人串行 | 工期上限 | I1 与 I2/I3 可并行；有第二人时总工期 ~4 周 |

---

**一句话收束**：七个迭代把 M0 的四条验收门全部翻译成"命令跑得出输出"的证据链——schema 校验器（I3）、基线生成器（I4）、全链路 mock 预演（I5）、Docker 上靶（I6）依次落地，六个开放问题在 I7 的 G0 评审上一刀切完，然后才碰真机上的 M1。
