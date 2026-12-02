# I4 迭代报告：静态基线生成器 + kernel 冻结清单

- **日期**：2026-12-02
- **硬件环境**：本机（x86_64，无 NPU；I4 标注 `[无NPU]`）
- **tag**：`i4-done`
- **工期**：计划 5 天 / 实际 1 天

## 功能目标

三种静态基线成为"产出方案 JSON 的生成器"，与被测方案同 schema 同管线；kernel
清单有锁定文件格式与来源说明。

## 任务清单

- [x] T4.1 `docs/baselines.md`：PD / AF / PD+Linear 纸面放置表 + 放置空间声明（M0 验收门 3）
- [x] T4.2/T4.3 三生成器：`src/akbench/baselines/{pd,af,pd_linear}.py`（路径映射见设计决定）
- [x] T4.4 生成即校验：`akb baseline gen` 写出前过 R1–R5，不过则退出 1 不写文件
- [x] T4.5 `akb baseline gen <name> --workload moe-offload -o <path>` 子命令
- [x] T4.6 `kernels/frozen.lock.json` 条目格式：source（runtime-builtin / cann-bench-season2 / akbench-cpu 图例）+ version + quantization + kinds + notes
- [x] T4.7 `kernels/FREEZE.md`：冻结策略、来源论证、Q3 关系、变更规则
- [x] T4.8 单测 11 项：三基线过校验、两两 placement 可区分、PD+Linear 分级单调性与确定性

## 验收命令与实际输出

**验收 1**：三基线生成 + 校验（workplan 原文命令）

```bash
$ for b in pd af pd_linear; do akb baseline gen $b --workload moe-offload -o /tmp/$b.json || exit 1; akb plan validate /tmp/$b.json --workload moe-offload || exit 1; done
baseline    : pd
placement   : 10140 ops（kunpeng_cpu 9984 / ascend_npu 156）
npu weight  : 5.06 GiB / 预算 80 GiB
baseline    : af
placement   : 10140 ops（kunpeng_cpu 10088 / ascend_npu 52）
npu weight  : 3.66 GiB / 预算 80 GiB
baseline    : pd_linear
placement   : 10140 ops（kunpeng_cpu 4940 / ascend_npu 5200）
npu weight  : 71.55 GiB / 预算 80 GiB
（每个基线随后 akb plan validate：verdict : OK）
ACCEPT-1 PASS (gen+validate x3)
```

**验收 2**：基线间 placement 可区分（workplan 原文命令 + 补齐另两对）

```bash
$ diff <(jq -S .placement /tmp/pd.json) <(jq -S .placement /tmp/af.json) | wc -l
728
$ diff <(jq -S .placement /tmp/pd.json)  <(jq -S .placement /tmp/pd_linear.json) | wc -l
35310
$ diff <(jq -S .placement /tmp/af.json)  <(jq -S .placement /tmp/pd_linear.json) | wc -l
36038
```

**验收 3**：单测 + 全量

```bash
$ python3 -m pytest tests/test_baselines.py -q
...........                                                             [100%]
11 passed
$ bash scripts/run_tests.sh
== ruff check ==
All checks passed!
== pytest ==
.......................................................                  [100%]
55 passed
== all green ==
```

## 设计决定

- **放置表是定义处**（`docs/baselines.md`）：PD = 稀疏专家整体下放；AF = 模块边界
  （attention 在 NPU，整个 MoE 块含 router/shared 下放）；PD+Linear = 容量驱动的
  热专家分级。命名沿用 task.md 引 TriForm/Bifocal 的基线名，**decode-only 单卡
  投影是本仓库构造**（provenance: constructed），G0 复核——不把论文基线当作已裁决事实。
- **AF 与 I3 示例的差异显式声明**：示例 `af_like.json` 的 router 在 NPU（schema
  演示），基线 AF 的 router 随 MoE 块下放（模块边界语义）。基线以 baselines.md 为准。
- **PD+Linear 装填规则**：热专家预算 = `0.9 × hbm_budget − 密集路径权重`（10% 余量
  给 KV cache/激活值，构造值）；逐层均分；层内（频率降序，id 升序）贪心。当前数值：
  K=97/192 层，NPU 71.55 GiB，激活覆盖 69.6%。T1.6 回填 64 GiB 后 K 自动收紧到约
  76/层，无需改生成器。
- **路径映射**：workplan 写 `executor/baselines/*.py`，按 I1–I3 的 src 布局惯例落在
  `src/akbench/baselines/`；`executor/` 物理目录保留给 I5 runtime-adapter。
- **kernel 清单只锁格式**：条目字段与 sources 图例冻结；来源/版本全部 `tentative`
  （NPU 专家 GEMM 标 cann-bench-season2 候选，其余 runtime-builtin/akbench-cpu 候选），
  CPU 侧编译验证按规则 8(c) 留上靶。

## 开放问题状态

| 问题 | 状态 | 备注 |
|---|---|---|
| Q3 kernel 清单来源 | 悬置 | 本迭代锁条目格式与占位条目；"以 vLLM-ascend 原生算子为准"的裁决放 G0（I7），裁决后回填 source/version 与 provenance |

## 结论

- 验收：**通过**（3×gen+validate、三对 placement diff 均非零、11 项基线单测、全量 55 passed）
- M0 验收门 3"三基线纸面覆盖放置空间"已交付：放置空间四轴声明 + 三基线张成其中两轴，
  切分/重叠两轴在 v0 为常量（是被测方案的优化空间）
- 进入 I5 的前置满足：I5 mock 执行器可直接消费 `baselines.generate()` 的输出做分母，
  与被测方案同管线；kernel 锁格式已定，R4 校验器无需改动
- 风险：PD+Linear 的 K 与 NPU 侧总量依赖 constructed 80 GiB 预算，T1.6 上靶回填后
  必须重跑基线数值（规则自动收紧，但要更新 baselines.md 的数字）；三基线真机 tok/s
  锚点（SAP 分母）属 M1，本迭代只有方案 JSON
