# I5 迭代报告：mock 执行器 + 指标管线 + 分阶段报告

- **日期**：2026-12-02
- **硬件环境**：本机（x86_64，无 NPU；I5 标注 `[无NPU]`）
- **tag**：`i5-done`
- **工期**：计划 6 天 / 实际 1 天

## 功能目标

一条命令跑完 validate→translate→execute→collect→score→report 全链路；执行器用
解析式时延模型 mock（无 NPU），报告按 cann-bench 命名规范落地三份——M1 真实
管线的全链路预演和方法学回归床。

## 任务清单

- [x] T5.1 `RuntimeAdapter` 接口（translate/execute + RuntimeOps/CaseMetrics）；接口契约与能力矩阵占位落 `docs/runtime-matrix.md`
- [x] T5.2 mock adapter：roofline 时延模型（af 加权字节 + KV 随 seq_len 增长 + 链路交互），四层剖面全部 `synthetic: true`
- [x] T5.3 模型单调性单测：offload > 全 CPU（逐 case）；权重主导时利用率饱和 1.0；compute-bound 时利用率 < 1
- [x] T5.4 golden 校验位：声明 golden 的 case 逐个比对（容差读 workload 配置，默认 abs 1e-2 占位 + Q4 标注）；单测覆盖通过/失败/容差覆盖三态
- [x] T5.5 `scoring.py`：SAP + PlanScore（design §6.2 公式），参数集中 `ScoringParams`（Q6 初值：cap 2.0 / w_p 0.9 / w_d 0.1 / 延迟预算 10%）
- [x] T5.6 报告生成器：三阶段 `{json,md}`，JSON 写盘前过 `schemas/report.schema.json` 自校验
- [x] T5.7 `scripts/run_evaluation.sh`（包装 `akb run --mock`），报告落 `reports/`
- [x] T5.8 决策延迟位：`decision_latency_ms` 透传外部计时，mock 记 null（D=0 且标注 unmeasured）
- [x] T5.9 端到端冒烟：4 示例 + 3 基线全部 accepted，final 报告含 SAP 表
- [x] T5.10 评分单测：SAP 锚点（R=1→0.5、R≥2→1.0、饱和）、δ_c=0 传播、延迟惩罚 10% 饱和点、基线平手按名序可复现

## 验收命令与实际输出

**验收 1**：一键全链路（workplan 原文命令）

```bash
$ scripts/run_evaluation.sh scheduler-interface/examples/cold50.json --workload moe-offload --mock
plan        : scheduler-interface/examples/cold50.json
verdict     : accepted
median tok/s: 25.263（best baseline pd_linear 29.526）
R / SAP     : 0.865608 / 0.432804
PlanScore   : 38.9524（δ_c=1，D=0.0，synthetic）
report correctness: reports/akb_correctness_eval_20261202-212921.json
report performance: reports/akb_performance_eval_20261202-212921.json
report final      : reports/akb_final_eval_20261202-212921.json
（exit=0）
```

**验收 2**：三阶段报告生成 + 评分有数

```bash
$ ls reports/ | grep -c 'akb_.*_eval_'
6                                    # 3 阶段 × {json,md} ≥ 3 ✓
$ jq '.score.plan_score' reports/akb_final_eval_*.json | grep -v null
38.9524
```

**验收 3**：指定单测文件

```bash
$ python3 -m pytest tests/test_scoring.py tests/test_mock_executor.py -q
....................                                                   [100%]
20 passed
$ bash scripts/run_tests.sh
== ruff check ==  All checks passed!
== pytest ==  83 passed
== all green ==
```

**T5.9 冒烟**（4 示例 + 3 基线）：7 份方案全部 accepted，PlanScore：
pd_like 35.19 / af_like 32.64 / cold50 38.95 / cold80 36.48 / pd 35.19 / af 32.59 /
pd_linear **45.00**（= 100×0.9×0.5，R=1 SAP=0.5 锚点自洽）。

## 设计决定

- **模型是方法回归床，不是预测器**：单测只断言单调性（offload > 全 CPU、长序列
  变慢、利用率饱和/不饱和两侧），不校准绝对值；所有报告字段强制 `synthetic: true`，
  final 备注明写"M1 前不得引用为性能结论"。mock 常数集中 `MockParams`（NPU 400GB/s
  / 100TOPS，CPU 200GB/s / 4TOPS，链路 32GB/s，全 constructed，T1.6 标定）。
- **δ_c 的 vacuous 处理显式化**：moe-offload 无 case 声明 golden，δ_c=1 但
  `golden_basis: "vacuous：无 case 声明 golden，正确性未验证"` 入 score 字段，
  notes 再加一条——不为凑 plan_score 掩盖"正确性未验证"。
- **基线分母同管线**：run_evaluation 内三基线走与被测方案完全相同的
  validate→translate→execute；基线未过校验直接 PipelineError（T4.4 防线延伸）。
  单测断言同一方案两条路径数字一致（plan_median == baseline_medians[自身]）。
- **拒绝路径短路**：方案被拒只产 correctness 报告（verdict: rejected），不产
  performance/final——对应 cann-bench"编译失败整批作废"。
- **路径映射**：workplan 的 `executor/runtime-adapter/`、`metrics/scoring.py` 按
  src 布局落在 `src/akbench/executor/`、`src/akbench/scoring.py`；报告 schema
  随包分发（pyproject package-data）。
- **overlap 不建模**：v0 线性执行，`overlap_masked_ms` 恒 0 并在
  runtime-matrix.md 声明——重叠是被测方案超越基线的维度，mock 不预支。

## 开放问题状态

| 问题 | 状态 | 备注 |
|---|---|---|
| Q4 golden 容差 | 悬置 | 机制落地（容差读 workload 配置），默认 abs 1e-2 占位并标注；裁决后改默认值 |
| Q6 SAP 参数 | 初值进代码 | 集中在 `ScoringParams`（cap 2.0 / w_p 0.9 / w_d 0.1 / 10%），G0 只改配置不改代码 |

## 结论

- 验收：**通过**（一键链路 exit 0、6 份报告、plan_score 有数、20+63 单测、全量 83 passed）
- M0 验收门"静态基线跑通"的 mock 侧完成：4 示例 + 3 基线全链路可复现，SAP 表落地
- 进入 I6 的前置满足：评测入口 `scripts/run_evaluation.sh` 即 Docker eval 镜像的
  CMD；报告文件名规范已按 cann-bench 对齐
- 风险：mock 常数与 80 GiB 预算同源 constructed——T1.6 回填后 MockParams 标定 +
  基线数值重跑；`akb run` 不带 `--mock` 返回退出码 2（真实 adapter M1 提供）
