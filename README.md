# AKbench（a+k-bench）

在 Kunpeng CPU + Ascend NPU 真实硬件上，评测调度器做出的**算子级放置、切分与编排决策质量**。
kernel 实现库冻结，提交物是声明式调度方案 JSON——评的是"选得对不对"，不是"写得快不快"。

| 文档 | 内容 |
|---|---|
| [task.md](task.md) | v1.0 路书（范围与验收门以此为准） |
| [arch.md](arch.md) | 长期架构地图（双域 11 场景） |
| [docs/design.md](docs/design.md) | 设计方案（cann-bench 架构同构，提交物倒置） |
| [docs/workplan.md](docs/workplan.md) | M0 开工计划（七迭代，验收即命令） |
| [docs/dag-format.md](docs/dag-format.md) | workload/DAG 数据格式（I2） |
| [docs/q5-scale-options.md](docs/q5-scale-options.md) | Q5 workload 规模选项（待 G0 裁决） |
| [scheduler-interface/docs/plan-format.md](scheduler-interface/docs/plan-format.md) | 调度方案 schema 与 R1–R5 校验（I3） |
| [docs/baselines.md](docs/baselines.md) | 三静态基线放置表与放置空间声明（I4） |
| [docs/runtime-matrix.md](docs/runtime-matrix.md) | runtime-adapter 接口契约 + 能力矩阵（I5，M1 回填） |
| [kernels/FREEZE.md](kernels/FREEZE.md) | kernel 冻结策略与来源论证（Q3 悬置） |

## 快速开始

```bash
pip install -e .
akb --version
akb workload show moe-offload
akb plan validate scheduler-interface/examples/pd_like.json
akb baseline gen pd_linear --workload moe-offload -o /tmp/pd_linear.json
scripts/run_evaluation.sh scheduler-interface/examples/cold50.json --workload moe-offload --mock
bash scripts/run_tests.sh
```

一键评测产出三阶段报告（`reports/akb_{correctness,performance,final}_eval_<ts>.{json,md}`）。
`--mock` 阶段全部数字 `synthetic: true`（解析式模型，非真机实测）；真机 adapter M1 接入。
