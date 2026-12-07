# AKbench（a+k-bench）

AKbench 比较同一个任务的不同放置方案：哪些计算放在鲲鹏 CPU，哪些放在昇腾 NPU，解码更快？
只提交调度方案，不改算子实现。日常在纯 CPU 上做仿真对比；鲲鹏 + 昇腾真机用于校准和复核。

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
| [docs/suite-spec.md](docs/suite-spec.md) | 套件分：参考机比值、几何平均、base/peak、来源分级 |
| [docs/run-rules.md](docs/run-rules.md) | 怎样的运行有效，怎样才能成为正式结果 |
| [docs/benchmark-authoring.md](docs/benchmark-authoring.md) | 新增 benchmark 的插件契约 |
| [docs/reproduce.md](docs/reproduce.md) | 复现步骤与真机测量协议 |
| [CHANGELOG.md](CHANGELOG.md) | 0.2.0 套件框架 |

## 套件

对客户出具的推理分是真实 trace 上的 TTFT 和 TPOP：原生 vLLM 里把计算换成等待，KV 编排与业务一致，token0 的 id 分配保住前缀命中，EP、PP 和池化后的 KV 传输算进端到端时间。同一条 trace 下只换鲲鹏和昇腾的等待与带宽，比值就是硬件差。定义见 `docs/suite-spec.md` 第 8 节。

下面三条命令是仓库里已经能跑的内部套件。主指标越小越好，ratio 大于 1 表示比参考机好。

```bash
akb suite run akb-infer --backend host-sim          # 推理：两张调度图 + 两个阶段模型
akb suite run akb-train --backend host-sim          # 训练步与 RL 引擎切换
akb suite run akb-agentic --backend cpu-native --machine ci-x86_4c
bash scripts/reproduce.sh                           # 重跑仿真基线并 akb audit
```

已提交的参考值是占位：推理和训练来自仿真，Agentic 来自一台 4 核 x86 虚拟机。
`score_class` 因此是 `estimate`，不是正式结果。新增 benchmark 只加 `benchmarks/<id>/`，
不改核心代码，步骤见 `docs/benchmark-authoring.md`。

## 快速开始

```bash
pip install -e .
akb --version
akb workload show moe-offload
akb plan validate scheduler-interface/examples/pd_like.json
akb baseline gen pd_linear --workload moe-offload -o /tmp/pd_linear.json
akb run scheduler-interface/examples/cold50.json --host-sim
bash scripts/run_tests.sh
```

一键评测产出三阶段报告（`reports/akb_{correctness,performance,final}_eval_<ts>.{json,md}`）。
默认有序的 `--host-sim` 会逐用例对比 `pd_linear`（最常用专家优先放在 NPU），
展示两份方案的解码步耗时与加速比。JSON 数据见性能报告的 `summary.decode_comparison`。
这些数字是仿真估计；方案通过校验不代表数值正确性已在真机验证。
`--mock` 仍用于测试评测流程，`--overlap` 仍属实验模式，不进入校准对比表。

## 上真机后怎么校准

只校准一个量：**TPOT（毫秒），也就是跑完一个解码步要多久**。每个解码步中，
批内每条序列各生成一个 token；不要用整批 token 总数做分母。

1. 在仿真与真机上使用相同的模型、精度、放置方案、批大小和上下文长度。先用
   `akb baseline gen pd_linear -o /tmp/pd_linear.json` 导出基线。若目标机显存预算
   不同，生成基线和跑仿真时都传同一份 `--metadata`，不要直接对照默认占位配置的数字。
2. 真机预热后，从同一上下文长度重复测完整的解码步，等 CPU/NPU 都完成再停表，取中位数。
   排除预填充、请求排队和网络；不把仿真程序自身的 Python 墙钟耗时加到仿真 TPOT。
3. 把实测中位数填到同一个 case 的两份仿真值旁。用
   `(仿真 TPOT − 实测 TPOT) / 实测 TPOT` 看偏差。用基线数据校准后，再用未参与校准的
   候选方案检查误差，以及仿真判断的快慢方向是否和真机一致。
