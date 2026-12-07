# Changelog

## 0.2.0

AKbench 从单一 MoE 调度评测变成可扩展的套件框架。计分、运行规则和插件契约见
`docs/suite-spec.md`、`docs/run-rules.md`、`docs/benchmark-authoring.md`。

- 套件分：benchmark 对参考机的比值，再对套件做几何平均。base / peak 分开记。
  来源分 `simulated`、`calibrated-sim`、`measured`，结果类别是
  `official-candidate`、`estimate` 或 `invalid`。
- 三个套件独立出分：`akb-infer`（decode 图 + 长上下文 KV + 预填充混合）、
  `akb-train`（训练步与 RL 引擎切换）、`akb-agentic`（纯 CPU 工具链与检索）。
- 外部调度器协议 `akb-scheduler/0.1`（`akb tune`）和测量协议 `akb-measure/0.1`。
- `akb calibrate measure|import` 用拟合集估计缩放系数，在留出集上检查 MAPE 和 Spearman。
  不过门的校准文件不能加载。
- `akb doctor --backfill` 用本机指纹回填 metadata。缺 NPU 时 provenance 标成部分实测。
- `akb audit` 从结果包里的样本复算，核对哈希和规则。`scripts/reproduce.sh` 重跑已提交的
  仿真基线并审核。
- `docker/base`、`docker/dev`、`docker/eval` 给出了镜像定义。本环境没有构建，也没有在
  昇腾上跑过。

已提交的参考值都是占位：推理和训练来自仿真，Agentic 来自一台 4 核 x86 虚拟机的墙钟。
它们不能当作正式结果。

## 0.1.0

MoE offload 的 workload、方案校验、三条静态基线和 host-sim 评测。
