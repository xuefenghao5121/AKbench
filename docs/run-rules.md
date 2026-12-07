# AKbench 运行规则（v1.0）

> 本文件规定一次套件运行怎样才算有效、怎样才能成为正式结果。
> 计分公式与来源分级的定义见 [suite-spec.md](suite-spec.md)。
> `akb audit` 逐条机检本文中标 **[机检]** 的规则。

## 1. 有效运行（valid）

1. **[机检]** 所有 benchmark 都跑完，没有一个被跳过。
2. **[机检]** 每个 benchmark 的正确性检查通过：
   - graph：方案过 schema 和插件声明的规则（R0–R5），golden 通过；
   - analytic：旋钮在边界内，约束全部满足，各阶段时间有限且非负；
   - agentic：每个 case 的输出摘要等于 `golden.json`。
3. **[机检]** 参考文件的 `definition_sha256` 与当前 benchmark 定义一致（参考值不过期）。
4. **[机检]** peak 配置必须通过 `validate_config`；base 配置不得修改。

任一条不满足，结果为 `invalid`，不产出套件分。

## 2. 重复与稳定性

| 来源 | 最少重复次数 | 读数 | 稳定性门 |
|------|--------------|------|----------|
| `simulated` / `calibrated-sim` | 1（虚拟时钟确定性） | 唯一值 | 不适用 |
| `measured` | **[机检]** 3 | 中位数 | **[机检]** 每个 case 的 CV ≤ 套件 `run_rules.cv_gate`（默认 5%） |

- measured 重复次数不足，或 CV 超门：结果降为 `estimate`，并写明原因。
- 预热：measured 后端每个 case 先跑 1 次不计时。cpu-native 由运行时内置；external-cmd 由外部
  命令自行负责，并在返回的 `warmup` 字段中声明。

## 3. 正式结果（official-candidate）

同时满足以下条件：

1. **[机检]** 有效运行（§1）。
2. **[机检]** 全部 benchmark 来源为 `measured`。
3. **[机检]** 参考文件来源为 `measured`，且不是占位参考机（`placeholder: false`）。
4. **[机检]** 满足 §2 的重复次数与 CV 门。
5. **[机检]** 结果包包含 SUT 指纹（`akb doctor`）。
6. 人工：第三方按 [reproduce.md](reproduce.md) 复现，ratio 偏差 ≤ 5%。

## 4. base / peak 允许做什么

| 项目 | base | peak |
|------|------|------|
| 调度方案（graph） | benchmark 声明的 `base_plan` | 任意过 R1–R5 的 `plan.json` |
| 旋钮（analytic / agentic） | 默认值 | 声明范围内的任意值 |
| 冻结 kernel 清单 | 不可改 | 不可改 |
| workload / case / golden | 不可改 | 不可改 |
| 仿真常数（machines/*.yaml） | 描述 SUT，不是调优手段 | 同 base |
| 校准文件 | 只可来自 `akb calibrate import` | 同 base |

- 方案的决策延迟只认 bench 外部计时（`akb tune`）。方案自报值仅作注释。

## 5. 结果包与审核

- 每次 `akb suite run` 写出 `results/<suite>-<machine>-<ts>/`，包含：
  - `result.json`：套件分、逐 case 原始样本、配置与定义哈希、指纹、来源与规则判定；
  - `report.md`：人读版；
  - `configs/`：本次使用的 base/peak 配置副本；
  - `SHA256SUMS`：以上文件的校验和。
- `akb audit <result.json>` 从原始样本复算 ratio 与几何平均，核对哈希与本文规则，输出
  PASS/FAIL。任一 **[机检]** 项不过即 FAIL。

## 6. 校准门（calibrated-sim）

- `akb calibrate import` 只用 benchmark 声明的拟合集（基线方案）拟合缩放系数 \(k\)，在留出集
  （非基线方案）上报告误差和排序：
  - 平均绝对百分比误差 MAPE ≤ 15%；
  - 逐 case 方案排序的 Spearman ρ ≥ 0.8。
- 两个阈值是 tentative，G0 裁决后只改 `akbench.framework.calibration.GATE`。
- 不过门的校准文件仍可写出，但标 `gate: failed`，host-sim 拒绝加载。
