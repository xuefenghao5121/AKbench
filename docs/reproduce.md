# 复现 AKbench 结果

套件分怎么算见 [suite-spec.md](suite-spec.md)，怎样才算有效见 [run-rules.md](run-rules.md)。
本文只回答：第二个人怎样把仓库里的结果再跑出来，以及真机测量命令怎么接。

## 1. 环境

| 目的 | 需要 |
|------|------|
| 仿真套件（`akb-infer`、`akb-train`）和审核 | Python ≥ 3.10，无 NPU。数字与 CPU 架构无关 |
| `akb-agentic` 正确性 | 同上。输出摘要跨 x86_64 / aarch64 一致；墙钟随机器变，不与已提交参考值对比 |
| 正式 Domain B 分 | 独占的鲲鹏 + 昇腾、`npu-smi`、CANN、vLLM-ascend 或 torch_npu。本仓库的 CI 没有这些 |

`docker/base`、`docker/dev`、`docker/eval` 写的是目标镜像的构建方式，版本用 ARG 锁定。
本环境没有 Docker，也没有昇腾基础镜像，**这三份 Dockerfile 没有在这里构建过**。

## 2. 安装并复现

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
bash scripts/reproduce.sh
```

脚本做两件事：

1. 用 `host-sim` 重跑 `regression/*.host-sim.json` 里的每套「套件 @ 机器」，
   `akb suite compare` 对比逐 case 中位数和套件分，再 `akb audit` 审核刚写出的结果包。
2. 用 `cpu-native` 跑 `akb-agentic`（1 次重复），只审核正确性和结果包，不比较墙钟。

通过时最后一行是 `== reproduce PASS ==`。`akb audit` 的 PASS 表示结果包自洽且运行有效
（仿真结果的 `score_class` 仍是 `estimate`，不是正式结果）。

已提交的参考值：

| 文件 | 机器 | 来源 |
|------|------|------|
| `reference/akb-infer.json`、`reference/akb-train.json` | `ref-910b_kp920` | 仿真，占位 |
| `reference/akb-agentic.json` | `ci-x86_4c`（4 核 x86） | 实测墙钟，占位。共享虚拟机上的噪声底约 5–8%，所以这套的 `cv_gate` 是 0.08 |

在这台占位机上重新生成 Agentic 参考值：

```bash
akb suite reference akb-agentic --backend cpu-native --machine ci-x86_4c
```

中位数会随宿主机抖动几个百分点。正式参考机应独占，并把 `suites/akb-agentic.yaml` 的
`cv_gate` 改回 0.05。

## 3. 结果包

`akb suite run -o results` 写出 `results/<suite>-<machine>-<时间>/`：

- `result.json`：样本、ratio、套件分、定义哈希、指纹、规则判定
- `report.md`：人读版
- `configs/`：本次 base / peak 配置副本
- `SHA256SUMS`

```bash
akb audit results/<目录>/result.json
```

审核不重跑 benchmark。它用样本重算中位数、case ratio 和几何平均，核对 SHA256SUMS、
benchmark 定义哈希、参考文件、base 是否仍是默认配置、peak 是否仍过校验，并重算
`score_class`。记录被改过，或这次运行本身无效（正确性失败、配置非法），输出 FAIL。

## 4. 测量协议 `akb-measure/0.1`

`external-cmd`、`vllm-ascend`、`torch-npu` 都把测量交给一条外部命令：请求 JSON 从 stdin
进去，回复 JSON 从 stdout 出来。`examples/measure/fake_measure.py` 是没有真机时的替身，
它的数字不是实测。

请求：

| 字段 | 含义 |
|------|------|
| `protocol` | `akb-measure/0.1` |
| `machine` | 机器 id |
| `benchmark`、`version`、`kind` | 哪个 benchmark |
| `metric` | 主指标名 |
| `case` | 本次要测的 case |
| `plan` | graph 类的方案；analytic 类改看 `config.knobs` |
| `repeats` | 希望的样本数。预热由测量命令自己做，不计入样本 |

回复：

| 字段 | 含义 |
|------|------|
| `samples` | 正数数组，单位与主指标一致。中位数和 CV 由 bench 计算 |
| `warmup` | 预热了几次（声明用，bench 不把它当样本） |
| `correctness.ok` | 必须为 `true`。graph / analytic 表示输出校验通过，agentic 不走这条协议 |
| `fingerprint` | 可选，测量端看到的运行时信息 |

命令非 0 退出、stdout 不是 JSON、或 `samples` 里有非正数，这次测量失败，套件不出分。
真机侧的预热、绑核、NUMA 和「等 CPU 与 NPU 都完成再停表」写在对应 benchmark 的
`measurement` 字段里。校准只拟合一个缩放系数，见 [run-rules.md](run-rules.md) §6：

```bash
akb calibrate measure <benchmark> --backend external-cmd --measure-cmd "<命令>" -o samples.json
akb calibrate import samples.json -o calibration.json
akb suite run <suite> --backend host-sim --calibration calibration.json
```

`gate` 不是 `passed` 的校准文件，host-sim 拒绝加载。

## 5. 什么不算复现成功

- 套件分来自 `simulated` 或 `calibrated-sim`，或者参考机 `placeholder: true`。
  这两类结果最多是 `estimate`。
- 在另一台机器上把 `akb-agentic` 的墙钟对上 `reference/akb-agentic.json`。那份参考值只描述
  `ci-x86_4c` 这次占位测量。
- 仅把 Docker 镜像构建出来。镜像还没有在昇腾环境里跑通。
