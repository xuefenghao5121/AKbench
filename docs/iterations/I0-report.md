# I0 迭代报告：工程基座与目录骨架

- **日期**：2026-12-02
- **硬件环境**：本机（x64 Linux，Python 3.12.3；无 NPU，符合迭代标注 `[无NPU]`）
- **tag**：`i0-done`
- **工期**：计划 2 天 / 实际 0.5 天

## 功能目标

仓库成为可安装、可测试、CLI 可调用的 Python 项目，目录与 `docs/design.md` §3 骨架一一对应。

## 任务清单

- [x] T0.1 `pyproject.toml`（src 布局、pytest/ruff 配置）+ `akbench.__version__` + README
- [x] T0.2 目录骨架全量落地（15 个 `.gitkeep`）+ 根 `.gitignore` + `reports/.gitignore`
- [x] T0.3 `akb` CLI 骨架：`doctor/workload/plan/baseline/run` 占位，统一退出码 2；`python -m akbench` 等价
- [x] T0.4 `scripts/run_tests.sh`（ruff + pytest）+ 冒烟测试 4 项
- [x] T0.5 `docs/iterations/_template.md` 迭代报告模板

## 验收命令与实际输出

说明：本机 pip 受 PEP 668 限制，采用 `.venv`（仓库根，已 gitignore）；激活 venv 后验收命令与 workplan 原文一致。

**验收 1**：安装 + 版本 + 占位退出码

```bash
$ pip install -e . && akb --version && akb doctor; test $? -eq 2
akbench 0.1.0
akb doctor: 未实现（占位，I1 落地）
ACCEPT-1 PASS (akb doctor exit=2)
```

**验收 2**：测试入口全绿

```bash
$ bash scripts/run_tests.sh; test $? -eq 0
== ruff check ==
All checks passed!
== pytest ==
....                                                                     [100%]
4 passed in 0.03s
== all green ==
ACCEPT-2 PASS
```

**验收 3**：目录骨架落地

```bash
$ find . -name .gitkeep -not -path './.git/*' | wc -l
15        # ≥ 6，达标
```

## 开放问题状态

本迭代未触及 Q1–Q6，全部维持悬置（裁决时点 I7/G0）。

## 结论

- 验收：**通过**（三条验收命令实际输出如上）
- 进入 I1 条件满足。I1（`akb doctor` 硬件指纹）可直接开工
- 遗留事项：
  1. `.venv` 为本机开发环境，不入库；`run_tests.sh` 已做"venv 优先、系统回退"，CI/Docker 场景可无 venv 运行
  2. 版本号 0.1.0 在 `pyproject.toml` 与 `__init__.py` 双写，后续如需单一来源改 dynamic version（非阻塞）
