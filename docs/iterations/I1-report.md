# I1 迭代报告：硬件指纹与 akb doctor

- **日期**：2026-12-02
- **硬件环境**：本机（x86_64，i7-13700，24 核；无 NPU，符合 `[无NPU]` 标注）
- **tag**：`i1-done`（T1.6 上靶回填显式延后，见结论）
- **工期**：计划 3 天 / 实际 1 天

## 功能目标

一条命令产出机器的硬件指纹 JSON（CPU/NPU/版本/拓扑），无 NPU 机器上以 degraded 模式给出明确缺失项。

## 任务清单

- [x] T1.1 `workloads/metadata/schema.json`（metadata 自身的 JSON Schema：指纹/容量/锚点三段）
- [x] T1.2 采集器：`parse_lscpu`（双语标签）、`parse_npu_smi`（容错表格正则）、`detect_cann_version`
- [x] T1.3 双架构 fixture（x86 实测中/英 locale + 鲲鹏 aarch64 构造 + npu-smi 单卡/8 卡构造）+ 单测 16 项，degraded 三场景（missing / execution failed / unparseable）全覆盖
- [x] T1.4 `akb doctor [--json] [--reference]`：指纹汇总、与 metadata 比对、漂移退出码 1
- [x] T1.5 `workloads/metadata/hw-910b_kp920.json` 占位初版（provenance: constructed）
- [ ] **T1.6 [上靶] 目标机跑 doctor 回填真实指纹** —— 显式延后：目标机远程访问暂缓（用户指示），恢复后第一个动作即执行此任务并把 constructed fixture 换成 measured

## 验收命令与实际输出

**验收 1**：本机 degraded 模式

```bash
$ akb doctor --json | jq '.devices'
[]
$ akb doctor --json | jq '.degraded'
[
  "npu-smi unavailable",
  "CANN toolkit not found"
]
```

**验收 2**：采集器单测

```bash
$ python3 -m pytest tests/test_doctor.py -q
................                                                         [100%]
16 passed in 0.06s
```

**附加验证**：与占位参考文件比对，漂移字段与退出码正确

```bash
$ akb doctor --reference workloads/metadata/hw-910b_kp920.json; echo $?
comparison  : drift
  drift     : cpu.arch: expected aarch64, actual x86_64
  ...
  drift     : npu.count: expected 1, actual 0
exit=1
```

## 开放问题状态

本迭代未触及 Q1–Q6，全部维持悬置（裁决时点 I7/G0）。

## 结论

- 验收：**通过**（验收命令全部本机可跑且实际输出如上）
- 架构双轨（全局规则 8）落实：`arch` 为指纹一等字段；x86 与 aarch64 同一解析路径；fixture 双轨并在 `tests/fixtures/README.md` 登记 provenance；locale 双轨（lscpu 中英文标签 + 全角/半角冒号均兼容，采集强制 `LC_ALL=C`）
- T1.6 延后不阻塞 I2（依赖仅 I0）；上靶窗口恢复时的动作清单：① 目标机 `akb doctor --json` 采集；② 回填 `hw-910b_kp920.json`（provenance 改 measured）；③ 用实测输出替换 constructed fixture；④ 若 npu-smi 实际列布局与构造 fixture 不符，修 `parse_npu_smi` 正则并补测
- 过程记录（三个实测发现，均已修复并有测试覆盖）：中文 locale lscpu 用全角冒号；PCI BDF 三段为 16 进制；npu-smi 设备行正则初版贪掉了 Health 列
