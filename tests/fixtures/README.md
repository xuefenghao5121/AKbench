# fixture 来源登记（workplan 全局规则 8：架构双轨）

| 文件 | provenance | 说明 |
|---|---|---|
| `lscpu_x86_64_zh.txt` | **measured** | 本开发机实测（中文 locale，2026-12-02）。证明解析器不依赖英文标签 |
| `lscpu_x86_64_en.txt` | **measured** | 本开发机实测（`LC_ALL=C`，2026-12-02） |
| `lscpu_kunpeng920_aarch64_en.txt` | **constructed** | 按鲲鹏 920 公开规格构造（aarch64 / 2 座 × 64 核 / 8 NUMA × 16 核）。**T1.6 上靶后必须用目标机实测输出替换并改为 measured** |
| `npu_smi_910b_single.txt` | **constructed** | 按 `npu-smi info` 公开文档表格格式构造（单卡 910B3）。列布局随驱动版本变化（vLLM-ascend 安装文档确认），解析器按容错正则实现。**T1.6 上靶后实测替换** |
| `npu_smi_910b_x8.txt` | **constructed** | 同上，8 卡变体，含一个 Alarm 设备，验证健康状态解析与多设备场景 |

原则：`constructed` fixture 只用于本机解析逻辑验证，**不得**作为指纹数据来源或写入 `workloads/metadata/`。
