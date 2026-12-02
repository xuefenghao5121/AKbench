# runtime-adapter 接口与运行时能力矩阵（I5 起维护）

## adapter 接口契约（v0）

```python
class RuntimeAdapter(Protocol):
    def translate(self, plan, workload, fingerprint=None) -> RuntimeOps: ...
    def execute(self, ops, cases, fingerprint=None) -> list[CaseMetrics]: ...
```

- `translate`：声明式方案 JSON × workload DAG × 硬件指纹 → **与 case 无关**的指令
  序列 `RuntimeOps`（placement 设备 + kernel 选择 + stream 顺序 + 算子属性）。
  语义错误在这里报"运行时能力不足"，不允许静默忽略任何 schema 字段（design §5.1
  执行语义全覆盖原则）。
- `execute`：逐 case 执行指令序列，产出 `CaseMetrics`（四层剖面：e2e / stage /
  interaction / utilization）。**凡用于打分的量一律由 bench 外部测量**；
  `decision_latency_ms` 是外部计时位（T5.8），adapter 只透传，不自报。
  命名注记：workplan T5.1 写的 `RawMetrics` 落地为逐 case 的 `CaseMetrics`（list）。

当前实现：

| adapter | 状态 | 说明 |
|---|---|---|
| `MockAdapter`（`src/akbench/executor/mock_adapter.py`） | I5 落地 | 解析式 roofline 模型，全部产出 `synthetic: true` |
| vLLM-ascend adapter | M1（上靶） | 翻译为 vLLM-ascend 调度指令，真执行 |

### mock 模型摘要

逐 token 逐层：每侧时延 = max(字节/带宽, FLOP/算力)（roofline 下界，线性无重叠）；
字节 = Σ af × (权重读 + 激活 IO)，attention 额外读全量 KV（随 seq_len 增长）；
同层双端有算子时激活值往返 2 次按链路带宽计时；利用率 = 搬运字节/(服务时间×峰值带宽)。
模型常数集中在 `MockParams`（constructed 占位，T1.6 标定）：
NPU 400 GB/s / 100 TOPS，CPU 200 GB/s / 4 TOPS，链路 32 GB/s。

**纪律**：mock 输出是方法学回归床（单调性/管线/评分的正确性），不是性能预测。
单测断言的是 offload > 全 CPU、长序列变慢、利用率饱和这类**模型性质**，
不校准绝对数值。所有 mock 报告强制 `synthetic: true`。

## 运行时能力矩阵（M1 第一周回填）

schema 字段 × vLLM-ascend 实测支持情况；未回填前全部标"未验证"。
规则：某字段实测不支持 → 从 v0 schema 删除（不留死字段），并在下表记录。

| schema 字段 | vLLM-ascend 支持 | 证据（命令/版本/日期） |
|---|---|---|
| `placement[].device = kunpeng_cpu` | 未验证 | M1 上靶 |
| `placement[].sharding = column_wise / row_wise` | 未验证 | M1 上靶（v0 基线全 none） |
| `placement[].cpu_affinity`（NUMA 绑核） | 未验证 | M1 上靶 |
| `placement[].kernel_id`（冻结清单解析） | 未验证 | M1 上靶（Q3 裁决后） |
| `order.streams`（多流与跨 stream 顺序） | 未验证 | M1 上靶 |
| `order.overlap_hints`（callback/copy/event） | 未验证 | M1 上塔；mock v0 不建模重叠 |
| `scheduler_meta.*`（注释字段，不进评分） | n/a | 设计即外部计时 |
