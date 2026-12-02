# Kernel 冻结策略与来源说明（I4）

`frozen.lock.json` 是 kernel 事实源：方案的 `placement.kernel_id` 只能从中解析
（R4 语义校验强制），调度器**只能选、不能改**——提交物无代码，归因才干净
（design.md §9 反作弊第 2 条）。

## 条目格式（已冻结）

每个 kernel 条目：

| 字段 | 含义 |
|---|---|
| `source` | 实现来源，取 `sources` 图例之一：`runtime-builtin` / `cann-bench-season2` / `akbench-cpu` |
| `version` | 锁定版本号。**当前全部 `tentative`**，Q3 裁决后回填具体版本（随评测镜像固化） |
| `quantization` | 量化格式（v0 全部 w4a16） |
| `kinds` | 适用的 DAG 算子类别；R4 用它拒绝 kind 不匹配的引用 |
| `notes` | 来源/状态说明 |

顶层 `provenance` 标注整个清单的证据等级；当前 `tentative`，G0 裁决后按条目回填。

## 来源论证（候选，未裁决）

- **NPU 侧**：attention/router 类优先 vLLM-ascend/CANN 运行时内置实现
  （`runtime-builtin`）；专家 GEMM 类以 cann-bench Season2 已验证 Ascend C 算子为
  候选（`cann-bench-season2`），对应 task.md M0 第 2 项"可复用 Season2 已验证算子"。
- **CPU 侧**：鲲鹏 NEON/SVE GEMV 类专家计算（`akbench-cpu`）为本仓库自带实现的
  候选；按双架构规则 8(c)，本机只做接口与逻辑，编译与运行验证一律留上靶。

## 与 Q3 的关系

开放问题 **Q3（kernel 来源）** 悬置，裁决时点 G0/I7。本迭代只锁**条目格式**与
**占位条目**；"NPU 侧以 vLLM-ascend 原生算子为准、还是允许冻结清单内 Season2
算子"的裁决落地后：回填 `source`/`version`、顶层 `provenance` 改
`measured`，并重跑受影响基线的锚点。

## 变更规则

1. 清单在 G0 后进入冻结：只允许追加新 kernel 或修错，**不允许**改既有条目的
   语义；版本变更必须同步升 `schema_version` 小版本并重跑基线锚点（tok/s 分母
   变了，历史 SAP 不可比）。
2. 每次变更在 git 历史留 tag，评测报告附带的指纹记录 lock 文件版本。
3. CPU 侧 kernel 的 aarch64 编译产物只在评测镜像内构建，不入库（仓库不收二进制）。
