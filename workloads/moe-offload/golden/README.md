# golden/

每个 case 的参考输出放这里，命名与 `cases.yaml` 的 `golden` 字段一致（例如 `case_0001.json`）。

M0 允许为空：`cases.yaml` 的 `golden` 写 `null`；一旦写了路径，加载器会检查文件存在，缺失直接报错。
Q4（golden 容差作用对象与阈值）未裁决，本目录只定结构，不预生成数值。
