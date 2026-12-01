# 本地真实模型评测记录

## 2026-12-01 指标检查开关对照

同版关闭和开启组均为 **31/40 正确**，原漏条件题修复 **0/4**，新增错题 **0 道**。开启组有一道原错题从可执行变为不可执行。[复现命令、逐题 JSON 和六题诊断](2026-12-01-metric-ab/README.md)。

## 原始输出

| 文件 | 题数 | SQL 可执行 | 结果正确 | 触发纠错 |
| --- | ---: | ---: | ---: | ---: |
| [v1-no-retry.json](full/v1-no-retry.json) | 40 | 40 | 30（75.0%） | 0 |
| [v2-retry2.json](full/v2-retry2.json) | 40 | 40 | 31（77.5%） | 0 |
| [smoke.json](full/smoke.json) | 3 | 3 | 3 | 0 |

每条记录包含题号、问题、生成 SQL、判分、纠错次数、反问标记、耗时和错误字段。冒烟记录仅覆盖前 3 题，用于验证链路。目录下原有的 [v2 精简记录](v2-retry2.json) 继续供口径检查的离线回放脚本读取。

## 复现条件

- 两次 40 题运行日期为 2026-11-28，代码基线为 `a0128ce`。生成模型为百炼 `qwen-plus`，向量模型为 `text-embedding-v3`。
- 题集与人工标准 SQL 见 [questions.yaml](../questions.yaml)。使用 [确定性示例数据](../../app/sample_db.py)。本地模式用 SQLite、Qdrant 内存索引和内存取值检索。
- 判分按结果多重集合比较，保留重复行次数，忽略行序和每行值的排列。数值按脚本实现归一化，绝对值小于 1 的数舍入到 4 位小数，其余舍入到 2 位小数。
- 用相同基线分别执行以下两条命令。模型配置参照仓库的 `.env.example`，密钥在本地配置。

```bash
python -m scripts.eval --local --tag v1-no-retry --max-retries 0
python -m scripts.eval --local --tag v2-retry2 --max-retries 2
```

两轮均未触发纠错，不能把多答对的 1 题归因于重试。v3 的配置错误运行未产生有效跑分。口径检查的 4/4 拦截和 31 道正确题零误报来自对 v2 输出的离线回放，可在当前开发分支运行 `python -m scripts.replay_metric_check` 复核。
