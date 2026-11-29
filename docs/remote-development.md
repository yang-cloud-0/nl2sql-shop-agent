# 远端开发与联调

日常在 Windows 本机编辑代码和运行 FastAPI。MySQL、Elasticsearch、向量库和 Embedding 服务可以放在实验室 Linux 服务器，由用户态 Docker Compose 管理。本机通过 SSH 本地转发连接依赖，应用继续使用回环地址。

## 环境怎么分

| 位置 | 职责 |
| --- | --- |
| 本机 | 编辑和调试 Python 服务，运行测试，发出 SSE 请求并查看结果 |
| Linux 开发机 | 用独立 Compose 项目运行 MySQL、Elasticsearch、Qdrant，以及需要常驻的 Embedding 服务 |
| SSH | 只转发应用需要的端口，依赖服务发布在开发机回环地址，本机配置从未跟踪的环境文件读取 |

开发机的 Docker 数据目录、Compose 项目名和数据卷需要与其他项目分开。无外网时可在有网络的机器准备固定版本镜像，再用 `docker load` 导入。离线模型通过只读挂载提供，传输前后校验 SHA-256。

## 环境验收

1. 查容器健康、索引状态和数据量，确认模型向量维数与索引配置一致。
2. 本机经 SSH 隧道调用本机 FastAPI，确认 SSE 到达 `result` 或明确的 `error`。
3. 用同一份数据和只读数据库连接独立执行标准 SQL，按结果集核对应用返回。

2026-11-27 的课程参考项目联调中，MySQL、Elasticsearch（IK）、Qdrant 和 TEI 在 Linux 开发机运行，本机发出「统计华北地区的销售总额」。SSE 与独立只读 SQL 都返回 41,099.50，独立 SQL 连接订单事实表与区域维表后汇总。该记录使用课程样例库，数据和本仓库的 800 笔确定性订单不同。

本仓库自己的 40 题真实模型跑分使用 SQLite 与内存检索。测试集、模型和判分口径见[评测记录](../eval/records/README.md)。
