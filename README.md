# 电商经营数据问数 Agent（nl2sql-shop-agent）

用自然语言问电商经营数据，例如"华南大区 10 月的 GMV 是多少"，Agent 生成 SQL、执行，并通过 SSE 把每一步进度推给前端。

参照课程项目 shopkeeper-agent 的整体设计独立实现，核心思路是：**先召回元数据，再生成 SQL**。在此基础上做了 7 处改造：修复进度误写、加纠错回边、加只读防护、支持多轮追问与口径反问、封装 MCP Server、自建评测集，以及根据评测错因新增的**指标口径检查**。

## 要解决的问题

让大模型直接写 SQL，常见三类错误：

| 错误 | 例子 | 本项目的做法 |
|---|---|---|
| 选错表、写错字段 | 写出不存在的 `area` 字段 | 只给模型看召回并裁剪后的表结构；EXPLAIN 预检，失败了回到纠错节点 |
| 取值写错 | 把"北京"写成"北京市" | 维度取值放进 ES，命中的取值挂在字段上，一起写进提示词 |
| 指标口径算错 | GMV 把退款订单也算进去 | 指标口径（表达式和过滤条件）登记在元数据里，召回后写进提示词；同一个说法对应多个口径时，反问用户 |

为什么不把整个库的表结构都塞进提示词：真实数仓有几百张表，塞不下，而且无关的表越多，模型越容易选错。只召回相关字段，提示词更短，也更准。

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                          # 40 个离线测试，无需启动外部服务

docker compose up -d               # MySQL 8 + Qdrant + Elasticsearch
cp .env.example .env               # 填 LLM_API_KEY（任意 OpenAI 兼容端点）
DW_ADMIN_URL='mysql+aiomysql://<admin-user>:<password>@127.0.0.1:3306/shop_dw' python -m scripts.build_meta   # 替换占位符后离线建库
uvicorn app.main:app --reload      # 打开 http://127.0.0.1:8000

INTEGRATION=1 pytest tests/test_integration.py -q   # 在真实依赖上跑集成测试（不需要模型）
python -m scripts.eval --tag v1    # 用真实模型跑 40 题评测
python -m app.mcp_server           # 以 stdio 方式启动 MCP Server
```

示例数据（`app/sample_db.py`）是用固定随机种子生成的虚构数据：60 个用户、11 个商品、800 笔订单，时间范围是 2026-01-01 到 2026-11-20。

本机只运行应用、依赖服务放远端的做法见[远端开发与联调](docs/remote-development.md)。

## 架构

```
            ┌───────────── 离线建库 scripts/build_meta.py ─────────────┐
 meta.yaml ─┤ 字段描述 + 别名 → Embedding → Qdrant「column」集合      │
            │ 指标口径 + 别名 → Embedding → Qdrant「metric」集合      │
 MySQL  ────┤ sync_values 字段的去重取值 → ES「column_value」索引     │
            └──────────────────────────────────────────────────────────┘

 在线：POST /api/query（SSE）或 MCP 工具 query_data
 rewrite_question → extract_keywords ─┬→ recall_column ─┐
   （有历史时改写追问）  （分词+同义扩展）├→ recall_metric ─┼→ merge_retrieved ─┬→ filter_table ──┐
                                      └→ recall_value ──┘ （按 column_id 去重   └→ filter_metric ─┤
                                                             补齐主外键）       （歧义时 interrupt）│
   ┌───────────────────────────────────────────────────────────────────────────────────────────┘
   └→ add_extra_context → generate_sql → validate_sql ──(通过)──→ run_sql → END
                                          ▲     │ 有错且未达上限
                                          └ correct_sql ◄┘
                                                │ 已达上限 / 被只读防护拦截 → END，返回 error
```

在原项目 12 个节点的基础上，前面加了 `rewrite_question`，一共 13 个节点。

| 模块 | 文件 | 说明 |
|---|---|---|
| 状态与依赖 | `app/agent/state.py` | State 只放可以序列化的查询数据，交给 checkpointer 保存；客户端和连接池放在 Context，通过 LangGraph Runtime 注入 |
| 节点 | `app/agent/nodes.py` | 每个节点读 State、只做一件事，再返回要更新的字段 |
| 图 | `app/agent/graph.py` | 并行扇出与扇入、条件边、校验回边 |
| 只读防护 | `app/agent/guard.py` | 用 sqlglot 把 SQL 解析成语法树后校验 |
| 提示词 | `app/agent/prompts.py` | 每个提示词以【任务：xxx】开头，便于看日志和在测试里路由假模型 |
| 存储 | `app/stores.py` | Qdrant 向量检索、ES 全文检索，以及内存版实现（测试用） |
| 接口 | `app/main.py` | FastAPI SSE 接口：progress / result / error / clarify |
| MCP | `app/mcp_server.py` | list_tables / list_metrics / query_data |
| 评测 | `app/evaluation.py`、`eval/questions.yaml` | 40 题，带标准 SQL |

### 几个关键设计

**1. 三路召回，为什么取值走 ES。** 字段和指标是"意思相近就算命中"，适合用向量检索；取值是"华为""银川"这类专有名词，需要字面匹配，用全文检索更稳。三路召回从 `extract_keywords` 扇出、并行执行，各写各的 State 字段，到 `merge_retrieved` 汇合。汇合时按 `column_id`（`表名.字段名`）去重，并给涉及的每张表补上主外键，不然模型写不出 JOIN。

**2. 模型只做选择，程序负责裁剪。** `filter_table` 只让模型回答"保留哪些表、哪些字段"，由程序 `prune_tables` 按选择裁剪表结构：模型编造的字段直接丢掉，主外键始终保留；如果模型一个合法的选择都没给，就退回全部候选。这样即使模型出错，上下文也不会因此出错。

**3. 纠错回边与上限。** 原逻辑是校验失败后纠错一次就直接执行，纠错后的 SQL 没有再校验。改造后 `correct_sql → validate_sql` 形成回边，State 里的 `retries` 计数，默认最多纠错 2 次。达到上限就结束并返回错误，不再调用模型。

**4. 只读防护：两道防线。**
- 程序层（`guard.py`）：只放行单条 SELECT 或 UNION；拒绝写操作、`SELECT INTO`、`INTO OUTFILE`、加锁读、跨库访问、系统变量与 `USER()`/`VERSION()` 等系统函数，以及 SLEEP、BENCHMARK、LOAD_FILE；判断 CTE 引用时区分同名的物理表；没写 LIMIT 的自动补 200，执行的是去掉注释后重新生成的 SQL。普通语法错误和不带库名的未知表名交给纠错，纠错后仍从头过防护。被判为不安全的 SQL 不交给模型去"修"，直接拒绝，否则提示注入可以诱导模型反复尝试。
- 数据库层：在线查询使用 `readonly` 账号，只有 SELECT 权限（`docker/mysql/02_readonly_user.sql`），会话级 `MAX_EXECUTION_TIME=5s`。

**5. 多轮追问与口径反问。** checkpointer 按 `session_id` 保存状态，`history` 字段以 `operator.add` 作为 reducer，只记录成功的轮次。追问"那华南呢"时，`rewrite_question` 结合最近 3 轮的问题和 SQL，把它改写成一个完整的问题。"销售额"既可能指 GMV（只算已支付），也可能指下单金额（含退款），这时 `filter_metric` 调用 `interrupt()` 暂停整张图，前端收到 `clarify` 事件，用户选择后带上 `answer` 再请求一次，图通过 `Command(resume=...)` 从这个节点继续执行。

## SSE 消息

| event | 何时发送 | data |
|---|---|---|
| `progress` | 每个节点开始、成功或失败时 | `step` `status`（running / success / error）`detail` |
| `result` | 查询成功 | `session_id` `question`（改写后的问题）`sql` `columns` `rows` |
| `error` | 模型或数据库报错、纠错达到上限、被只读防护拦截 | `message` `sql` |
| `clarify` | 指标口径有歧义 | `question` `options` `session_id` |

响应头带 `X-Accel-Buffering: no`，防止经过 Nginx 时被缓冲。`EventSource` 只支持 GET，所以示例页面用 `fetch` 加 `ReadableStream` 手动解析 POST 返回的 SSE。

## MCP Server

在 Claude Desktop 的 `claude_desktop_config.json` 里加入：

```json
{
  "mcpServers": {
    "shop-nl2sql": {
      "command": "/绝对路径/.venv/bin/python",
      "args": ["-m", "app.mcp_server"],
      "cwd": "/绝对路径/nl2sql-shop-agent"
    }
  }
}
```

## 测试与评测

**离线测试（40 个，`pytest -q`）**：用 SQLite 内存库、Qdrant `:memory:`、内存版取值检索和按任务路由的假模型（`tests/fakes.py`），覆盖三路召回、裁剪、纠错回边、上限、只读防护、多轮、反问、SSE 接口、MCP 协议和评测判分。

**集成测试（1 个，`INTEGRATION=1`）**：在 docker compose 起的真实 MySQL、Qdrant、ES 上跑。已实测通过，建库写入 18 个字段、5 个指标、43 个取值；40 条标准 SQL 用只读账号全部能执行；用只读账号执行 DELETE 被数据库拒绝（ERROR 1142）。

**评测集（40 题，`eval/questions.yaml`）**：每题都有人工写的标准 SQL。判分按归一化后的结果多重集合比较。逐题原始输出、具体判分规则和复现命令见[本地评测记录](eval/records/README.md)。

**实测结果**（2026-11-28，本地模式 `--local`：SQLite + Qdrant 内存模式，数据与 MySQL 版相同；模型 qwen-plus，Embedding 百炼 text-embedding-v3；代码提交 a0128ce）：

| 版本 | 题数 | SQL 可执行率 | 结果正确率 | 触发纠错 | 反问 | 平均耗时 |
|---|---|---|---|---|---|---|
| v1-no-retry（`--max-retries 0`） | 40 | 100.0% | 75.0% | 0 | 1 | 5.6s |
| v2-retry2（默认最多重试 2 次） | 40 | 100.0% | 77.5% | 0 | 2 | 5.7s |

怎么读这组数字：

- **纠错回边这一轮一次都没被触发**。40 条 SQL 第一次生成就全部通过了 sqlglot 校验和 EXPLAIN，所以两次运行的重试次数都是 0。v2 多对的 1 题（#13 整体退款率）同样是 0 次重试答对的，差别来自模型两次生成本身不一样，**不能说成“纠错把正确率提高了 2.5 个点”**。纠错回边的作用目前只有单元测试覆盖（用假模型构造执行失败的 SQL）。
- **同一份配置两次相差 1 题**，说明 40 题规模下有 ±1～2 题的随机波动，比较版本差异时应该多跑几次取平均。
- **剩下的错题 SQL 都能执行，错在口径或结果形式**（v2 的 9 道错题，逐题对照标准 SQL 归类）：

| 类型 | 题号 | 说明 |
| --- | --- | --- |
| 指标过滤条件没带上 | #4、#25、#29、#34 | 元数据里“订单量”的口径是 `status = '已支付'`，模型生成时没加这个条件，把所有状态的订单都算进去了 |
| 去重口径错误 | #24 | 问“多少用户”，模型写成 `COUNT(order_id)`，应该是 `COUNT(DISTINCT user_id)` |
| 结果形式和标准答案不同 | #19、#28、#30、#40 | 数值本身基本对，但多返回了列（#28、#30），或者把“分组”写成了一行两列（#19），或者月份格式是 `11` 而不是 `2026-11`（#40）。判分按结果集严格比较，这几题算错 |

前两类是真正的业务口径错误，共 5 题。下一步最值得做的是在 SQL 生成后加一个**指标条件检查**：问题命中了某个指标，就检查生成的 SQL 是否包含它的 `condition`，缺了就走纠错回边。第三类说明判分规则偏严，可以改成“只比较标准答案里有的列”，但这会让分数变好看，所以先保持严格判分，如实列出。

> 这里的数字只填脚本实际跑出来的结果，不手填、不估算。

## 改造 7：指标口径检查（根据评测错因做的改进）

v2 评测的 9 道错题里，有 4 道（#4、#25、#29、#34）SQL 都能执行，错在漏了“订单量只算已支付订单”这个口径条件。数据库不会报错，EXPLAIN 也查不出来，所以前面的校验都拦不住。

做法（`app/agent/metric_check.py`）：SQL 通过只读防护和 EXPLAIN 之后，再用 sqlglot 检查本次涉及的指标，其 `condition`（如 `fact_order.status = '已支付'`）在 SQL 里有没有出现。WHERE、CASE WHEN、ON 里出现都算，忽略表别名。漏了就作为校验错误交给纠错节点，复用已有的回边和重试上限。

两个刻意的取舍：

- **尊重用户的明确意图**：SQL 里已经写了 `status = '已退款'`，说明用户问的就是退款订单，这时不强加“已支付”。
- **只检查简单的等值 / IN 条件**：更复杂的条件不检查，宁可漏检，也不误判正确的 SQL（误判会把对的答案送去“纠错”，反而改坏）。

**离线验证**（不调用模型，`python -m scripts.replay_metric_check`）：把检查器套在 v2 评测里模型真实生成的 40 条 SQL 上回放，**4 道漏口径的错题全部拦下，31 道判对的题零误报**（已写成回归测试）。回放时用“问题里出现指标名或别名”来近似线上的指标召回。

本轮补充了判断条件位置的回归测试。单独展示在 SELECT 列里的比较表达式，以及 `NOT IN` 等否定条件，都不能作为已应用指标条件的证据。重跑 v2 的 40 条 SQL 离线回放，仍拦下 4 道漏口径题，31 道正确题 0 误报。

**真实模型复测（2026-12-01）**。用 `qwen-plus` 在同一代码和同一套 40 题上分别关闭与开启检查，两组都答对 31 题，错题与历史 v2 完全相同。四道漏条件题均未修复。新增诊断发现四题都召回了「订单量」，却在指标筛选时被丢掉。开启检查还把商品查询 #28 拦到重试耗尽，使 SQL 可执行数从 40 降到 39。[测试条件、逐题 SQL 和诊断](eval/records/2026-12-01-metric-ab/README.md)。

**随后修复指标筛选**。按元数据保留显式订单量，尊重用户给出的订单状态范围，并让纯商品目录查询绕过订单指标。同样开启检查，原 40 题从 **31/40 提升到 36/40**，原漏条件的四题全部答对，#28 恢复执行并答对。#23 在加入仅有取消订单的新用户后，修复前后分别返回 60 和 61，标准答案为 61。[完整复测、6 道独立回归题和逐题 SQL](eval/records/2026-12-01-metric-selection/README.md)。

## 改造 8：区分计数对象，明确返回格式

针对 #24，明确只问购买用户数时，绕过召回的订单量指标，生成 SQL 时按 `user_id` 去重。若 SQL 仍直接对订单行或订单 ID 计数，则进入已有纠错流程。另补充分组输出、排名返回列与 `YYYY-MM` 月份格式的约束。

真实 `qwen-plus` 重跑原 40 题全部通过，上一轮正确的 36 题没有退化。#24 首条 SQL 直接返回 34 位用户，独立回归中问相同商品的订单数仍返回 43 笔。新增 6 题单独计分，全部通过。[测试条件、逐题 SQL 和结果](eval/records/2026-12-01-result-shape/README.md)。

### 独立 20 题验证

在同一 Agent 版本上固定一套未参与调规则的新题，包含混合计数、跨月统计与 4 组三轮会话。`qwen-plus` 实测 **18/20**，SQL 全部可执行。两道错题的改写都保留了「苹果手机」，最终 SQL 却只筛苹果品牌，把电脑也纳入统计。[题集、逐题结果、复现和错因](eval/records/2026-12-01-holdout-20/README.md)。

### 多轮商品品类修复

重跑会话 B 并追踪上下文，发现「手机」没有召回成具体值，`category` 字段随后在筛选阶段被裁掉。修复后从商品索引确认题干中的品牌和品类，保留对应字段并校验 SQL。20 题同题回归 **18/20 → 20/20**，新增同品牌跨品类 **6/6**。原 40 题本轮 **39/40**，新增一题因退款率用百分数而判错，另存单题复核结果。[分阶段追踪、逐题 SQL 和复现命令](eval/records/2026-12-02-product-scope/README.md)。

## 改造 9：只读防护红队评测

按攻击意图整理 50 条危险 SQL（越权读表、文件读写、加锁、系统信息泄露等），离线评测程序层防护。修复前拦截 **31/50**，放行的包括 CTE 同名遮蔽（`WITH tables AS (SELECT * FROM information_schema.tables) ...`）、带库名的表、`FOR UPDATE`、`USER()`。修复后 **50/50**，标准 SQL 和真实模型生成过的 SQL 共 444 次检查误杀 **0**。红队集是看过代码后写的，所以这个数字只说明已知绕过都补上了，数据库只读账号仍是必要的第二道防线。[分类结果、绕过原理和局限](eval/records/2026-12-05-guard-redteam/README.md)。

```bash
python -m scripts.guard_eval --tag guard-after   # 不调模型，几秒跑完
```

## 改造 10：故障注入，验证纠错回边

真实评测里纠错回边一次都没触发过，无法证明它有用。于是把模型的第一条 SQL 按固定规则改坏（字段、表名、取值、漏口径、语法），看能不能被发现并修好。离线检出发现两个缺口：表名写错 **40/40** 被当成不安全 SQL 直接拒绝、永远进不了纠错；取值写错（`'北京' → '北京市'`）**0/33** 被检出，用户会拿到一个看起来正常的错数。修复后五类故障离线检出全部达到 100%，直接拒绝 40 → 0，真实模型答对过的 122 条 SQL 重放新校验误报 **0**。真实模型的修复率待在有密钥的机器上运行 `python -m scripts.eval --local --fault all`。[注入规则、前后对照和复现命令](eval/records/2026-12-05-fault-injection/README.md)。

## 分阶段提交与学习笔记

每个提交只完成一个子任务，可以用 `git checkout <hash>` 回到任意阶段，看当时的代码。

| # | 提交 | 学到什么 / 面试可以讲什么 |
|---|---|---|
| 1 | 项目骨架 | 配置集中放在 pydantic-settings 里；三个依赖各自负责什么 |
| 2 | 示例库与元数据 | 元数据是这个项目的"知识库"：字段的业务描述、角色、别名、指标口径 |
| 3 | 元数据仓库与 Embedding | 没有密钥时用哈希向量兜底，它**没有语义能力**，只是为了能离线跑通；业务词加入 jieba 词典 |
| 4 | 大区字段 | 为多轮追问准备数据 |
| 5 | 离线建库 | 离线建库和在线查询分开；为什么取值走 ES，字段走向量 |
| 6 | 状态图骨架 | State 和 Context 的区别；`get_stream_writer` 上报自定义进度 |
| 7 | 三路并行召回 | 扇出、扇入的写法：`add_edge([a, b, c], "merge")`；按 column_id 去重并补齐主外键 |
| 8 | 过滤裁剪 | "模型做选择，程序做执行"，防止模型编造字段 |
| 9 | 生成、校验、执行 | EXPLAIN 预检只解析不执行；这一版按原项目逻辑只纠错一次，**并且原样复现了原项目的进度误写问题** |
| 10 | SSE 接口 | `stream_mode=["custom","values"]` 同时拿到进度和最终状态；为什么要关闭 Nginx 缓冲 |
| 11 | 修复进度误写 | 失败分支把进度写成了 success，前端显示和真实执行路径对不上；补了回归用例 |
| 12 | 纠错回边与上限 | 条件边返回 END；为什么纠错后的 SQL 必须重新校验 |
| 13 | 只读防护 | 为什么用语法树而不是正则；被拦截的 SQL 为什么不交给模型修 |
| 14 | 多轮与反问 | checkpointer、reducer、`interrupt` 与 `Command(resume)` |
| 15 | MCP Server | MCP 是什么：把能力以标准协议暴露给任意 Agent 客户端 |
| 16 | 评测集 | 判分规则怎么定；为什么题目里的时间要写成明确日期 |
| 17 | 集成测试 | 单元测试用假实现，集成测试用真实依赖，两者分工不同 |

建议的复盘顺序：先看 `graph.py` 顶部的图 → 用 `tests/test_sql_flow.py` 跟一遍完整流程 → 再看 `guard.py` 和 `test_guard.py` → 最后看 `test_multiturn.py` 里的 interrupt。

## 已知局限

- 指标筛选对显式订单量、常见商品目录与状态范围措辞有确定规则。其他指标仍依赖召回和模型筛选。原 40 题结果来自固定样例库和一次真实模型运行，计数校验只覆盖常见的直接计订单写法。
- checkpointer 是内存版，进程重启后会话就丢了；多实例部署要换成 Redis 或 Postgres 版本。
- 没有做接口限流和鉴权。
- 无密钥时用的哈希向量只能匹配字面，换成真实 Embedding（如 text-embedding-v3）后召回效果才有意义。
- ES 用的是 standard 分词器（中文按单字切分），生产环境应换成 IK 分词器。
- 示例数据只有 3 张表、800 笔订单，没有验证过大规模数仓下的召回效果。
