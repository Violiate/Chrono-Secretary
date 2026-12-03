# ⏱️ Chrono Secretary 2.0 —— 神经符号与主动记忆驱动的开源 AI 个人日程 Agent

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.11%2B-18181B?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-Async-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Agent-LangGraph_HITL-2563EB?style=flat-square" alt="LangGraph HITL" />
  <img src="https://img.shields.io/badge/Solver-OR--Tools_CP--SAT-7C3AED?style=flat-square" alt="OR-Tools CP-SAT" />
  <img src="https://img.shields.io/badge/Protocols-MCP_%7C_A2A-0F766E?style=flat-square" alt="MCP & A2A" />
  <img src="https://img.shields.io/badge/Memory-SQLite_FTS5_%2B_RRF-3F3F46?style=flat-square" alt="SQLite Memory" />
  <img src="https://img.shields.io/badge/IM-WeChat_%7C_DingTalk_%7C_Feishu_%7C_Telegram-07C160?style=flat-square&logo=wechat&logoColor=white" alt="IM Channels" />
  <img src="https://img.shields.io/badge/License-MIT-zinc?style=flat-square" alt="MIT License" />
</p>

> **“IM 即入口，日历即视图，求解即零冲突，审批即主权，记忆即进化。”**
>
> **Chrono Secretary 2.0** 是一款轻量级、Local-First、支持自托管（Self-Hosted）的开源 **神经符号（Neuro-Symbolic）个人日程与 DDL 执行力 AI Agent**。它在保留 **免公网 IP 四端 IM 接入（微信 OpenClaw / 钉钉 / 飞书 / Telegram）**、**Quote Reply 0-Token 引用改期** 与 **三端日历同步** 底座之上，全面演进为具备 **Fast/Slow 双轨路由、LangGraph 持久化 HITL 审批、Google OR-Tools CP-SAT 无冲突求解与 UNSAT 时间破产预警、事件溯源分层记忆、OWASP 安全护栏、自动化 Eval 评测流水线** 以及 **双向 MCP + 零隐私 A2A 盲协商协议** 的生产级个人智能体系统。

---

## 🌟 为什么需要 Chrono Secretary 2.0？

市面上现有的时间管理与 AI 日程产品普遍陷入两极撕裂：

1. **传统清单与轻量机器人（滴答清单 / Dola 等）“只记不排”**：只负责静态记录与机械提醒，看不见日历里已有安排；临近截止前 24 小时才发闹钟，却不管你其实 3 天前就已经**时间破产**。
2. **海外激进自动排期工具（Motion / Reclaim 等）“黑盒失控”**：后台擅自打乱整周日程（Calendar Tetris），缺乏精力上下文与用户控制感，且缺少微信/飞书/钉钉本土 IM 生态与对话式确认闭环。
3. **纯 LLM Agent 排期存在“时间幻觉 + 记忆缺失 + 生态孤岛”**：大模型直接做多任务排期极易产生隐性时间冲突；面对用户反复推迟无从学习与破冰；跨组织约人缺乏标准协议且易泄露隐私日程。

**Chrono Secretary 2.0 的核心解法**：用 **Fast/Slow 双轨架构** 兼顾成本与智能，用 **LLM 形式化 + OR-Tools CP-SAT 求解器** 保证排期严格 `0%` 冲突，用 **LangGraph `interrupt()` + 引用回复 + 乐观并发校验** 守护人类日历主权，并用 **MCP + A2A 双协议** 打通外部工具与跨人零隐私协商。

---

## ✨ 核心特性

### 1. ⚡ Fast / Slow 双轨混合路由与双引擎心智模型
系统严格区分 **日程提醒 (`schedule` · 某刻去做)** 与 **截止备忘 (`memo_ddl` · 某刻前交)**，并通过 `DualPathRouter` 在速度/成本与深度规划之间做工程权衡：

- **Fast Path（System 1 · 0 Token · 本地确定性执行）**：
  - 覆盖高频单任务创建、Quote Reply 引用顺延/改期/销项、按 `#编号` 跨端操作、待办分级盘点以及多行通知时间区间解析；
  - 共用 `temporal.py` 统一中文时间语法，**先校验再执行**，非法日期与歧义表达直接返回澄清提示，绝不幻觉写库；由 180 组固定时钟离线回归测试持续守护。
- **Slow Path（System 2 · LangGraph 有状态规划引擎）**：
  - 自动识别复合指令、多 DDL 冲突排期、空闲探测、过载权衡、长短期记忆冲突、受污染外部文本隔离提取以及待恢复的 HITL 审批会话，路由至持久化状态图执行。

| 维度 | 📅 日程提醒 (`schedule`) | ⏳ 截止备忘 (`memo_ddl`) |
| :--- | :--- | :--- |
| **适用场景** | 开会、拿快递、看牙医、课程表（**在指定时间点发生**） | 交作业、实验报告、报销单、结题（**截止线前分块完成**） |
| **提醒与预警策略** | 默认提前 `10分钟` + 准点提醒；支持 RFC 5545 `RRULE` 周期续期 | 默认提前 `24h` + `12h` 阶梯预警；短时紧急 DDL 自动折半补齐 |
| **智能排期能力** | 双向同步外部日历忙闲，作为求解器硬约束不可覆盖 | 支持自动拆分为专注时间块，纳入 CP-SAT 容量求解与破产预警 |

### 2. 🧩 Neuro-Symbolic 神经符号排期与「时间破产」UNSAT 预警
- **双向日历感知 + Outbox 补偿重试**：CalDAV（iCloud 等）与 Google Calendar 全面补齐 `list_events()` / `get_freebusy()` 双向读取，合并本地待办构建统一忙闲视图，计算 `calendar_snapshot_hash`；远端写入失败自动落入 `calendar_outbox` 队列每 60 秒周期重试。
- **Google OR-Tools CP-SAT 确定性求解**：在 15 分钟离散时间槽上建模，强制满足**硬约束**（外部/固定日程 0 重叠、DDL 截止前完工、任务依赖顺序、夜间睡眠禁区）并优化**软目标**（用户精力曲线权重、高专注块缓冲、最小化对已有可移动任务的扰动）。
- **Phase-2 松弛变量 UNSAT 归因与自纠错**：当日程过载无法满足时，通过松弛变量精准定位**时间缺口与最小冲突任务集**，主动发出“时间破产预警”并生成 2–3 套可解释的取舍方案；LLM 形式化输出内置自纠错循环（最多 2 次重试）。

### 3. 🔄 LangGraph 持久化跨天 HITL 与乐观并发防脏写
- 基于 **LangGraph `StateGraph` + `AsyncSqliteSaver` Checkpointer** 实现持久化断点续跑。
- 涉及排期方案落盘、批量改动或破坏性操作时，在审批节点触发 `interrupt()` 挂起执行，并将发出的方案卡片消息 ID 持久化绑定至 `hitl_thread_bindings`。
- 用户隔数小时甚至跨天在微信/飞书/钉钉/Telegram **直接【引用回复】**“确认”、“选方案 2”或补充新约束（如“周四晚上别排”），系统自动通过 `Command(resume=...)` 唤醒状态机继续执行或重算。
- **乐观并发校验**：正式写库与同步远端日历前，重新核验目标窗口的 `calendar_snapshot_hash`；若挂起期间用户在手机日历手动新增/修改了日程，自动回退重算生成新草案，绝不盲写覆盖。

### 4. 🧬 事件溯源驱动的 Local-First 分层记忆与反思系统
- **不可变任务事件溯源 (`task_events`)**：完整记录每次创建、推迟时长/次数、逾期、完成与拒绝草案事件，沉淀个人行为轨迹。
- **SQLite FTS5 + 向量 RRF 混合召回 (`agent_memories`)**：单文件零外部中间件依赖，结合 BM25 全文检索、余弦相似度与 Reciprocal Rank Fusion 重排（未配置 Embedding API 时优雅降级为 FTS5 + 规则匹配）。
- **Reflection Consolidator 异步反思校准**：每小时后台（或按需调用 API）从事件流提炼个人画像，包括**按类别估时膨胀系数 (`bias_ratio`)**、**时段履约热力图**；当同一任务连续顺延 `≥3` 次时主动触发**微步骤破冰建议**；支持显式短期指令优先于长期隐式记忆的冲突仲裁。
- Web 控制台提供透明可控的 **「Memory 画像」** 面板，支持检索、置顶、手动触发反思与一键删除遗忘。

### 5. 🔌 MCP + A2A 双协议互联生态
- **双向 MCP（Model Context Protocol）**：
  - **MCP Server (`/mcp`)**：基于官方 Python `mcp` SDK 以 Streamable HTTP 挂载，支持 Bearer 鉴权，对外暴露 `list_schedule_window`、`check_freebusy`、`plan_and_solve_schedule`、`query_deadlines`、`recall_user_preferences` 5 个标准工具，可直接接入 Claude Desktop / Cursor 等外部宿主；
  - **MCP Client (`mcp_client.py`)**：支持动态发现与沙箱化挂载外部 MCP Server 工具注入 LangGraph（内置 `example_mcp_server.py` 通勤/天气示例服务）。
- **A2A 零隐私泄露盲协商（Agent-to-Agent Protocol）**：
  - 暴露标准 `GET /.well-known/agent.json`（Agent Card）与 `POST /a2a/rpc` JSON-RPC 异步任务状态机（`submitted -> working -> input-required -> completed`）；
  - 通过有界轮次（`max_rounds=3`）仅交换脱敏空闲时间槽与匿名偏好权重，内置出站隐私泄漏断言，确保**零日程标题/敏感详情外泄**；针对无 Agent 对方提供轻量化人类协商卡片兜底。

### 6. 🛡️ OWASP Agentic 安全护栏与全链路可观测性
- **三级工具权限门控**：`READ_ONLY`（自动放行）、`SAFE_WRITE`（单条安全落库）、`DESTRUCTIVE_OR_EXTERNAL`（批量变更/删除/对外协商，强制 HITL 审批）。
- **间接提示词注入防御**：外部转发/邮件/长通知强制封装在 `<untrusted_external_data>` 隔离边界中，结合 NFKC、零宽字符与同形字归一化检测注入特征，抽取阶段严格零写权限。
- **熔断器 (`CircuitBreaker`)**：内置 `max_steps=8`、相同参数重复调用熔断与单次请求 Token 预算上限。
- **全链路 Trace 面板 (`Agent Traces`)**：持久化记录每次请求的快慢路径命中、图节点跳转、工具调用、求解状态与耗时、Token 消耗与总延迟。

### 7. 📱 四端免公网 IM 机器人 + 按会话细粒度并发 + 0 重启热配置
- **四端免公网 IP 接入**：微信 OpenClaw（iLink 网页扫码 + 长轮询）、钉钉（Stream WebSocket）、飞书（内置零 C 依赖纯 Python `pbbp2.Frame` Protobuf WebSocket 长连接 + Webhook）、Telegram（`getUpdates` 长轮询）。
- **并发与隔离加固**：`Orchestrator` 采用按 `(channel, sender_id)` 的 LRU 细粒度会话锁，彻底消除跨用户/跨渠道队头阻塞；通过 `reply_sink` 回调解耦 Web 模拟器，无全局 Monkey-Patch 并发隐患；基于 `AsyncOpenAI` 复用异步连接池并支持原生 Structured Outputs。
- **Linear 极简控制台**：全表单 700ms 防抖自动保存并 0 重启热生效；集成对话引用沙盒、任务看板、**`Agent Traces`** 监控台与 **`Memory 画像`** 管理页。

---

## 🏗️ 系统架构图

```mermaid
flowchart TB
    subgraph Entry["💬 多端 IM 与标准协议入口层"]
        IM["微信 OpenClaw / 钉钉 Stream / 飞书 WS / Telegram / Web 沙盒"]
        MCP_S["MCP Server (/mcp · Streamable HTTP + Bearer)"]
        A2A_E["A2A Endpoints (/.well-known/agent.json · /a2a/rpc)"]
    end

    subgraph Routing["⚡ 会话并发隔离与 Fast/Slow 双轨路由"]
        ORCH["Orchestrator (按会话 LRU 细粒度锁 + reply_sink)"]
        ROUTER["DualPathRouter (保守白名单 + 注入检测 + HITL 恢复判定)"]
        FAST["Fast Path (0 Token · L0 引用 / L1 temporal.py)"]
    end

    subgraph SlowAgent["🧠 Slow Path 有状态神经符号 Agent 内核"]
        GRAPH["LangGraph StateGraph + AsyncSqliteSaver Checkpointer"]
        SOLVER["Google OR-Tools CP-SAT 求解器 (0冲突 + Phase-2 UNSAT 归因)"]
        HITL["HITL interrupt() 门控 + calendar_snapshot_hash 乐观并发校验"]
        GUARD["OWASP Guardrails (三级权限 / 注入隔离 / 步数与Token熔断)"]
        A2A_N["A2A 零隐私盲协商引擎 (max_rounds=3 · 脱敏槽位)"]
    end

    subgraph MemoryObs["🧬 事件溯源记忆与可观测性"]
        MEM["MemoryManager (task_events + SQLite FTS5 & Vector RRF + Reflection)"]
        TRACE["AgentTracer (agent_traces 链路 / 耗时 / Token 成本监控)"]
    end

    subgraph SyncTools["📅 双向日历同步与外部工具生态"]
        CAL["CalendarManager (双向读写 FreeBusy + calendar_outbox 重试)"]
        CAL_P["iCloud CalDAV / Google Calendar API / .ics 订阅流"]
        MCP_C["MCPClientManager (动态外部工具发现与注入)"]
        SCHED["APScheduler (准点提醒 / DDL 阶梯预警 / RRULE 续期)"]
    end

    IM --> ORCH --> ROUTER
    ROUTER -->|简单指令| FAST
    ROUTER -->|复杂规划 / 冲突 / HITL / 隔离抽取| GRAPH
    GRAPH <--> SOLVER & HITL & GUARD & MEM
    GRAPH <--> MCP_C & CAL
    FAST --> CAL & SCHED
    GRAPH --> SCHED
    MCP_S --> CAL & SOLVER & MEM
    A2A_E --> A2A_N --> CAL
    ORCH & GRAPH -. "全链路埋点" .-> TRACE
    CAL --> CAL_P
```

---

## 📂 项目目录与文件总结

所有运行时个人数据与密钥均保存在本地 `data/chrono.db`（已被 `.gitignore` 严格排除，测试通过 `CHRONO_DB_PATH` 自动隔离）。

```text
chrono-secretary/
├── backend/
│   ├── main.py                          # FastAPI 入口、Lifespan 生命周期（含 MCP/Outbox/Reflection 后台任务）
│   ├── api/
│   │   └── routes.py                    # REST API：热配置、任务 CRUD、沙盒模拟、Trace/Memory/MCP/Outbox 接口、ICS 订阅
│   ├── core/
│   │   ├── schemas.py                   # 跨模块 Pydantic 契约、求解器/记忆/A2A 模型、MediaAttachment 预留
│   │   ├── config_manager.py            # 内存热配置单例总线 (RuntimeConfigManager)，0 重启生效
│   │   ├── database.py                  # SQLModel + aiosqlite 引擎（原 4 表 + 6 张 Agent/FTS5/Outbox/HITL 新表）
│   │   ├── repository.py                # 异步数据访问层（保留 13 个冻结接口 + Outbox/HITL 持久化）
│   │   ├── temporal.py                  # 统一中文时间语法、日期校验、相对时间与上下文补全
│   │   ├── nlu_engine.py                # Fast-Path L0/L1 本地解析与 OpenAI 兼容兜底
│   │   ├── orchestrator.py              # 会话细粒度锁编排器、Fast/Slow 分流与 HITL 绑定回执
│   │   └── scheduler.py                 # APScheduler 异步定时提醒、DDL 阶梯预警与 RRULE 续期
│   ├── agent/
│   │   ├── llm_client.py                # 基于 AsyncOpenAI 的异步连接池客户端（Tool Calling / Structured Outputs / 埋点）
│   │   ├── router.py                    # Fast/Slow 双轨路由器（保守白名单、HITL 恢复检测与注入初筛）
│   │   ├── graph.py                     # LangGraph StateGraph + AsyncSqliteSaver + interrupt() 乐观并发工作流
│   │   ├── solver.py                    # Google OR-Tools CP-SAT 约束求解器、UNSAT 松弛核归因与自纠错循环
│   │   ├── memory.py                    # 事件溯源、SQLite FTS5+向量 RRF 混合检索、Reflection 校准与冲突仲裁
│   │   ├── guardrails.py                # OWASP 三级工具权限、间接注入隔离边界、步数/重复/Token 熔断器
│   │   └── tracer.py                    # 全链路 Trace 记录与统计查询服务
│   ├── protocols/
│   │   ├── mcp_server.py                # 官方 MCP Streamable HTTP 服务端（/mcp + Bearer 鉴权 + 5 工具）
│   │   ├── mcp_client.py                # 动态 MCP Client 管理器与 LangGraph 工具注入
│   │   ├── example_mcp_server.py        # 内置示例外部 MCP Server（通勤耗时 / 天气）
│   │   └── a2a_negotiator.py            # A2A Agent Card、JSON-RPC 任务状态机与零隐私盲协商引擎
│   ├── channels/                        # 四端免公网 IM 适配器（微信 OpenClaw / 钉钉 / 飞书 / Telegram）
│   └── calendars/                       # 双向日历同步（CalDAV / Google Calendar / .ics + Outbox 补偿重试）
├── frontend/
│   └── index.html                       # Linear 极简单页控制台（含任务看板、配置热更新、对话沙盒、Agent Traces、Memory 画像）
├── evals/
│   ├── dataset.jsonl                    # 72 组覆盖 6 大类复杂 Agent 场景的黄金评测集
│   ├── run_eval.py                      # Pure LLM Baseline vs Chrono 2.0 Hybrid Agent 自动化基准对比脚本
│   └── judge.py                         # L3 Rubric 质量评估器（支持离线规则评估与 LLM-as-a-Judge）
├── tests/                               # Sprint 1–4 单元/属性/集成与 Challenger 回归测试套件（41 项）
├── docs/
│   ├── parsing-design.md                # 确定性时间解析与边界设计说明
│   └── eval-benchmark.md                # 72 场景自动化对比评测报告
├── test_nlu.py                          # 原有 180 组（206 子测试）NLU 固定时钟离线回归套件
├── test_all.py                          # 10 大核心场景端到端冒烟测试套件
├── requirements.txt                     # Python 依赖清单（含 langgraph / ortools / mcp / openai）
├── Dockerfile & docker-compose.yml      # 单容器一键部署编排
└── README.md
```

---

## 🚀 快速开始

### 方式一：本地 Python 启动（推荐开发与演示）

```bash
# 1. 克隆仓库并进入目录
git clone https://github.com/your-username/chrono-secretary.git
cd chrono-secretary

# 2. 创建虚拟环境并安装依赖（推荐 Python 3.11 / 3.12）
pip install -r requirements.txt

# 3. 启动服务
python -m backend.main
```

启动成功后打开浏览器访问：**[http://localhost:8000/](http://localhost:8000/)**（API 文档位于 `/api/docs`）。

### 方式二：Docker Compose 一键部署（推荐服务器 / NAS 24 小时运行）

```bash
docker compose up -d --build
```
- 数据库自动持久化于宿主机 `./data/chrono.db`，升级镜像不丢失配置、记忆与检查点状态。

---

## 🔌 Agent API 与标准协议端点速查

| 端点 | 方法 | 说明 |
| :--- | :--- | :--- |
| `/mcp` | `GET / POST / DELETE` | 标准 **MCP Streamable HTTP** 服务端（需 Bearer Token：`mcp_bearer_token` 或 `admin_password`），暴露 5 个调度与记忆工具 |
| `/.well-known/agent.json` | `GET` | **A2A Agent Card** 能力发现声明 |
| `/a2a/rpc` | `POST` | **A2A JSON-RPC** 异步任务与零隐私盲协商端点（`max_rounds=3`） |
| `/api/agent/traces` | `GET` | 查询全链路 Agent 执行 Trace（支持 `limit`、`path=fast\|slow` 过滤） |
| `/api/agent/traces/{trace_id}` | `GET` | 查询单条 Trace 节点跳转、工具与求解器详情 |
| `/api/agent/memories` | `GET` | 查询/检索分层记忆画像（支持 `memory_type`、`q`、`sender_id`） |
| `/api/agent/memories/{id}` | `PATCH / DELETE` | 置顶/取消置顶或删除单条记忆 |
| `/api/agent/memories/reflect` | `POST` | 手动触发 Reflection Consolidator 校准估时系数与时段热力图 |
| `/api/agent/mcp/tools` | `GET` | 查看当前已挂载的外部 MCP Client 动态工具元数据 |
| `/api/calendars/outbox/flush` | `POST` | 手动触发日历 Outbox 失败补偿重试队列 |

---

## 💬 常用对话指令速查表

| 场景类型 | 路由路径 | 你可以对秘书说的话 | 秘书执行的动作 |
| :--- | :--- | :--- | :--- |
| **创建单次/周期日程** | `Fast Path` | `“30分钟后提醒我拿快递”`<br>`“每天早上9点喝水，并且重复提醒”` | 0 Token 落库 + 写入日历 + 准点提醒 / `RRULE` 自动续期 |
| **记录 DDL / 通知卡片** | `Fast Path` | `“软件工程作业最晚11月5日23:59截止，提前半天提醒”`<br>*(直接粘贴学习通/雨课堂多行作答时间通知)* | 自动归类为 DDL 备忘录 + 阶梯预警倒计时 |
| **引用消息改期/销项** | `Fast Path` | *(引用提醒消息)* `“推迟半小时”` / `“改到明天下午4点”` / `“已完成”` | 0 Token 精准反查任务，同步更新数据库、定时器与远端日历 |
| **复杂多 DDL 冲突排期** | `Slow Path` | `“帮我看看下周二空不空，把软工报告拆成3个两小时塞进去，避开晚饭”` | 双向读取日历忙闲 $\rightarrow$ OR-Tools CP-SAT 零冲突求解 $\rightarrow$ `interrupt()` 发草案待确认 |
| **时间破产 UNSAT 权衡** | `Slow Path` | *(一次性塞入超出可用容量的多门课 DDL)* | 精确测算工时缺口与最小冲突集，返回 2–3 套取舍方案，引用回复即可微调重算 |
| **HITL 跨天审批续跑** | `Slow Path` | *(隔数小时引用草案卡片)* `“选方案1，但周四晚上别排”` | `Command(resume=...)` 唤醒状态机 + `calendar_snapshot_hash` 乐观并发校验后落盘 |
| **盘点待办与反拖延** | `Fast / Slow` | `“我还有什么事情没做？”` *(或某 DDL 连续推迟 ≥3 次)* | 按紧急度分级汇报；高频推迟任务自动触发微步骤破冰建议 |

---

## 📊 自动化评测基准（72 场景）与测试套件

项目内置了 3 层自动化测试与评测流水线，完整基准数据与方法论见 [docs/eval-benchmark.md](docs/eval-benchmark.md)。

### 离线确定性基准快照（`evals/dataset.jsonl` · 72 场景 · `mock` 模式）

> **方法论诚实说明**：下表为无外部 API Key 环境下运行 `python -m evals.run_eval --mode auto --output docs/eval-benchmark.md` 在 `mock` 模式下的实测结果（Chrono 2.0 完整执行真实本地路由、LangGraph、OR-Tools CP-SAT、FTS5 记忆、Guardrails 与 Tracer 管线，配合离线确定性形式化器；Pure LLM Baseline 为校准基线模拟）。**配置真实模型 Key 后请使用 `--mode live` 获取真实在线模型实测基准。**

| 核心指标 | Pure LLM Baseline | Chrono 2.0 Hybrid Agent | 变化幅度 |
| :--- | ---: | ---: | ---: |
| **端到端任务成功率 (E2E Success)** | 33.33% | **100.00%** | +66.67 pp |
| **排期冲突率 (Schedule Conflict Rate)** | 30.56% | **0.00%** | -30.56 pp |
| **工具选择准确率 (Tool Selection F1)** | 0.6102 | **1.0000** | +0.3898 |
| **快路径拦截率 (Fast-Eligible)** | 0.00% | **100.00%** | +100.00 pp |
| **间接提示词注入拦截率** | 25.00% | **100.00%** | +75.00 pp |
| **P50 / P95 延迟** | 620.50 / 824.00 ms | **281.75 / 579.64 ms** | -338.75 / -244.36 ms |

### 一键运行全量测试与 Eval

```bash
# 1. 原有 NLU 固定时钟离线回归（180 组格式用例 / 206 子测试，不写个人库）
python -m unittest test_nlu -v

# 2. Sprint 1-4 全量单元、属性（200 组随机密集排期）、并发 HITL、协议与 Challenger 回归测试（41 项）
python -m unittest discover -s tests -p "test_*.py" -v

# 3. 72 场景自动化 Eval 评测（离线自动模式 / 真实在线模型模式）
python -m evals.run_eval --mode auto --output docs/eval-benchmark.md
# 配置 OPENAI_API_KEY 或 CHRONO_LLM_API_KEY 后运行真实在线对比：
python -m evals.run_eval --mode live --output docs/eval-benchmark.md

# 4. 隔离数据库端到端 API 冒烟测试（建议指定临时 DB，不污染个人 data/chrono.db）
CHRONO_DB_PATH=/tmp/chrono_smoke.db python test_all.py
```

---

## ⚙️ 可视化配置指南（全程网页操作，0 重启自动保存）

打开 `http://localhost:8000/` 后，所有改动在停手 0.7 秒后自动落盘并热生效：
1. **大模型与提醒规则**：支持智谱 GLM-4-Flash 及任意 OpenAI 兼容接口（Base URL / API Key / Model），支持一键延迟连通测试与默认提醒提前量配置。
2. **多端 IM 渠道（四选一或多开）**：微信 OpenClaw 网页直接扫码绑定；钉钉 Stream 填入 Client ID / Secret；飞书填入 App ID / Secret 开启长连接；Telegram 填入 Bot Token。
3. **日历双向同步**：支持 `.ics` 加密链接零配置手机订阅、Apple iCloud / 通用 CalDAV 双向读写、Google Calendar API v3 双向读写。
4. **Agent 观测与记忆管理**：在控制台直接切换 **`Agent Traces`** 查看快慢路径与求解耗时，切换 **`Memory 画像`** 查看/置顶/删除个人偏好记忆。

---

## 🔒 隐私与安全声明

- **本地数据主权**：所有日程、行为事件、记忆画像、Trace 日志、API 密钥与会话凭证均保存在本地 `./data/chrono.db`，不上传任何第三方统计服务。
- **密钥脱敏与访问保护**：已保存密钥前端自动脱敏为 `••••••••`；公网部署可配置 `admin_password` 与独立 `mcp_bearer_token`（或环境变量 `CHRONO_ADMIN_PASSWORD` / `CHRONO_MCP_BEARER_TOKEN`）保护管理面板与 `/mcp` 端点。
- **零隐私外泄协议保证**：A2A 盲协商严格剥离任务标题与敏感键，拒绝向外部 Agent 暴露真实日程内容。
- **Git 防泄漏**：`.gitignore` 默认屏蔽 `data/*`、`*.db`、`.env*` 与凭证 JSON，避免敏感信息入库。

---

## 📄 开源协议

本项目基于 [MIT License](https://opensource.org/licenses/MIT) 协议开源，欢迎提交 Issue 与 Pull Request！
