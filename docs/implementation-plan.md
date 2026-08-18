# Social Memory Copilot — 实施计划

> 带长期记忆的数字人格与社交助手 / Digital-persona social assistant with long-term memory
>
> 状态：**Phase 1–11 全部完成**。本文档在每个 Phase 结束后更新，下方「执行结果」记录实际落地情况。

## 0. 环境核查结果（Phase 1，实测）

| 项 | 实测结果 |
|---|---|
| 工作目录 | `/Users/zijun/Documents/career`（求职资料库，含 60 个已有条目） |
| Git | **不是 Git 仓库**（`fatal: not a git repository`） |
| 落点决策 | 新建子目录 `social-memory-copilot/`，**不触碰任何已有文件** |
| Python | 系统 3.9.6 太旧；使用 `python3.13`（3.13.15，Homebrew）建 `.venv` |
| Docker | Docker 29.5.2 + Compose v5.1.3，daemon 运行中；**宿主 5432/54322 已被占用**（既有 supabase 容器），因此本项目 Postgres 映射到 **55432** |
| Google ADK | PyPI 最新稳定版 **2.7.1**（`requires_python >=3.10`），已安装并实测 |

### ADK API 核对（不凭记忆，全部由已安装的 2.7.1 introspect 得到）

实测确认的接口（`docs/adk-api-notes.md` 有完整记录）：

- `google.adk.agents.LlmAgent(name=, model=, instruction=, tools=[...], before_model_callback=, ...)`
- `google.adk.runners.Runner(*, app_name=, agent=, session_service=, memory_service=None, ...)`
  - `Runner.run_async(*, user_id, session_id, new_message: types.Content, state_delta=None, run_config=None)` → `AsyncGenerator[Event]`
- `google.adk.sessions.{InMemorySessionService, DatabaseSessionService, Session, State}`
  - `create_session(*, app_name, user_id, state=None, session_id=None)`；`DatabaseSessionService(db_url=...)` 需要 `google-adk[db]`
- `google.adk.tools.ToolContext`：`.state` / `.actions` / `.user_id` / `.session` / `.invocation_id` / `.request_confirmation(hint=, payload=)`
- 2.x 的回调签名是 `Context`（不是 1.x 的 `CallbackContext`）——这是本次核对最重要的一条
- 模型接入：`google.adk.models.BaseLlm`（可自定义子类）、`google.adk.models.google_llm.Gemini`（`gemini-.*`）、`google.adk.models.lite_llm.LiteLlm(model=...)`

**已跑通的冒烟测试**：自定义 `ScriptedLlm(BaseLlm)` + `LlmAgent` + 函数工具 → Runner 产出 function_call / function_response / text 三个事件，且工具通过 `tool_context.state` 写入的状态在 `get_session` 后仍在。这条决定了"测试不依赖真实付费 API"的可行路径。

## 1. 系统架构

```
用户输入
  ↓
[1] IntentClassifier ──► Intent(greeting|recall|draft|task|memory_write|meta|other)
  ↓
[2] RetrievalGate ────► RetrievalDecision{should_retrieve, rewritten_query,
  ↓                        person_filter, memory_types, time_range, reason}
[3] 查询改写 + 过滤条件（user_id 强制注入）
  ↓
┌──────────────┬──────────────┐
│ [4] BM25     │ [5] Vector   │  ← 两路都强制 user_id 隔离
│  倒排索引     │  pgvector    │
└──────┬───────┴──────┬───────┘
       └──► [6] RRF 融合 (保留 lexical_rank / vector_rank / fusion_score)
                 ↓
            [7] Reranker（NoOp | Heuristic | CrossEncoder，可降级）
                 ↓
            [8] 时间/重要性/置信度 透明调权
                 ↓
            [9] MemoryContext（带 <untrusted_memory> 边界 + citation）
                 ↓
            [10] ADK LlmAgent 推理 + 工具调用
                 ↓
            [11] HITL：高风险工具只产出 PendingAction，不执行
                 ↓
            [12] 用户确认 → Executor 执行 → 写状态/事件/指标
```

### 为什么是单主 Agent

第一版采用 **1 个主 ADK `LlmAgent` + 7 个工具 + 显式状态机**。意图识别与检索 gate 不做成子 Agent，而是做成主 Agent 的 `before_model_callback` 前置管线，理由：

1. gate 需要被**独立评测**（Precision/Recall/F1/不必要检索率），做成确定性可注入的组件比做成子 Agent 好测；
2. gate 的输出是结构化 `RetrievalDecision`，不需要多轮对话能力；
3. 避免为"展示多 Agent"付出 transfer 的延迟和不可控性。

若后续要加，最合理的拆分点是 memory-curation agent（离线做记忆去重/摘要/过期），那是异步批处理，不在 MVP 内。

## 2. 技术选型与取舍

| 组件 | 选型 | 理由 / 取舍 |
|---|---|---|
| Agent 框架 | Google ADK 2.7.1 | 任务要求；用 `LlmAgent` + `FunctionTool` + `DatabaseSessionService` |
| Web | FastAPI + Pydantic v2 | 异步、schema 即文档 |
| ORM | SQLAlchemy 2.x **async** + psycopg3 | 全链路 async，避免与 ADK 异步工具混用线程池 |
| DB | Postgres 17 + pgvector 0.8 | `vector` 列 + HNSW cosine 索引 |
| 迁移 | Alembic | |
| 词法检索 | **自研 BM25**，倒排索引落在 `memory_term` 表 | 不用 PG `tsvector`：中文分词 PG 原生不支持；自研可控、可测、可解释，且 tokenizer 是独立接口 |
| 中文分词 | jieba（可插拔 `Tokenizer` 协议） | 局限写进 README |
| Embedding | Provider 抽象：`hashing`(离线默认) / `sentence-transformers`(离线真语义) / `gemini` / `litellm` | 测试与评测**永不**打付费 API |
| Reranker | `noop` / `heuristic`(零依赖，真实现) / `cross_encoder`(可选，模型过大可关) | 不可用时降级到 heuristic→noop |
| 前端 | 单文件 HTML+原生 JS（无构建） | 不让前端吃掉核心交付时间 |

### 明确不做（范围控制）
Kubernetes、消息队列、多租户计费、流式 SSE、鉴权体系（用 `X-User-Id` 头模拟，但**隔离逻辑是真的**并有测试）。

## 3. 数据模型

```
users(逻辑上由 user_id 字符串表示，不建表)
persons(id, user_id, display_name, aliases[], normalized_name, notes, created_at, updated_at)
memories(id, user_id, person_id?, memory_type, content, normalized_content,
         importance, confidence, source_type, source_reference, consent_status,
         created_at, occurred_at?, expires_at?, embedding vector(N), metadata jsonb)
memory_terms(memory_id, term, tf)                 -- BM25 倒排
memory_stats(user_id, total_docs, avg_doc_len)    -- BM25 语料统计
pending_actions(id, user_id, session_id, action_type, payload jsonb, status,
                hint, created_at, resolved_at, result jsonb, error)
reminders(id, user_id, person_id?, title, due_at, status, source_action_id, created_at)
turn_traces(id, trace_id, session_id, user_id_hash, intent, decision jsonb,
            latencies jsonb, memory_ids[], tool_calls jsonb, error_category, created_at)
```

- `memory_type ∈ {person_profile, preference, relationship, event, commitment, interaction_summary}`
- `consent_status ∈ {pending, confirmed, rejected}` — 推断记忆默认 `pending`
- `pending_actions.status ∈ {proposed, confirmed, rejected, executed, failed}`

**ADK session 状态**独立存在 ADK 自己的 `DatabaseSessionService` 表里（同一个库），短期记忆 key：
`current_person_id / current_goal / current_draft / pending_action_id / pending_memory_ids / last_tool_calls / last_retrieval`。

## 4. 实施阶段

| Phase | 内容 | 出口条件 |
|---|---|---|
| 1 | 环境核查 + 本文档 | ✅ ADK API 已实测 |
| 2 | 骨架 / 配置 / compose / alembic | `make migrate` 通过 |
| 3 | 模型 + 仓储 CRUD + 隔离 | CRUD 与隔离测试通过 |
| 4 | tokenizer / BM25 / vector / RRF / reranker | 检索单测通过 |
| 5 | gate + ADK agent + 7 工具 | 脚本化 LLM 跑通多轮 |
| 6 | HITL 状态机 | "未确认不执行"测试通过 |
| 7 | API + UI | `/health` `/ready` 通过 |
| 8 | 合成数据 seed | `make seed` 可重复执行 |
| 9 | 测试 + 评测 | `make test` / `make eval` 出真实数字 |
| 10 | 全量验证 | 验收清单逐条核 |
| 11 | README + 简历材料 | 只写跑出来的数字 |

### 执行结果（实测）

| Phase | 出口条件 | 实际结果 |
|---|---|---|
| 1 | ADK API 已实测 | ✅ introspect google-adk 2.7.1，记录在 `docs/adk-api-notes.md` |
| 2 | `make migrate` 通过 | ✅ pgvector(384) + HNSW cosine 索引建成 |
| 3 | CRUD 与隔离测试通过 | ✅ 18 条 CRUD + 18 条隔离测试 |
| 4 | 检索单测通过 | ✅ BM25/RRF/rerank/调权共 70+ 条单测 |
| 5 | 脚本化 LLM 跑通多轮 | ✅ `ScriptedLlm` 驱动真实 ADK 循环，14 条 agent 集成测试 |
| 6 | 「未确认不执行」测试通过 | ✅ 18 条 HITL 测试，含状态机可达性断言 |
| 7 | `/health` `/ready` 通过 | ✅ 23 条 API 测试 + 单文件演示 UI |
| 8 | `make seed` 可重复执行 | ✅ 144 条记忆 / 8 位联系人 / 4 条注入样本 |
| 9 | `make test` / `make eval` 出真实数字 | ✅ 354 测试通过；四方案对比 Recall@5 0.682→0.889 |
| 10 | 验收清单逐条核 | ✅ 删卷重建后完整跑通全流程 |
| 11 | 只写跑出来的数字 | ✅ README + `docs/resume-bullets-zh.md` |

## 5. 风险与取舍

| 风险 | 处理 |
|---|---|
| 无 LLM API Key | 全部离线能力（检索/DB/工具/HITL/评测）用 `ScriptedLlm` 打通并测试；Agent 端到端指标标 N/A 并给出补跑命令 |
| 离线 embedding 语义弱 | 默认 `hashing`（确定性、零下载）但会**如实**导致 vector 路指标偏低；提供 `sentence-transformers` 多语言小模型作为真语义选项，报告注明用的是哪一个 |
| CrossEncoder 模型过大 | 默认关闭，`heuristic` 作为始终可用的真实现；不可用时降级并记录 |
| 中文分词质量 | jieba 精确模式 + 全角/繁简/大小写归一；局限（未登录人名、繁简边界）写进 README |
| 宿主端口冲突 | Postgres 用 55432 |
| 评测数据自造 | 明确标注"合成数据、自建标注"，不与公开 benchmark 比较，不外推 |

## 6. 开发过程中发现并修复的问题

这些是实际踩到的坑，记录下来比只留最终结果更有价值：

1. **向量检索延迟显示 16 秒** —— 本地 embedding 模型首次加载被算进了检索耗时。
   加 `warmup_embedder()` 显式预热后降到约 17–27ms。不修的话整份延迟报告都是错的。
2. **起草消息语气恒为 neutral** —— 两个独立原因叠加：(a) gate 把「上周」变成硬时间窗，
   把无时效的 preference 记忆整个滤掉；(b) 偏好点查按 `created_at` 排序，
   取到的是注入样本和 confidence=0.35 的猜测。修法：draft 意图不加时间窗与类型收窄；
   新增 `list_preferences()` 按 importance 排序并过滤低置信。
3. **`"hi there"` 被判成代词指代** —— ASCII 线索用子串匹配，`"there"` 命中了代词 `"her"`。
   改为 ASCII 线索按词边界匹配。
4. **ADK 工具 schema 为空** —— 计时装饰器用 `**kwargs` 包装，`inspect.signature` 拿不到真实签名，
   模型看到的是无参数工具。改用 `functools.wraps` 让签名透过 `__wrapped__` 暴露。
5. **单元测试超时 3 分钟** —— `build_reranker("cross_encoder")` 真的去下载 1.1GB 模型。
   给单元测试强制 `HF_HUB_OFFLINE=1`，降级路径因此走的是真实失败而非 mock。
6. **`draft_message` 的前置检查被自己绕过** —— 偏好补齐逻辑放在了「必须先检索」的闸门之前，
   导致没检索也能出稿。把闸门移到补齐之前。
7. **演示脚本里有一条恒真断言** —— `not zh_in_lex or True`，而且原命题本身站不住
   （BM25 靠共享的 `AI` token 确实能命中中文记忆）。换成零词形重叠的查询重新验证。
8. **演示脚本第二次运行崩溃** —— 上一轮遗留的 proposed 动作让第一句话走了 HITL 续跑分支。
   这其实反向证明了跨会话恢复有效；给演示加了状态清理保证可重复。

## 7. 已知未解决 / 明确不做

- **未解决**：`semantic` 分组 Recall@5 仅 0.571，需要 cross-encoder 才能改善（默认关闭）。
- **未解决**：时间冲突的两条矛盾记忆目前只做到「都召回」，没做到「显式标注矛盾」。
- **未解决**：记忆去重与摘要没做；填充数据已显示中等相关内容会稀释排序。
- **明确不做**（范围控制）：Kubernetes、消息队列、真实鉴权体系、流式 SSE、并发压测。
- **明确不做**：在测试集上调 gate 规则来刷 F1（已有一条漏检刻意保留）。
