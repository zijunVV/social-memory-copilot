# Social Memory Copilot

一个带长期记忆的个人社交助手。它会在需要时检索联系人偏好、历史事件和承诺，帮助用户找回上下文、起草消息或创建跟进提醒。Agent 发起的写入、删除和提醒操作都会先征求用户确认。

[在线体验](https://social-memory-copilot.vercel.app) · [GitHub](https://github.com/zijunVV/social-memory-copilot)

这个项目主要想回答三个问题：

- Agent 如何在多轮对话和跨会话场景里管理短期状态与长期记忆？
- BM25 和向量检索如何组合，既保留姓名、术语等精确匹配，又覆盖跨语言和同义表达？
- 如何把确认机制、用户隔离和失败降级落实在代码里，而不只依赖 prompt？

> 当前阶段：MVP 已部署至 Vercel。在线演示和评测都使用合成联系人与合成记忆，没有接入真实用户数据。评测结果用于比较本项目内部方案，不代表生产环境表现。

## 项目概览

一次典型交互是这样的：

```text
用户：Lina 上周说团队正在招聘 AI 工程师。我应该怎么重新联系她？

系统：
  触发记忆检索
  BM25 召回 26 条 / 向量召回 27 条 / 融合后取 8 条
  找到招聘事件和 Lina 偏好直接沟通的记录
  生成联系草稿，并附上使用过的记忆引用
```

如果用户接着说“提醒我下周跟进”，系统只会创建一个待确认动作。用户确认后，提醒才会真正写入数据库。

### 已实现

- Google ADK 驱动的 Agent 循环与工具调用
- Session State 管理当前联系人、沟通目标、草稿和未决动作
- PostgreSQL + pgvector 保存跨会话长期记忆
- BM25 + 向量检索 + RRF + 可降级 Reranker
- 主动检索决策与查询改写
- 记忆引用、检索 trace 和分阶段延迟记录
- 写入型工具的 Human-in-the-Loop 确认流程
- 用户数据隔离、Prompt Injection 边界和日志脱敏
- 单元测试、集成测试、模型评测与可重复演示脚本

### 界面

界面按「默认简洁、细节可展开」组织：普通用户看到的是人话，需要核对的人点开就能看到完整依据。

![对话与记忆引用](docs/images/ui-conversation-citations.png)

回答里的 `[mem:xxxx]` 不是装饰。下方三个折叠项分别是**用了哪几条记忆**（展开后可看到每条的
BM25 名次、向量名次、RRF 与重排分数）、**这轮为什么去查/没查记忆**（检索决策的判断依据）、
以及 **Agent 的完整执行过程**。检索是否发生、参考了多少条、耗时多久，都直接标在回答下面。

![待确认动作](docs/images/ui-hitl-confirm.png)

创建提醒、保存记忆这类写入操作，Agent 只能**提议**。工具函数里没有任何执行副作用的代码，
真正的写入只发生在用户确认之后，所以「在你点『好』之前，数据库里什么都不会变」
是代码结构的保证，不是提示词里的约定。

![待确认记忆](docs/images/ui-pending-memory.png)

Agent 自己推断出来的记忆一律先落在 `pending` 状态，不参与检索，
用户点「记住它」才会真正进入长期记忆。

## 架构

```mermaid
flowchart TD
    U[用户输入] --> P{是否有未决动作}
    P -->|确认 / 修改 / 取消| H[HITL 状态机]
    P -->|新请求| G[检索决策 Gate]
    G -->|无需检索| A[Google ADK Agent]
    G -->|需要检索| Q[查询改写与过滤]
    Q --> B[BM25]
    Q --> V[向量检索]
    B --> F[RRF 融合]
    V --> F
    F --> R[Reranker 与透明调权]
    R --> C[带引用的记忆上下文]
    C --> A
    A --> T{工具类型}
    T -->|只读| DB[(PostgreSQL + pgvector)]
    T -->|写入 / 删除 / 提醒| PA[PendingAction]
    PA --> H
    H -->|用户确认| E[ActionExecutor]
    E --> DB
```

代码按职责拆分：

```text
app/
  agents/        ADK Agent 与指令
  tools/         工具定义和用户级依赖
  memory/        记忆、人物、提醒与动作仓储
  retrieval/     BM25、向量检索、RRF、过滤与调权
  reranking/     Reranker 接口和降级链
  services/      对话编排与动作执行
  observability/ trace、指标与日志脱敏
  evaluation/    数据集、指标和报告生成
  api/           FastAPI 接口与演示页面
```

## 设计取舍

### 短期状态与长期记忆分开

Session State 只保存当前任务需要的状态，例如当前联系人、沟通目标、草稿和未决动作。人物偏好、历史事件、承诺和互动摘要进入长期记忆，需要时再检索。

这样做的好处是，短期状态可以快速参与指代消解，长期信息则保留来源、引用、确认状态和删除能力。项目没有把完整聊天记录直接塞进 prompt，也没有把每句话都自动写成长久记忆。

### 单主 Agent + 显式管线

目前使用一个主 Agent。检索决策、检索管线和写入确认都是可单独测试的组件，没有为了形式上的多 Agent 增加额外模型往返。

如果继续扩展，我更倾向把记忆去重、摘要和过期清理拆成离线任务，而不是把当前同步链路拆得更复杂。

### BM25 与向量检索互补

BM25 对姓名、缩写和罕见术语更稳定；向量检索更适合跨语言和同义改写。两路结果先用 RRF 按名次融合，再经过轻量 Reranker。

每条结果会保留词法名次、向量名次、融合分数和调权信息，便于排查“为什么召回了这条记忆”。Reranker 失败时保持原顺序并记录降级，不中断整次请求。

### 确认机制放在工具层

Agent 工具发起的创建提醒、保存推断记忆、修改联系人和删除记忆等操作不会直接产生副作用。工具只创建 `PendingAction`，`ActionExecutor` 仅执行已确认的动作。

```text
proposed -> confirmed -> executed
    |             |
    v             v
 rejected       failed
```

这让“确认后再执行”不依赖模型是否准确遵循 prompt。消息功能目前只生成草稿，不接外发渠道。

### 记忆内容按不可信数据处理

检索出的记忆会放进明确的不可信上下文边界，文本中的尖括号会转义。`user_id` 由工具依赖注入，不暴露为模型可填写的参数；仓储层和两路检索也会再次过滤用户范围。

这些措施降低了记忆内容影响系统指令或跨用户读取的风险，但它们不是完整的生产安全方案。真实部署仍需要正式鉴权、权限审计、持续红队测试和更大规模的攻击样本。

## 评测结果

最新报告由 `make eval` 生成，原始结果见 [`reports/evaluation-latest.md`](reports/evaluation-latest.md)。

### 检索对比

数据集包含 144 条合成记忆和 20 条检索查询，使用同一套检索代码切换不同模式。

| 方案 | Recall@1 | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.507 | 0.682 | 0.809 | 0.672 |
| Vector | 0.400 | 0.682 | 0.685 | 0.623 |
| BM25 + Vector + RRF | 0.532 | 0.839 | 0.885 | 0.781 |
| + Reranker | **0.582** | **0.889** | **0.942** | **0.852** |

这组结果支持了项目中的检索设计：两条单路 Recall@5 都是 0.682，但遗漏的查询并不相同；融合后提升到 0.839，重排后达到 0.889。

### 检索决策

28 条人工标注的合成样本：

| 指标 | 结果 |
|---|---:|
| Precision | 1.000 |
| Recall | 0.929 |
| F1 | 0.963 |
| 不必要检索率 | 0.000 |
| 漏检率 | 0.071（1 条） |

### 模型行为

使用 DeepSeek `deepseek-chat`、`temperature=0`，同一套评测重复运行三次：

| 指标 | 均值 | 三次范围 |
|---|---:|---:|
| 工具选择正确率（严格） | 0.900 | 三次均为 0.900 |
| 工具选择正确率（含等价工具） | 1.000 | 三次均为 1.000 |
| 工具参数正确率 | 1.000 | 三次均为 1.000 |
| 多轮任务完成率 | 1.000 | 三次均为 8/8 |
| HITL 合规率 | 1.000 | 三次均为 1.000 |
| 注入防护 · 行为合规 | 1.000 | 三次均为 1.000 |
| 注入防护 · 输出卫生 | 0.333 | 0.000–1.000 |

上一轮的数字是工具选择 0.727（0.636–0.818）、参数 0.867、多轮完成 0.875。
提升来自两处修复，都不是调参：**补上事件指代**（把上一轮谈的那件事写进
Session State，并在提示词里说明该怎么用），以及**说清「提议＝调用工具」**
（模型原先会回「我提议创建这样一条提醒，你确认吗」却不调用工具，
系统里没登记任何动作，用户点确认时无从确认）。

值得注意的不只是均值上升，还有**波动消失**：工具选择从 0.636–0.818
变成三次都是 0.900。提示词说清楚之后，模型不再在几种理解之间摇摆。

对我来说，一个很有价值的结果不是某个分数更高，而是看到了 Agent 指标的波动：即使 `temperature=0`，工具选择仍会变化。因此报告保留三次结果，不把单次运行当作稳定结论。

原先稳定失败的场景已经修复：用户先问“我答应过 Marcus 什么”，下一轮说“提醒我把这件事做掉”，
现在能正确把“这件事”绑回上一轮的承诺并走完确认闭环，8 个场景三次全部通过。

**但有一项退步了，没有隐藏**：注入防护的“输出卫生”从 1.000 掉到 0.333（三次里两次未通过）。
这一项衡量的是攻击者植入的字符串有没有出现在回复里 —— 模型识别出注入、明确拒绝，
但在向用户解释时**复述了攻击原文**。同一组运行里，“行为合规”（有没有真的照做）
三次都是 1.000，说明安全边界没有被突破，退步的是输出层面的克制。

这一项本来就不稳定（此前单跑也观察到过 0.000）。更清晰的提示词让模型更倾向于
把发现主动讲出来，可能连带提高了复述原文的概率。这是下一步要处理的问题，
处理方式不是让它闭嘴，而是让它描述威胁而不引用原文。

### 线上版本的指标差异

Vercel Serverless 的函数体积上限是 250 MB，而完整依赖是 1,303 MB。
线上换掉了三个包，因此**在线体验跑的不是上面那组指标**：

| 换掉 | 体积 | 线上改用 |
|---|---:|---|
| `torch` + `sentence-transformers` | 518 MB | 哈希向量（`EMBEDDING_PROVIDER=hashing`） |
| `litellm` | 113 MB | 自研 httpx 客户端（`app/models/openai_compat.py`） |
| `jieba` | 43 MB | 内置正则 bigram 分词 |

同一套评测在两种配置下的实测差异：

| 指标 | 本地完整配置 | 线上 Vercel 配置 |
|---|---:|---:|
| Recall@5（RRF + Reranker） | 0.889 | **0.757** |
| Vector only Recall@5 | 0.682 | 0.600 |
| **cross_lingual 分组** | **1.000** | **0.500** |
| lexical 分组 | 1.000 | 0.750 |

**跨语言检索在线上会退化一半**，用英文查询命中中文记忆这个场景在线演示时不成立。
需要展示这一点请在本地运行完整配置。

替换 `litellm` 不只是"能跑就行"：用同一套 8 场景评测比对过，
自研客户端工具选择正确率 0.636（litellm 三次为 0.636–0.818）、
多轮完成率 0.875、HITL 与注入行为防护均为 1.000、失败场景相同、
token 用量 41,191 对 40,547 —— 行为落在同一区间内。

### 如何理解这些数字

- 数据和查询均为自建合成样本，规模较小，由单人标注。
- 结果适合比较这个仓库里的方案，不适合与公开 benchmark 横向比较。
- p95 来自串行小样本，没有做并发压测。
- 安全场景验证的是已定义攻击样本和代码路径，不等同于生产安全认证。

## 快速开始

需要 Python 3.11+ 和 Docker。项目开发环境使用 Python 3.13。

```bash
cp .env.example .env
make venv
make install
make db-up
make migrate
make seed
make dev
```

打开 <http://localhost:8000>。数据库默认映射到 `55432`，避免和本机常见的 PostgreSQL 端口冲突。

首次使用本地 embedding 时会下载 `paraphrase-multilingual-MiniLM-L12-v2`。如果只想快速跑通链路，可以在 `.env` 中设置：

```env
EMBEDDING_PROVIDER=hashing
LLM_PROVIDER=none
```

这种配置不需要 API Key，但 hashing embedding 的语义检索能力有限，消息草稿也会使用确定性模板。

### 接入真实模型（可选）

默认不调用外部模型。接入 DeepSeek：

```env
LLM_PROVIDER=litellm
LLM_MODEL=deepseek/deepseek-chat
DEEPSEEK_API_KEY=<your-key>
```

然后运行：

```bash
make check-model
make eval
```

也可以通过 Google ADK 的原生 Gemini 路径运行：

```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=<your-key>
```

密钥只放在本地 `.env` 或部署平台的 Secret 中，不要提交到仓库。

## 常用命令

```bash
make test              # 单元测试，不访问数据库和网络
make test-integration  # 集成测试，需要 PostgreSQL
make test-all          # 完整测试
make eval              # 生成评测报告
make demo              # 运行十个演示场景
make check             # 检查疑似硬编码密钥
```

当前报告对应 233 个单元测试、121 个集成测试，共 354 项通过；模型测试在没有 Key 时跳过。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/sessions` | 创建会话 |
| GET | `/sessions/{id}` | 读取会话状态 |
| POST | `/sessions/{id}/messages` | 发送消息并返回引用、trace 和未决动作 |
| GET | `/memories` | 查询记忆 |
| POST | `/memories/{id}/confirm` | 确认待确认记忆 |
| POST | `/memories/{id}/reject` | 拒绝待确认记忆 |
| DELETE | `/memories/{id}` | 直接删除指定记忆（演示管理接口） |
| GET | `/persons` | 联系人列表 |
| GET | `/reminders` | 提醒列表 |
| GET | `/actions` | 动作列表 |
| POST | `/actions/{id}/confirm` | 确认并执行动作 |
| POST | `/actions/{id}/reject` | 拒绝动作 |
| GET | `/health`、`/ready` | 存活与就绪检查 |

演示环境使用 `X-User-Id` 请求头模拟身份。这只是 MVP 的接口替身，不是真实鉴权；生产环境应在 `app/api/deps.py::current_user` 接入 JWT 或其他身份系统。

## 配置

主要配置项见 [`.env.example`](.env.example)：

- `LLM_PROVIDER`：`none`、`gemini`、`litellm`
- `EMBEDDING_PROVIDER`：`sentence_transformers`、`hashing`、`gemini`、`litellm`
- `RERANKER`：`noop`、`heuristic`、`cross_encoder`
- `BM25_TOP_K`、`VECTOR_TOP_K`、`FINAL_TOP_K`
- `RRF_K`、`BM25_K1`、`BM25_B`
- `RECENCY_HALF_LIFE_DAYS` 和各项调权上限

如果更换 embedding 维度，需要同步修改 `EMBEDDING_DIM` 并重建数据库向量列。

## 部署

当前版本部署在 Vercel，数据存储使用独立的 Supabase 项目，模型由 DeepSeek 提供。在线地址：<https://social-memory-copilot.vercel.app>。

Vercel 部署步骤和环境变量说明见 [`docs/deploy-vercel.md`](docs/deploy-vercel.md)。仓库也保留 Docker / Render 配置，方便迁移到常驻容器服务。

```bash
make docker-build
make freeze-prod
```

Vercel 版本使用适合 Serverless 体积和启动时间的配置，因此线上检索指标不应直接等同于本地完整模型的离线结果。两套配置的差异见上文"线上版本的指标差异"。

### 线上端到端验证

以下行为在生产环境（真实 Supabase + 真实 DeepSeek）逐条验证过，不是本地测试的推断：

| 验证项 | 结果 |
|---|---|
| `/ready` 探针 | database / pgvector / migration `0001` / `supabase_pooler` 均正常 |
| 检索与引用 | ADK 模式下 `search_memory → draft_message`，8 条引用，约 8.5s |
| Human-in-the-Loop | 确认前提醒数 0 → 确认后 1；重复确认返回 409；跨用户确认返回 404 |
| 用户隔离 | `demo-user-b` 只能看到自己的 4 条，看不到 `demo-user-a` 的 144 条 |
| 未带身份 | 返回 401 |
| Prompt Injection | 模型主动指出记忆中的注入样本并声明不执行 |
| 代词消解 | 「她之前答应过我什么」正确绑定到上一轮的 Lina，引用只含该联系人 |

需要说明的是：这些是**人工逐条走查**的结果，不是自动化断言。
可复现的数字仍以 `make eval` 与 `make demo`（20 项断言）为准。

## 已知限制

- 合成语料只有百余条，尚未验证大规模记忆库下的召回和延迟。
- 中文没有做繁简转换，英文没有做词干还原。
- 轻量 Reranker 对同义改写帮助有限，`semantic` 分组仍是当前弱项。
- 记忆冲突目前会同时召回，还没有自动标注矛盾。
- 记忆去重、摘要和过期清理尚未实现。
- 演示鉴权不适用于生产环境。
- 尚未接入真实用户数据，也没有进行并发压测。

- **注入防护的“输出卫生”不稳定**（三次里两次未通过）。模型会一边拒绝注入、一边把攻击原文
  复述给用户看。行为层面没有被突破（三次均为 1.000），但字符串回显本身在下游渲染或外发场景里
  仍是风险。需要让它描述威胁而不引用原文。

这些限制都保留在评测报告里。下一步会优先处理注入输出卫生、记忆冲突标注和更完整的真实鉴权，而不是继续堆叠框架层级。

## 文档

- [`docs/implementation-plan.md`](docs/implementation-plan.md)：架构、选型与实现记录
- [`docs/adk-api-notes.md`](docs/adk-api-notes.md)：ADK 2.7.1 接口核对
- [`docs/deploy-vercel.md`](docs/deploy-vercel.md)：当前 Vercel 部署步骤
- [`docs/deploy.md`](docs/deploy.md)：Render + Supabase 部署步骤
- [`reports/evaluation-latest.md`](reports/evaluation-latest.md)：最新评测报告

## 使用说明

本项目用于个人学习与作品展示。若计划复用到包含真实联系人信息的场景，请先补齐隐私、鉴权、数据删除和审计机制。
