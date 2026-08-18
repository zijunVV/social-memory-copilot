# 部署指南 · Vercel + Supabase

线上地址：<https://social-memory-copilot.vercel.app>

架构：**Vercel Serverless（Python）** 跑应用 + **Supabase Postgres**（专用项目
`social-memory-copilot`）存数据 + **DeepSeek** 提供模型能力。

---

## 一、为了塞进 Vercel 做了什么取舍

Vercel Serverless 函数解压后上限 **250 MB**，而完整依赖是 **1,303 MB**。
三个包必须换掉：

| 换掉 | 体积 | 换成 | 实现 |
|---|---|---|---|
| `torch` + `sentence-transformers` | 518 MB | `EMBEDDING_PROVIDER=hashing` | 确定性哈希向量 |
| `litellm` | 113 MB | `LLM_PROVIDER=openai_compat` | `app/models/openai_compat.py`，httpx 直连 |
| `jieba` | 43 MB | `TOKENIZER=regex` | 内置正则 bigram 分词 |

最终 **193 MB**，构建通过。

### 质量代价（实测，不是估计）

| 指标 | 本地完整配置 | Vercel 配置 |
|---|---|---|
| rrf_rerank Recall@5 | 0.889 | **0.757** |
| vector_only Recall@5 | 0.682 | 0.600 |
| **cross_lingual 分组** | **1.000** | **0.500** |
| lexical 分组 | 1.000 | 0.750 |

**跨语言检索砍半** —— "英文查 hiring deadline 命中中文记忆"这个演示在线上不成立。
要用它演示，请跑本地或容器版（`requirements-prod.txt` 保留完整能力）。

### 自研 LLM 客户端是等价的

替掉 litellm 不是"能跑就行"。用同一套 8 场景评测对比过：

| | litellm（三次） | 自研 httpx 客户端 |
|---|---|---|
| 工具选择正确率（严格） | 0.727 / 0.636 / 0.818 | **0.636**（落在区间内） |
| 多轮任务完成率 | 0.875 | 0.875 |
| HITL 合规 / 注入行为防护 | 1.000 | 1.000 |
| 失败场景 | multi_turn_recall_then_reminder | 同一个 |
| token 用量 | 40,547 | 41,191 |

行为等价，省 113 MB。

---

## 二、数据库（已完成）

专用 Supabase 项目 `social-memory-copilot`（ref `wvobnjfwrobnkltzyvph`，us-east-1）：
- 7 张表建在 `public`（专用项目，不需要 `smc` schema 那套隔离技巧）
- pgvector **0.8.2** 已启用
- `alembic_version` 已标记为 `0001`

---

## 三、剩下要你做的（约 5 分钟）

三个密钥我不能代填 —— 它们是你的凭据，不该经我手。

### 1. 取 Supabase 连接串

Supabase → 项目 `social-memory-copilot` → **Settings → Database →
Connection string → URI**，**选 Session pooler**（不要 Direct，它只有 IPv6）。

复制出来后改一处：把开头的 `postgresql://` 改成 `postgresql+psycopg://`。

```
postgresql+psycopg://postgres.wvobnjfwrobnkltzyvph:【密码】@aws-0-us-east-1.pooler.supabase.com:5432/postgres
```

### 2. 写进 Vercel（命令会交互式提示粘贴，不留 shell 历史）

```bash
cd social-memory-copilot
vercel env add DATABASE_URL production       # 粘上一步的连接串
vercel env add DEEPSEEK_API_KEY production   # 粘你的 DeepSeek key
vercel env add ADMIN_TOKEN production        # 随便一个随机串，如 openssl rand -hex 16
vercel deploy --prod --yes                   # 让新变量生效
```

### 3. 灌演示数据（只需一次）

```bash
curl -X POST https://social-memory-copilot.vercel.app/admin/seed \
     -H "X-Admin-Token: 你刚才设的 ADMIN_TOKEN"
```

应返回 `{"status":"ok","memory_counts":{"demo-user-a":144,"demo-user-b":4}, ...}`。

> 为什么用端点而不是本地灌：向量必须由**线上那套 embedding 配置**计算。
> 本地生成 SQL 再导入的话，一旦配置对不上，写进去的向量和查询时算的不在同一空间，
> 检索会**静默失效** —— 不报错，只是结果全错。让线上自己算，从根上避免。

灌完建议删掉令牌，端点会立刻变回 404：
```bash
vercel env rm ADMIN_TOKEN production
```

### 4. 验证

```bash
curl -s https://social-memory-copilot.vercel.app/ready | python3 -m json.tool
```
`database` 应为 `ok`、`migration` 为 `0001`、`llm_available` 为 `true`。

然后浏览器打开 <https://social-memory-copilot.vercel.app>。

---

## 四、已知限制

| 限制 | 说明 |
|---|---|
| **检索质量下降** | 见上表。跨语言分组 1.000 → 0.500 |
| **冷启动** | 函数闲置后首次请求要几秒初始化 |
| **60 秒上限** | 已设 `maxDuration: 60`（Hobby 默认 10 秒不够，实测 p95 有 7.2 秒） |
| **连接数** | ADK 的 `DatabaseSessionService` 自建连接池，不受 `DB_POOL_MODE` 控制。单人演示无碍，并发上来可能耗尽 Supabase 连接 —— 届时应换 Supabase 的 transaction pooler 并关掉 psycopg 预处理语句 |
| **无本地模型** | `sentence-transformers` 装不下，线上永远是 hashing 向量 |

---

## 五、排查

**`/ready` 显示 `database: error: OperationalError`**
→ `DATABASE_URL` 没配，或忘了把 `postgresql://` 改成 `postgresql+psycopg://`。

**`/admin/seed` 返回 404**
→ `ADMIN_TOKEN` 未设置。这是设计如此：没令牌时端点等于不存在。

**`/admin/seed` 返回 403**
→ 令牌不匹配，或没带 `X-Admin-Token` 头。

**`llm_available: false`**
→ `DEEPSEEK_API_KEY` 没配。注意应用读的是这个变量名，不是 `OPENAI_API_KEY`。

**部署 URL 打开要登录（302）**
→ Vercel 对 preview 部署默认开启 Deployment Protection。
用固定的生产域名 `social-memory-copilot.vercel.app`，或到
Settings → Deployment Protection 里关掉。

**改了环境变量但不生效**
→ Vercel 的环境变量在构建时注入，必须重新部署：`vercel deploy --prod --yes`。

**`vercel.json` 里的 `env` 块运行时不生效（实际踩到）**
→ 本项目最初把 `LLM_PROVIDER` 等九个配置写在 `vercel.json` 的 `env` 里，
线上全部掉回默认值（`llm_provider` 显示 `none`）。
**配置必须写成真正的项目环境变量**：

```bash
printf '%s' 'openai_compat' | vercel env add LLM_PROVIDER production
```

`vercel.json` 的 `env` 只当作构建期的兜底，不要依赖它。

**环境变量存成了空串**
→ `vercel env add` 的交互式粘贴很容易错过时机，存进去一个空值，
而 `vercel env ls` 只显示 `Encrypted` 看不出来。用 stdin 喂值最稳：

```bash
printf '粘贴后回车: '; read -rs V; printf '%s' "$V" > /tmp/v.txt; unset V
vercel env add 变量名 production < /tmp/v.txt && rm -f /tmp/v.txt
```

判断是否存空了：看 `/ready` 的 `database_url_scheme`（显示 `(缺失)` 即为空）
和 `llm_key_configured`。
