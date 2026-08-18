# 部署指南 · Render + Supabase

> 目标：把 Social Memory Copilot 跑成一个你能用浏览器打开的地址。
>
> 架构：**Render（Docker 容器）** 跑应用 + **Supabase Postgres（`smc` schema）** 存数据
> + **DeepSeek** 提供模型能力。

---

## 为什么不是 Vercel（实测记录）

原本想上 Vercel，实测有三个硬冲突，前两个可解、第三个有质量代价：

| 冲突 | 实测数据 | 结论 |
|---|---|---|
| 依赖体积 | 全部依赖 **1,303 MB**，其中 torch 一个就 518 MB；Vercel Serverless 上限 250 MB | 必须砍掉 torch 和 litellm，才能压到 217 MB |
| 换掉本地 embedding 的代价 | Recall@5 **0.889 → 0.732**；跨语言分组 **1.000 → 0.500** | 最能打的"英文查询命中中文记忆"演示会失效 |
| 执行时长 | 端到端 p95 **7.2 秒**；Vercel Hobby 函数上限 10 秒 | 余量太小，DeepSeek 一抖动就 504 |

容器平台没有这些限制：**零代码改动、保留本地 embedding 模型、保留全部指标**。
所以选了 Render。

---

## 一、数据库（已完成）

已在你现有的 Supabase 项目 `bridge-the-gap-v2`（`awhszdlduqlsgyfmclod`）里建好：

- 新建独立 schema **`smc`**，7 张业务表全在里面
- 启用 `pgvector 0.8.0`（装在 Supabase 约定的 `extensions` schema）
- `public` schema 的 14 张原有表**一张没动**

### 隔离方式：search_path，而不是改代码

连接串里加 `?options=-csearch_path%3Dsmc%2Cextensions%2Cpublic`，
于是**我们的表**和 **ADK 自建的 session 表**都会落在 `smc` 里。
好处是应用代码一行不用改，本地开发（public schema）和线上（smc schema）跑的是同一份代码。

已在本地用一个独立数据库验证过：7 张业务表 + ADK 的 `sessions/events/app_states`
全部正确落在指定 schema，`public` 保持为空。

---

## 二、取数据库连接串

1. 打开 Supabase → 项目 `bridge-the-gap-v2` → **Project Settings → Database**
2. 找 **Connection string → URI**，**选 Session pooler**（不要选 Direct connection）
   - 原因：Direct connection 只有 IPv6，Render 免费层不保证 IPv6 出网；
     Session pooler 提供 IPv4，且支持 SQLAlchemy 需要的预处理语句
3. 复制出来的形如：

```
postgresql://postgres.awhszdlduqlsgyfmclod:【你的密码】@aws-0-us-west-2.pooler.supabase.com:5432/postgres
```

4. **改两处**后才能用：

```
postgresql+psycopg://postgres.awhszdlduqlsgyfmclod:【你的密码】@aws-0-us-west-2.pooler.supabase.com:5432/postgres?options=-csearch_path%3Dsmc%2Cextensions%2Cpublic
        ^^^^^^^^ 加 +psycopg                                                                                        ^^^^ 加 search_path
```

> ⚠️ 这串里含数据库密码。**只填进 Render 的环境变量面板**，不要提交进仓库、
> 不要贴进聊天窗口。仓库里的 `.env` 已被 `.gitignore` 忽略。

---

## 三、在 Render 部署

仓库已包含 `render.yaml`（Blueprint），密钥项都标了 `sync: false`，不会进版本库。

1. 打开 <https://dashboard.render.com> → **New → Blueprint**
2. 连接 GitHub 仓库 `zijunVV/social-memory-copilot`
3. Render 读到 `render.yaml` 后会让你填三个变量：

| 变量 | 值 |
|---|---|
| `DATABASE_URL` | 上一步改好的连接串 |
| `DEEPSEEK_API_KEY` | 你的 DeepSeek key |
| `USER_ID_HASH_SALT` | 留空，Render 会自动生成 |

4. **首次部署**：把 `SEED_ON_START` 改成 `true`，让容器启动时灌入 144 条演示数据
5. 部署成功后，**改回 `false`** 再手动 Redeploy 一次，否则每次重启都会重灌

构建约 5–10 分钟（要装 torch 并把 embedding 模型烘进镜像）。

---

## 四、验证

```bash
BASE=https://你的服务名.onrender.com

curl -s $BASE/health
curl -s $BASE/ready | python3 -m json.tool     # 应显示 database ok / pgvector ok / migration 0001
```

然后浏览器打开 `$BASE`，用左上角默认用户 `demo-user-a` 直接点示例问题。

---

## 五、免费层的已知限制

| 限制 | 影响 | 说明 |
|---|---|---|
| **休眠** | 15 分钟无请求后休眠，冷启动 **30–60 秒** | 面试演示前先自己点开一次预热 |
| **内存 512 MB** | embedding 模型常驻约 500 MB | 已设 `WEB_CONCURRENCY=1`；再多 worker 会 OOM |
| **跨区延迟** | Render 新加坡 ↔ Supabase us-west-2 | 每次数据库往返多约 150–200 ms |
| **DeepSeek 延迟** | 端到端 p50 约 3.5–4.4 秒 | 这是模型本身的耗时，不是部署问题 |

如果嫌冷启动难受，把 `plan: free` 改成 `starter`（约 $7/月）就不休眠。

---

## 六、成本

| 项 | 费用 |
|---|---|
| Render free | $0（会休眠） |
| Supabase | $0（用你已有项目，未新建） |
| DeepSeek | 按量，一次完整对话约 ¥0.01–0.02 |

---

## 七、排查

**`/ready` 显示 `migration: not_migrated`**
→ 连接串少了 `?options=-csearch_path%3Dsmc...`，应用连上了但看的是 `public` schema。

**启动日志报 `DATABASE_URL 未设置`**
→ Render 环境变量没填，或填在了错误的 service 上。

**首次请求超时**
→ 免费层冷启动。等 60 秒再试；`/health` 通了说明已就绪。

**`AuthenticationError: missing DEEPSEEK_API_KEY`**
→ 环境变量没生效。注意应用是从 `DEEPSEEK_API_KEY` 读，不是 `LITELLM_API_KEY`。

**日志里出现 `embedder_fallback`**
→ 本地模型加载失败，已降级到 hashing（检索质量会掉）。检查镜像构建日志里
"baked dim = 384" 那一行是否出现过。
