#!/usr/bin/env bash
# 容器启动流程：迁移 →（可选）种子数据 → 起服务
set -euo pipefail

echo "[entrypoint] Social Memory Copilot 启动中…"

if [ -z "${DATABASE_URL:-}" ]; then
  echo "[entrypoint] ❌ DATABASE_URL 未设置。" >&2
  echo "[entrypoint]    需要一个带 pgvector 的 Postgres 连接串。" >&2
  exit 1
fi

# 迁移是幂等的：已经是 head 就直接跳过
echo "[entrypoint] 执行数据库迁移…"
alembic upgrade head

# 只在库里没有 demo 数据、且显式开启时才灌种子，避免每次重启都重写
if [ "${SEED_ON_START:-false}" = "true" ]; then
  echo "[entrypoint] SEED_ON_START=true，写入合成演示数据…"
  python -m app.seed.seed || echo "[entrypoint] ⚠️ seed 失败，服务仍会启动"
fi

echo "[entrypoint] 启动 API，端口 ${PORT:-8000}"
exec uvicorn app.api.main:app \
     --host "${API_HOST:-0.0.0.0}" \
     --port "${PORT:-8000}" \
     --workers "${WEB_CONCURRENCY:-1}" \
     --timeout-keep-alive 65
