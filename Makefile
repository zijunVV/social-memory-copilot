PY := .venv/bin/python
PIP := .venv/bin/pip
UVICORN := .venv/bin/uvicorn

.PHONY: help venv install db-up db-down migrate downgrade seed dev test test-unit test-integration test-model eval fmt clean check check-model list-models demo freeze-prod docker-build docker-run

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "\033[36m%-18s\033[0m %s\n",$$1,$$2}'

venv: ## 创建 venv（需要 python3.13/3.11+）
	python3 -m venv .venv || python3.13 -m venv .venv

install: ## 安装依赖
	$(PIP) install -U pip
	$(PIP) install -e ".[dev]"

db-up: ## 启动 Postgres+pgvector
	docker compose up -d
	@echo "等待数据库就绪..."
	@until docker compose exec -T db pg_isready -U $${POSTGRES_USER:-smc} >/dev/null 2>&1; do sleep 1; done
	@echo "数据库就绪"

db-down: ## 停止数据库（保留数据卷）
	docker compose down

db-reset: ## 停止并删除数据卷（清空所有数据）
	docker compose down -v

migrate: ## 执行数据库迁移
	.venv/bin/alembic upgrade head

downgrade: ## 回滚一版
	.venv/bin/alembic downgrade -1

seed: ## 写入合成演示数据（可重复执行，先清空 demo 用户）
	$(PY) -m app.seed.seed

dev: ## 启动 API + 演示 UI (http://localhost:8000)
	$(UVICORN) app.api.main:app --host $${API_HOST:-0.0.0.0} --port $${API_PORT:-8000} --reload

test: test-unit ## 默认=单元测试（不碰数据库、不碰模型 API）

test-unit: ## 单元测试：纯逻辑，无外部依赖
	$(PY) -m pytest tests/unit -q

test-integration: ## 集成测试：需要 make db-up && make migrate
	$(PY) -m pytest tests/integration -q -m integration

test-model: ## 模型测试：仅在配置了真实 API Key 时运行
	$(PY) -m pytest tests/model -q -m model

test-all: ## 全部测试
	$(PY) -m pytest tests -q

freeze-prod: ## 从当前 venv 重新生成 requirements-prod.txt（不要手写版本号）
	$(PY) -c "from importlib.metadata import version; \
	pkgs=[('google-adk[db]','google-adk'),('fastapi','fastapi'),('uvicorn[standard]','uvicorn'),\
	('pydantic','pydantic'),('pydantic-settings','pydantic-settings'),('SQLAlchemy','SQLAlchemy'),\
	('alembic','alembic'),('psycopg[binary]','psycopg'),('pgvector','pgvector'),('greenlet','greenlet'),\
	('structlog','structlog'),('jieba','jieba'),('python-dotenv','python-dotenv'),('httpx','httpx'),\
	('litellm','litellm'),('sentence-transformers','sentence-transformers')]; \
	print('# 生产镜像依赖。版本取自本地已验证可用的 venv。重新生成：make freeze-prod'); \
	[print(f'{s}=={version(d)}') for s,d in pkgs]" > requirements-prod.txt
	@echo "已更新 requirements-prod.txt"

docker-build: ## 本地构建生产镜像
	docker build -t smc:local .

docker-run: ## 本地跑生产镜像（需要 DATABASE_URL）
	docker run --rm -p 8000:8000 --env-file .env -e DATABASE_URL="$${DATABASE_URL}" smc:local

check-model: ## 模型连通性预检（最小 token 消耗，先跑这个再跑 eval）
	$(PY) -m scripts.check_model

list-models: ## 列出当前 API Key 可用的模型
	$(PY) -m scripts.list_models

eval: ## 离线评测，产出 reports/evaluation-latest.{json,md}
	$(PY) -m app.evaluation.run_eval

demo: ## 跑十个演示场景
	$(PY) -m scripts.demo

check: ## 密钥泄漏自查
	@bash scripts/check_secrets.sh

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
