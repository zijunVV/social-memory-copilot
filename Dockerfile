# ---------------------------------------------------------------------------
# Social Memory Copilot 生产镜像
#
# 体积上的三个关键决定（第一版镜像 4.18GB，优化后约 2GB）：
#
# 1. **torch 装 CPU-only 版**。默认 CUDA 轮子有 2GB+，这里不需要 GPU。
# 2. **先建用户、再装东西**。第一版在最后写了 `chown -R smc /opt/hf`，
#    结果 458MB 的模型缓存被完整复制进一个新层 —— 白白多出 458MB。
#    改成提前建用户、用 --chown 或直接以该用户身份写入，避免整目录重写。
# 3. **删掉 torch 的 test/ 和 include/**（约 150MB）。运行期用不到。
#    注意 **torch/bin 不能删** —— 里面的 torch_shm_manager 是运行期依赖，
#    删了会在 import 时直接抛 RuntimeError（构建时踩过这个坑）。
#
# embedding 模型在构建期烘进镜像：不烘的话每个新容器首次请求要下载 470MB
# 并加载（实测约 16 秒），冷启动没法演示；运行期强制 HF 离线，
# 避免网络抖动时卡在 HEAD 重试上（本机实测遇到过，会挂几分钟）。
# ---------------------------------------------------------------------------
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    SENTENCE_TRANSFORMERS_HOME=/opt/hf

# libpq 供 psycopg；curl 供 HEALTHCHECK
RUN apt-get update && apt-get install -y --no-install-recommends libpq5 curl \
 && rm -rf /var/lib/apt/lists/*

# 先建用户和目录，后面所有大文件都直接以正确属主写入，杜绝 chown -R 复制整层
RUN useradd -m -u 10001 smc && mkdir -p /app /opt/hf && chown smc:smc /app /opt/hf
WORKDIR /app

COPY --chown=smc:smc requirements-prod.txt .

# CPU-only torch 单独装，避免被依赖解析拉成 CUDA 版；装完立刻裁掉运行期无用的部分
RUN pip install --no-cache-dir "torch==2.13.0" --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-prod.txt \
 && rm -rf /usr/local/lib/python3.13/site-packages/torch/test \
           /usr/local/lib/python3.13/site-packages/torch/include \
 && find /usr/local/lib/python3.13/site-packages -name "__pycache__" -type d -prune -exec rm -rf {} + \
 && find /usr/local/lib/python3.13/site-packages -name "*.pyc" -delete

USER smc

# 以 smc 身份烘模型，写进已属于它的 /opt/hf —— 不需要事后 chown
ARG EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
m = SentenceTransformer('${EMBEDDING_MODEL}'); \
print('baked dim =', m.get_sentence_embedding_dimension())"

COPY --chown=smc:smc app ./app
COPY --chown=smc:smc alembic ./alembic
COPY --chown=smc:smc alembic.ini docker-entrypoint.sh ./

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    EMBEDDING_PROVIDER=sentence_transformers \
    LOG_FORMAT=json \
    API_HOST=0.0.0.0 \
    PORT=8000

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1

ENTRYPOINT ["./docker-entrypoint.sh"]
