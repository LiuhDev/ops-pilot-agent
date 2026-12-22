# ---------- Stage 1: Builder (uv + Python 3.12, 充分利用层缓存) ----------
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# 1. 先拷贝锁文件安装第三方依赖（改业务代码时命中缓存，秒级构建）
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. 拷贝业务源码、知识库与脚本，安装项目本身
COPY src ./src
COPY data ./data
COPY scripts ./scripts
RUN uv sync --frozen --no-dev


# ---------- Stage 2: Runtime (精简生产镜像 + 非 root 运行) ----------
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 创建非 root 运行账号，降低容器逃逸风险
RUN groupadd --system app && useradd --system --gid app --home /app app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=builder --chown=app:app /app/src /app/src
COPY --from=builder --chown=app:app /app/data /app/data
COPY --from=builder --chown=app:app /app/scripts /app/scripts

USER app

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

# 使用 exec 形式确保 uvicorn 成为 PID 1，直接接收 SIGTERM 触发 lifespan drain() 优雅停机！
CMD ["uvicorn", "ops_pilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
