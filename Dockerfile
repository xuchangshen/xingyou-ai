FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# 用国内镜像安装 uv（构建工具，不进入运行依赖）
RUN pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple uv

# 先只拷贝依赖清单，利用镜像层缓存；代码改动不必重装依赖
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY *.py ./

EXPOSE 8001

CMD ["/app/.venv/bin/uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
