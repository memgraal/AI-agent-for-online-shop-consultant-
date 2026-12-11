FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/app/.cache/fastembed/huggingface \
    FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --system app \
    && useradd --system --gid app --create-home app \
    && mkdir -p /app/logs /home/app/.cache/fastembed \
    && chown -R app:app /app/logs /home/app/.cache

COPY pyproject.toml requirements.txt ./
COPY app ./app
COPY alembic.ini ./
COPY migrations ./migrations

RUN python -m pip install --no-cache-dir -c requirements.txt .

ENV TIKTOKEN_CACHE_DIR=/usr/local/share/tiktoken
RUN python -c "import tiktoken; tuple(tiktoken.get_encoding(name) for name in tiktoken.list_encoding_names())"

USER app
EXPOSE 8000

CMD ["python", "-m", "app.server"]
