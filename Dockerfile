# syntax=docker/dockerfile:1
# Зависимости кешируются отдельно от кода (слой пересобирается только при смене pyproject.toml).
# Кеш pip между сборками — через BuildKit (включён по умолчанию в Docker Desktop).

FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends antiword \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip

COPY services/rag_api/pyproject.toml .

# Минимальный пакет, чтобы pip установил зависимости без исходников приложения
RUN mkdir -p app && touch app/__init__.py

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -e .

# Только этот слой пересобирается при правках Python-кода
COPY services/rag_api/app ./app

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
