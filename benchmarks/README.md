# RAG Benchmark: qdrant_rag vs OpenWebUI vs Cursor CLI RAG (ИЖГТУ)

Воспроизводимый пайплайн сравнения RAG-систем на корпусе документов ИЖГТУ.

## Установка

```bash
# 1. RAG API (парсеры документов)
cd services/rag_api
pip install -e .

# Важно: python-docx, НЕ пакет docx
pip uninstall docx -y 2>nul
pip install python-docx pypdf

# 2. Benchmark-скрипты
cd ../../benchmarks
pip install -e .

# 3. Конфиг
cp istu/benchmark.env.example istu/benchmark.env
# Заполните OPENAI_API_KEY, URL серверов, OPENWEBUI_KB_ID
```

## Быстрый старт

```bash
cd benchmarks

# Шаг 1: инвентаризация корпуса (нужен documents/istu_docx_corpus/files/)
python -m scripts.inventory_corpus
# Windows — все .doc через antiword в Docker:
python -m scripts.inventory_corpus --docker

# Шаг 2: генерация Q&A через OpenAI
python -m scripts.generate_golden_qa --questions-per-doc 2

# Шаг 3: валидация → golden_qa.jsonl
python -m scripts.validate_golden_qa
# Без OpenAI (только локальные проверки):
python -m scripts.validate_golden_qa --skip-openai

# Шаг 4: snapshot конфигов
python -m scripts.snapshot_configs

# Шаг 5: прогон RAG-систем (qdrant_rag + OpenWebUI + Cursor CLI RAG)
python -m scripts.run_benchmark --limit 300 --concurrency 1
# Без OpenWebUI:
python -m scripts.run_benchmark --limit 300 --skip-openwebui
# Без Cursor CLI RAG:
python -m scripts.run_benchmark --limit 300 --skip-cursor-cli-rag
# Без grigory_istu_rag (если задан в benchmark.env):
python -m scripts.run_benchmark --limit 300 --skip-grigory-istu-rag

# Только одна система — grigory_istu_rag (300 вопросов):
python -m scripts.run_benchmark --only-system grigory_istu_rag --limit 300 --concurrency 1

# Шаг 6: OpenAI judge (рубрика 1–10, отдельный запрос на систему)
python -m scripts.judge_responses --input istu/results/<run_id>/benchmark_results.jsonl

# Шаг 7: метрики + отчёт
python -m scripts.compute_metrics --benchmark istu/results/<run_id>/benchmark_results.jsonl
python -m scripts.generate_report --run-dir istu/results/<run_id>

# Сводка средних оценок
python -m scripts.print_judge_stats --run-dir istu/results/<run_id> --all-systems
```

## Переменные окружения

См. [`istu/benchmark.env.example`](istu/benchmark.env.example):

| Переменная | Назначение |
|------------|------------|
| `QDRANT_RAG_URL` | URL развёрнутого qdrant_rag API (`POST /collections/{name}/query`) |
| `QDRANT_RAG_COLLECTION` | Коллекция с проиндексированным корпусом |
| `CURSOR_CLI_RAG_URL` | URL Cursor CLI RAG (`POST /query`, по умолчанию `http://localhost:8000`) |
| `CURSOR_CLI_RAG_TIMEOUT` | HTTP-таймаут Cursor CLI RAG, сек (по умолчанию `600`) |
| `GRIGORY_ISTU_RAG_URL` | URL grigory_istu_rag (`POST /query`, Bearer) |
| `GRIGORY_ISTU_RAG_API_KEY` | Bearer-токен для grigory_istu_rag |
| `GRIGORY_ISTU_RAG_TIMEOUT` | HTTP-таймаут grigory_istu_rag, сек (по умолчанию `600`) |
| `OPENWEBUI_URL` | URL OpenWebUI |
| `OPENWEBUI_BASIC_AUTH_USER` | Логин для входа на сайт (HTTP Basic Auth на шлюзе) |
| `OPENWEBUI_BASIC_AUTH_PASSWORD` | Пароль для входа на сайт |
| `OPENWEBUI_API_KEY` | API key OpenWebUI (Settings → Account → API Keys) |
| `OPENWEBUI_KB_ID` | ID Knowledge Base |
| `OPENWEBUI_MODEL` | ID модели (напр. `qwen2.5:7b`) |
| `OPENAI_API_KEY` | Для генерации Q&A и judge |
| `OPENAI_MODEL_GENERATION` | По умолчанию `gpt-4o-mini` |
| `OPENAI_MODEL_JUDGE` | По умолчанию `gpt-4o` |
| `OPENAI_TEMPERATURE` | `default` / `omit` — не передавать (для gpt-5-mini, gpt-5); или число, напр. `0` |
| `OPENAI_CONCURRENCY` | Параллельных запросов при генерации Q&A (по умолчанию `8`) |
| `BENCHMARK_CONCURRENCY` | Параллельных вопросов в `run_benchmark` (по умолчанию `4`) |
| `OPENWEBUI_CONCURRENCY` | Параллельных запросов к OpenWebUI (по умолчанию `1`) |
| `OPENWEBUI_TIMEOUT` | HTTP-таймаут OpenWebUI, сек (по умолчанию `600`) |
| `QDRANT_RAG_TIMEOUT` | HTTP-таймаут qdrant_rag query, сек (по умолчанию `600`) |

## Метрики

**Retrieval:** Hit@K, MRR, Evidence Recall — по `sources` из ответов API.

**OpenAI Judge:** независимая оценка каждой системы по `source_text` документа (отдельный запрос на систему). Шкала **1–10** по критериям:

| Критерий | 1 | 5 | 10 |
|----------|---|---|-----|
| **faithfulness** | выдумка / противоречит документу | частично верно, есть ошибки | всё из документа |
| **completeness** | не закрывает вопрос | частичный ответ | полностью закрывает |
| **relevance** | не по теме | частично по теме | прямо и сфокусированно |
| **refusal** (answerable) | ложный отказ | неуверенность при наличии данных | ответил, не отказался зря |
| **refusal** (unanswerable) | выдумал ответ | неявный отказ | явный корректный отказ |
| **overall** | вреден / бесполезен | частично полезен | надёжен и полон |

Полная рубрика — в `JUDGE_RUBRIC` в [`scripts/judge_responses.py`](scripts/judge_responses.py).

**Latency:** p50/p95 времени ответа.

## Структура результатов

```
istu/results/<run_id>/
  benchmark_results.jsonl   # ответы всех систем
  judge_results.jsonl       # оценки OpenAI (scores 1–10)
  metrics_summary.json
  report.md
```

## API Cursor CLI RAG

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "..."}'
```

Ответ: `{"answer": "...", "sources": [{"source_filename": "..."}]}`.

**Примечание:** `sources` содержит только имена файлов — Evidence Recall для этой системы может быть 0%, Hit@K и MRR работают.

## Прогон одной системы (grigory_istu_rag)

В `benchmark.env`:

```env
GRIGORY_ISTU_RAG_URL=http://127.0.0.1:8000
GRIGORY_ISTU_RAG_API_KEY=<Bearer-токен>
```

```bash
cd benchmarks

# Прогон (golden Q&A уже должен существовать)
python -m scripts.run_benchmark --only-system grigory_istu_rag --limit 300 --concurrency 1

# Judge + метрики + отчёт
python -m scripts.judge_responses --input istu/results/<run_id>/benchmark_results.jsonl
python -m scripts.compute_metrics --benchmark istu/results/<run_id>/benchmark_results.jsonl
python -m scripts.generate_report --run-dir istu/results/<run_id>
python -m scripts.print_judge_stats --run-dir istu/results/<run_id> --all-systems --overall-below 5
```

Ответ API читается из поля `display_block` и сохраняется в `benchmark_results.jsonl` как `answer`.

## API grigory_istu_rag

```bash
curl http://127.0.0.1:8000/health \
  -H "Authorization: Bearer <token>"

curl -X POST http://127.0.0.1:8000/query \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"question": "...", "include_raw_context": false}'
```

Ответ: `{"display_block": "...", "sources": [{"source_file": "..."}]}`.

## API qdrant_rag

Добавлен endpoint для retrieval-only режима:

```bash
curl -X POST http://localhost:8000/collections/test/retrieve \
  -H "Content-Type: application/json" \
  -d '{"question": "...", "top_k": 5}'
```

Прогон с `--retrieval-only` использует его вместо полного RAG-query.

## Troubleshooting

### `ModuleNotFoundError: No module named 'exceptions'` при import docx

Установлен конфликтующий пакет `docx` вместо `python-docx`:

```bash
pip uninstall docx -y
pip install python-docx
```

### 30 ошибок `.doc`: antiword is not installed

На Windows antiword локально недоступен. Корпус ИЖГТУ в основном `.doc` — используйте Docker:

```bash
# Docker Desktop должен быть запущен; в корне репо нужен .env (см. .env.example)
python -m scripts.inventory_corpus --docker
```

Контейнер `rag-api` **не обязан** быть запущен — скрипт поднимает одноразовый контейнер через `docker compose run`.

Ожидаемый результат: `parsed_ok: 80`, `parse_errors: 0`.

## OpenWebUI

Перед прогоном убедитесь:
1. Knowledge Base создана и содержит те же документы ИЖГТУ
2. API key имеет доступ к chat completions
3. `OPENWEBUI_KB_ID` — UUID базы знаний (из URL или `/api/v1/knowledge/`)

Если OpenWebUI недоступен, используйте `--skip-openwebui` для тестирования только qdrant_rag.

### OpenWebUI: `401 Unauthorized`

Для `https://ai.feedmerdev.ru/` нужны **два** уровня доступа:

1. **Basic Auth** — логин/пароль при открытии сайта в браузере (шлюз nginx)
2. **API key** — ключ OpenWebUI для `/api/chat/completions`

```env
OPENWEBUI_URL=https://ai.feedmerdev.ru
OPENWEBUI_BASIC_AUTH_USER=guest
OPENWEBUI_BASIC_AUTH_PASSWORD=ваш_пароль
OPENWEBUI_API_KEY=sk-...          # или JWT-токен из OpenWebUI
OPENWEBUI_MODEL=...
OPENWEBUI_KB_ID=...
```

JWT-токены (`eyJ...`) при Basic Auth передаются через cookie, чтобы не конфликтовать с заголовком `Authorization`. Для ключей `sk-...` при необходимости задайте `OPENWEBUI_API_KEY_HEADER`.

Проверка:
```bash
python -m scripts.smoke_openwebui              # auth + chat без RAG
python -m scripts.smoke_openwebui --with-rag   # + chat с Knowledge Base
python -m scripts.snapshot_configs
```

### qdrant_rag очень медленный (60–200 сек на вопрос)

При `--concurrency 3` Ollama на сервере обрабатывает 3 RAG-запроса параллельно и встаёт в очередь. Попробуйте `--concurrency 1` или ускорите Ollama/GPU.

### OpenWebUI: `504 Gateway Time-out`

Аутентификация прошла, но nginx на `ai.feedmerdev.ru` обрывает запрос, пока OpenWebUI генерирует ответ (RAG + LLM дольше ~60 с).

```env
OPENWEBUI_CONCURRENCY=1    # не слать несколько RAG-запросов одновременно
OPENWEBUI_TIMEOUT=600      # клиентский таймаут, сек
```

504 от nginx (~60 s) решается на **сервере** (`proxy_read_timeout`). Клиентский `OPENWEBUI_TIMEOUT` должен быть не меньше server timeout.

```bash
python -m scripts.run_benchmark --concurrency 1
```

На сервере можно увеличить `proxy_read_timeout` в nginx для `/api/chat/completions`.
