# RAG Benchmark: qdrant_rag vs OpenWebUI (ИЖГТУ)

Воспроизводимый пайплайн сравнения двух RAG-систем на корпусе документов ИЖГТУ.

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

# Шаг 5: прогон обоих RAG-систем (параллельно, см. BENCHMARK_CONCURRENCY)
python -m scripts.run_benchmark
# Только qdrant_rag:
python -m scripts.run_benchmark --skip-openwebui
# Больше параллелизма (осторожно с Ollama/OpenWebUI):
python -m scripts.run_benchmark --concurrency 8

# Шаг 6: OpenAI judge (pairwise по документу)
python -m scripts.judge_responses --input istu/results/<run_id>/benchmark_results.jsonl

# Шаг 7: метрики + отчёт
python -m scripts.compute_metrics --benchmark istu/results/<run_id>/benchmark_results.jsonl
python -m scripts.generate_report --run-dir istu/results/<run_id>
```

## Переменные окружения

См. [`istu/benchmark.env.example`](istu/benchmark.env.example):

| Переменная | Назначение |
|------------|------------|
| `QDRANT_RAG_URL` | URL развёрнутого qdrant_rag API |
| `QDRANT_RAG_COLLECTION` | Коллекция с проиндексированным корпусом |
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

**OpenAI Judge:** pairwise-сравнение ответов qdrant_rag и OpenWebUI по `source_text` документа:
- win-rate (qdrant_rag / openwebui / tie / both_wrong)
- faithfulness и completeness (1–5)
- position swap в 50% случаев (защита от bias)

**Latency:** p50/p95 времени ответа.

## Структура результатов

```
istu/results/<run_id>/
  benchmark_results.jsonl   # ответы обеих систем
  judge_results.jsonl       # вердикты OpenAI
  metrics_summary.json
  report.md
```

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
