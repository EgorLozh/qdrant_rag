# qdrant_rag

RAG на **FastAPI + Qdrant + LlamaIndex** (`docker compose` в корне репозитория). Эмбеддинги и LLM — **внешние** сервисы, не входят в этот репозиторий:

| Сервис | Назначение | По умолчанию |
|--------|------------|--------------|
| Local Embedding Service | TEI + `BAAI/bge-m3`, 1024 dim | `http://<host>:8080` |
| Ollama | генерация ответов | `http://<host>:11434` |

## Архитектура

Две машины:

```
[Машина A — этот репозиторий, Docker]
  Client → rag-api + Qdrant
              ↓ HTTP
[Машина B — вне Docker]
  Embedding Service :8080  (/health, /embed, /embed/batch)
  Ollama              :11434
```

`host.docker.internal` — **не** подходит, если embedding/Ollama на **другом** ПК. В `.env` укажите **IP машины B**, например `http://192.168.1.50:8080`.

Слои `rag_api`: `api/` → `core/` → `infra/` (Qdrant admin, HTTP-клиенты, парсеры, LlamaIndex).

## Быстрый старт

### 1. Внешние сервисы

**Эмбеддинги** — ваш Local Embedding Service:

```bash
curl http://<EMBEDDING_HOST>:8080/health
# готово только при "status":"ok"

curl -X POST http://<EMBEDDING_HOST>:8080/embed/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["первый", "второй"]}'
```

**Ollama** — на вашем сервере, модель должна быть скачана (`ollama pull qwen2.5:7b` или та, что в `OLLAMA_MODEL`):

```bash
curl http://<OLLAMA_HOST>:11434/api/tags
```

### 2. API-сервер (rag-api + Qdrant)

Скопируйте `.env.example` в `.env` в корне репозитория и укажите хосты:

```env
EMBEDDING_BASE_URL=http://<EMBEDDING_HOST>:8080
OLLAMA_BASE_URL=http://<OLLAMA_HOST>:11434
OLLAMA_MODEL=qwen2.5:7b
```

```bash
cp .env.example .env
# В .env — IP/DNS машины B (embedding + Ollama), не localhost
docker compose up -d --build
```

**Сеть:** с машины A контейнер `rag-api` должен достучаться до `EMBEDDING_BASE_URL` и `OLLAMA_BASE_URL`. На машине B сервисы должны слушать `0.0.0.0`, порты **8080** и **11434** открыты в firewall для A.

Проверка **из контейнера** (подставится URL из вашего `.env`):

```bash
docker compose exec rag-api python -c "import os,httpx; u=os.environ['EMBEDDING_BASE_URL']; r=httpx.get(f'{u}/health',timeout=5); print(r.status_code,r.text)"
```

С хоста Windows (вне Docker) для сравнения:

```powershell
curl http://192.168.1.50:8080/health
```

### 3. Smoke test

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/collections \
  -H "Content-Type: application/json" \
  -d '{"name": "lecture1"}'

curl -X POST http://localhost:8000/collections/lecture1/documents \
  -F "file=@./sample.pdf"

curl http://localhost:8000/jobs/<job_id>

curl -X POST http://localhost:8000/collections/lecture1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "О чём этот документ?", "top_k": 5}'
```

Документация API: http://localhost:8000/docs

### Индексация: почему коллекция пустая?

Ответ `202` с `"status": "pending"` — это **момент постановки в очередь**. Индексация идёт в фоне.

1. Проверьте итог задачи:
   ```bash
   curl http://localhost:8000/jobs/<job_id>
   ```
   - `completed` + `chunks_indexed > 0` — точки должны быть в Qdrant
   - `failed` + `error` — причина (нет embedding, antiword, сеть)
   - `completed` + `chunks_indexed: 0` — файл распарсился пустым

2. Логи контейнера (после загрузки должны быть строки `ingest started` / `completed` / `failed`):
   ```bash
   docker compose logs rag-api --tail 50
   ```

3. `Connection refused` на `host.docker.internal` — embedding **не на этом ПК**. В `.env` укажите IP **удалённой** машины и перезапустите: `docker compose up -d`. Проверка — команда выше в разделе «Сеть».

## Локальная разработка (без Docker)

```bash
docker run -p 6333:6333 qdrant/qdrant

cd services/rag_api
pip install -e .
export QDRANT_URL=http://localhost:6333
export EMBEDDING_BASE_URL=http://<embedding-host>:8080
export OLLAMA_BASE_URL=http://<ollama-host>:11434
uvicorn app.main:app --reload --port 8000
```

## API

| Метод | Путь | Описание |
|-------|------|----------|
| GET | `/health` | Qdrant + embedding + Ollama |
| POST | `/collections` | Создать collection |
| GET | `/collections` | Список |
| DELETE | `/collections/{name}` | Удалить |
| GET | `/collections/{name}/stats` | Статистика |
| POST | `/collections/{name}/documents` | Загрузка файла (202 + job) |
| GET | `/jobs/{job_id}` | Статус индексации |
| POST | `/collections/{name}/query` | RAG-ответ |
| POST | `/collections/{name}/retrieve` | Только retrieval (без LLM) |

Поддерживаемые форматы: PDF, DOC (Word 97–2003), DOCX, TXT, MD.

## Бенчмарк vs OpenWebUI

Сравнительный бенчмарк на корпусе ИЖГТУ: [`benchmarks/README.md`](benchmarks/README.md).

Для `.doc` в контейнере используется [antiword](https://www.winfield.demon.nl/) с mapping `cp1251.txt` (русский текст).

**Проверка парсера .doc:**

```bash
# Windows: antiword нет локально — тест в контейнере (рекомендуется)
python scripts/test_doc_parse.py --docker --check-only
python scripts/test_doc_parse.py --docker documents/istu_docx_corpus/files/file.doc

# Linux / внутри контейнера rag-api
python scripts/test_doc_parse.py --check-only
python scripts/test_doc_parse.py path/to/file.doc
```
