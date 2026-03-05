# 🧪 GPU / RAG Тесты локальных моделей

Этот репозиторий содержит тестовые скрипты для проверки скорости генерации LLM моделей, работы RAG-пайплайна, эмбеддингов и нагрузки GPU.

---

## 1. Тест генерации через `transformers` (`LLM_Transformers_Test.py`)

Скрипт загружает LLM через `transformers` и замеряет:

- **TTFT** (Time To First Token)
- общее время генерации
- скорость токенов/сек
- среднюю загрузку GPU

Перед запуском:

- Убедитесь, что GPU доступен и настроено окружение.
- Проверьте путь к контексту `.docx`: `docs_data/test_gpu_llm_context.docx`.
- В списке `MODEL_ID` раскомментируйте выбранные модели.
- Опционально включите `USE_4BIT` или `USE_8BIT`.

**Запуск:**

```bash
export HF_TOKEN=hf_xxx
python LLM_Transformers_Test.py
```

Логи сохраняются в:  
`logs/transformers_llm_logs/<model_name>.txt`

---

## 2. Тест генерации через vLLM (`vLLM_Test.py`)

Скрипт обращается к запущенному vLLM OpenAI API-серверу и измеряет:

- TTFT через стриминг
- общее время генерации
- скорость в токенах/сек
- среднюю загрузку GPU

### Подготовка

Поднять сервер:

```bash
export HF_TOKEN=hf_xxx
python -m vllm.entrypoints.openai.api_server \
  --model mistralai/Ministral-8B-Instruct-2410 \
  --tensor-parallel-size 2 \
  --dtype float16 \
  --port 8000
```

Либо скачать модель через CLI и стартануть сервер с указанием директории с кэшем:
```bash
huggingface-cli download openai/gpt-oss-20b \
--local-dir ~/hf_cache/minis8b \
--local-dir-use-symlinks False

python -m vllm.entrypoints.openai.api_server \
  --model ~/hf_cache/oss20b \
  --tensor-parallel-size 1 \
  --dtype float16 \
  --max-model-len 11000 \
  --port 8000
```

В `vLLM_Test.py` укажите:

- `API_BASE`
- `MODEL`

**Запуск:**

```bash
python vLLM_Test.py
```

Логи сохраняются в:  
`vllm_logs/<model_name>.txt`

### Основные маршруты vLLM API сервера:

- **/openapi.json** – Methods: HEAD, GET
- **/docs** – Methods: HEAD, GET
- **/docs/oauth2-redirect** – Methods: HEAD, GET
- **/redoc** – Methods: HEAD, GET
- **/health** – Methods: GET
- **/load** – Methods: GET
- **/ping** – Methods: GET, POST
- **/v1/tokenize** – Methods: POST
- **/v1/detokenize** – Methods: POST
- **/v1/models** – Methods: GET
- **/v1/version** – Methods: GET
- **/v1/responses** – Methods: POST
- **/v1/responses/{response_id}** – Methods: GET
- **/v1/responses/{response_id}/cancel** – Methods: POST
- **/v1/chat/completions** – Methods: POST
- **/v1/completions** – Methods: POST
- **/v1/embeddings** – Methods: POST
- **/pooling** – Methods: POST
- **/classify** – Methods: POST
- **/score** – Methods: POST
- **/v1/score** – Methods: POST
- **/v1/audio/transcriptions** – Methods: POST
- **/v1/audio/translations** – Methods: POST
- **/rerank** – Methods: POST
- **/v1/rerank** – Methods: POST
- **/v2/rerank** – Methods: POST
- **/scale_elastic_ep** – Methods: POST
- **is_scaling_elastic_ep** – Methods: POST
- **/invocations** – Methods: POST
- **/metrics** – Methods: GET

---

## 3. Тест эмбеддингов (`Embeddings_Test.py`)

Скрипт замеряет скорость работы embedding-моделей:

- время загрузки
- время эмбеддинга документа
- время эмбеддинга одного запроса
- среднюю загрузку GPU

По умолчанию используется:

- `Qwen/Qwen3-Embedding-4B`
- при желании можно включить `ai-sage/Giga-Embeddings-instruct`

**Запуск:**

```bash
export HF_TOKEN=hf_xxx
python Embeddings_Test.py
```

Логи сохраняются в:

```
logs/emb_logs/<model_name>.txt
```

---

## 4. RAG-тест для одного вопроса (`faiss_test/rag_generate_test.py`)

Скрипт выполняет полный RAG-пайплайн:

1. Загружает FAISS-индекс.
2. Считает эмбеддинг запроса.
3. Делает similarity-search top-K.
4. Составляет RAG-контекст.
5. Генерирует ответ LLM.
6. Замеряет TTFT, токены/сек, время, загрузку GPU.

### Пример запуска (bash):

```bash
export HF_TOKEN=hf_xxx

python rag_generate_test.py   
--faiss-index ./faiss_index   \
--question "Кто ректор ТПУ?"  \
--model-id mistralai/Ministral-8B-Instruct-2410 \
--top-k 5   --max-new-tokens 512
```

### Пример (PowerShell):

```powershell
$env:HF_TOKEN = "hf_xxx"

python rag_generate_test.py `
  --faiss-index "D:Faiss_index" `
  --question "Кто ректор ТПУ?" `
  --model-id "Qwen/Qwen3-14B" `
  --top-k 5 `
  --max-new-tokens 500
```

---

## 5. RAG-тест для списка вопросов (`faiss_test/rag_generate_test_loop.py`)

Позволяет прогнать *много вопросов* из `.xlsx`:

- среднее TTFT 
- средняя скорость генерации
- среднее время
- усреднённая загрузка GPU

Работает с двумя клиентами:

- `transformers`
- `vllm`

### Пример (`transformers`):

```bash
export HF_TOKEN=hf_xxx

python rag_generate_test_loop.py   
--dataframe "questions.xlsx"  \
--question-col "Вопрос" \ 
--faiss-index "storage/faiss_index" \ 
--model-id mistralai/Ministral-8B-Instruct-2410 \
--top-k 5   --max-new-tokens 100 \
--log-txt-path "logs/questions_metrics.txt" \
--client "transformers"
```

### Пример (`vllm`):

```bash
export HF_TOKEN=hf_xxx

python rag_generate_test_loop.py   
--dataframe "questions.xlsx" \
--question-col "Вопрос" \   
--faiss-index "storage/faiss_index" \   
--model-id "/home/chernov/hf_cache/oss20b" \   
--gen-dtype "bf16"   --emb-device "cuda:2" \   
--top-k 5   --max-new-tokens 512 \   
--log-txt-path "logs/questions_metrics.txt" \   
--client "vllm"   --api-url "http://127.0.0.1:8000/v1"
```

Отчёт содержит:

- агрегированные метрики
- результаты для каждого вопроса

---

## 6. Общие рекомендации

- Проверьте пути к данным:
  - `docs_data/...`
  - `storage/faiss_index`
  - `questions.xlsx`
- Убедитесь, что каталоги логов существуют (`logs/...`).
- При нескольких GPU можно настраивать:
  - `CUDA_VISIBLE_DEVICES`
  - `device_map="auto"`
