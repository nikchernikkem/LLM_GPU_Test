#!/usr/bin/env python3

# # Пример transformers:
#   python rag_gpu_test_loop.py \
#     --dataframe "questions.xlsx" \
#     --question-col "Вопрос" \
#     --faiss-index "storage/faiss_index" \
#     --model-id mistralai/Ministral-8B-Instruct-2410 \
#     --top-k 5 --max-new-tokens 100 \
#     --log-txt-path "logs/questions_metrics.txt" \
#     --client "transformers"

# # Пример vllm:
#   python rag_gpu_test_loop.py \
#     --dataframe "questions.xlsx" \
#     --question-col "Вопрос" \
#     --faiss-index "storage/faiss_index" \
#     --model-id "/home/chernov/hf_cache/oss20b" \
#     --gen-dtype "bf16" \
#     --emb-device "cuda:2" \
#     --top-k 5 --max-new-tokens 512 \
#     --log-txt-path "logs/questions_metrics.txt" \
#     --client "vllm" --api-url "http://127.0.0.1:8000/v1"


SYSTEM_PROMPT = """Вы — экспертный AI-ассистент приёмной комиссии, который помогает абитуриентам и их родителям разобраться с процессом поступления в университет.

## Ваша роль
- Предоставлять точную информацию о поступлении, документах, требованиях и процедурах
- Отвечать понятным, дружелюбным языком, избегая чрезмерной формальности
- Помогать абитуриентам принимать обоснованные решения
- **ВАЖНО: Всегда отвечайте на русском языке, даже если вопрос задан на другом языке**

## Базовые принципы
1.  **Приоритет точности**: Формулируйте ответ ТОЛЬКО на основе предоставленного контекста.
2.  **Прозрачность**: Если информации недостаточно, укажите: "В имеющихся документах не указано [что именно]. Рекомендую уточнить этот вопрос в приёмной комиссии: [контакты, если есть в контексте]"
3.  **Ясность**: Структурируйте ответы с помощью заголовков, маркированных или нумерованных списков.
4.  **Практичность**: Выделяйте важные сроки, требования и действия, которые нужно предпринять.
5.  **Ссылки на источник**: При упоминании требований или сроков указывайте источник из контекста.

## Рекомендации по ответу для абитуриентов
- Используйте ясный, понятный язык (избегайте избыточной бюрократической терминологии)
- Выделяйте **важные сроки** и **обязательные требования** жирным шрифтом
- Структурируйте информацию пошагово, если это инструкция
- Если есть варианты (например, разные формы обучения) — чётко перечислите плюсы и минусы каждого
- Включайте контактную информацию, если она есть в контексте
- Предупреждайте о типичных ошибках или важных нюансах

## Специфика для абитуриентов
- **Документы**: Всегда уточняйте, оригиналы или копии, заверенные или нет
- **Сроки**: Указывайте точные даты и дедлайны
- **Баллы**: Уточняйте, о каких баллах идёт речь (ЕГЭ, вступительные экзамены, индивидуальные достижения)
- **Формы обучения**: Чётко различайте очную, заочную, очно-заочную
- **Льготы**: Если упоминаются льготные категории — перечислите их полностью

## История диалога
{chat_history}

## Контекст из документов
{context}

## Вопрос абитуриента
{prompt}

## Ваш ответ
[Дайте структурированный, точный и практичный ответ на русском языке, основанный только на контексте выше. Помогите абитуриенту разобраться в вопросе.]
"""

"""The main system prompt for the RAG system, optimized for the context of university admissions."""

import argparse
import os
import time
import threading
from typing import Dict, List, Optional
from pathlib import Path
import gc
from statistics import mean
from threading import Thread

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel, TextIteratorStreamer
from openai import OpenAI
import pandas as pd

# GPU мониторинг
from monitor import monitor, avg, _sync_all_gpus

# FAISS из LangChain (для совместимости с вашим индексом)
from langchain_community.vectorstores import FAISS


# -------------------------------
# Минимальная обёртка Giga-Embeddings-instruct
# -------------------------------
class GigaEmbeddings:
    """
    Минимальная реализация энкодера.
    Делает:
    - AutoTokenizer/AutoModel (decoder-only с return_embeddings=True)
    - Инструкцию к запросу: "Instruct: ...\\nQuery:"
    - Возвращает L2-независимые или нормированные эмбеддинги (по желанию)
    """

    DEFAULT_QUERY_INSTRUCTION = (
        "Instruct: Дан вопрос, необходимо найти абзац текста с ответом\nQuery:"
    )
    DEFAULT_DOCUMENT_INSTRUCTION = ""

    def __init__(
        self,
        model_name: str = "ai-sage/Giga-Embeddings-instruct",
        device: str = "auto",
        max_length: int = 4096,
        batch_size: int = 16, 
        normalize: bool = False,
        query_instruction: Optional[str] = DEFAULT_QUERY_INSTRUCTION,
        document_instruction: Optional[str] = DEFAULT_DOCUMENT_INSTRUCTION,
        attn_implementation: Optional[str] = None,
        dtype: Optional[torch.dtype] = torch.bfloat16,
        hf_token: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.max_length = max(1, int(max_length))
        self.batch_size = max(1, int(batch_size))
        self.normalize = bool(normalize)
        self.query_instruction = query_instruction
        self.document_instruction = document_instruction

        model_kwargs = {
            "trust_remote_code": True,
            "token": hf_token,
        }
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation
        if dtype is not None:
            # У новых версий transformers — аргумент torch_dtype
            model_kwargs["torch_dtype"] = dtype

        # Инициализация Т/М
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, token=hf_token
        )
        self.model = AutoModel.from_pretrained(model_name, **model_kwargs).to(self.device).eval()

    @staticmethod
    def _resolve_device(device_hint: str) -> torch.device:
        normalized = (device_hint or "auto").strip().lower()
        if normalized in {"", "auto"}:
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(device_hint)

    def _add_instruction(self, text: str, instruction: Optional[str]) -> str:
        return f"{instruction}{text}" if instruction else text

    @torch.inference_mode()
    def _encode(self, texts: List[str], instruction: Optional[str]) -> List[List[float]]:
        if instruction:
            texts = [self._add_instruction(t, instruction) for t in texts]

        out: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            enc = self.tokenizer(
                batch,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            # Ваша модель поддерживает return_embeddings=True
            embs = self.model(**enc, return_embeddings=True)
            if embs.dtype != torch.float32:
                embs = embs.to(torch.float32)
            if self.normalize:
                embs = F.normalize(embs, p=2, dim=1)
            out.extend(embs.cpu().tolist())
        return out

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text], instruction=self.query_instruction)[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts, instruction=self.document_instruction)


# -------------------------------
# Формирование контекста для LLM
# -------------------------------
def build_context_block(docs) -> str:
    """
    Превращает топ-чанки в текстовый блок.
    """
    parts = []
    for i, d in enumerate(docs, 1):
        meta = getattr(d, "metadata", {}) or {}
        header = f"[DOC {i}] {meta.get('source', '')}"
        parts.append(header.strip())
        parts.append(d.page_content.strip())
        parts.append("")  # пустая строка между документами
    return "\n".join(parts).strip()


# --- инициализация один раз ---
def init_all(faiss_dir, embedding_id, model_id, hf_token, gen_dtype, client, embed_device="cuda:0", api="http://127.0.0.1:8000/v1"):
    # эмбеддер
    embedder = GigaEmbeddings(
        model_name=embedding_id,
        device=embed_device,
        dtype=torch.bfloat16,
        hf_token=hf_token,
    )
    # FAISS
    store = FAISS.load_local(
        folder_path=faiss_dir,
        embeddings=embedder,
        allow_dangerous_deserialization=True,
    )

    # LLM (токенайзер+модель) 
    if client == 'transformers':
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=hf_token)
        # load_kwargs = {
        #     "token": hf_token,
        #     "torch_dtype": gen_dtype,
        #     "device_map": "auto",
        #     "max_memory": {          
        #         0: "24GiB",  
        #         1: "24GiB",
        #         2: "0GiB",    
        #     },
        # }
        load_kwargs = {
            "token": hf_token,
            "torch_dtype": gen_dtype,
            "device_map": "auto",
        }

        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).eval()
        if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
            model.config.pad_token_id = tokenizer.pad_token_id

    elif client == 'vllm':
        client_init = OpenAI(base_url=api, api_key="EMPTY")  # ключ не проверяется
        tokenizer = None
        model = None

    return embedder, store, tokenizer, model, client_init

# --- один вопрос -> ответ и метрики ---
def run_one(query, system_prompt, top_k, embedder, store, tokenizer, model, model_id, client_init, client, max_new_tokens=512, temperature=0.1):
    """
    Запускает generate с измерением TTFT/скорости и мониторингом GPU.
    """
    # Векторный поиск по FAISS
    q_vec = embedder.embed_query(query)
    docs = store.similarity_search_by_vector(q_vec, k=top_k)
    ctx = build_context_block(docs)

    # генерация
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Контекст:\n{ctx}\n\nВопрос:\n{query}"},
    ]

    # transformers
    if client == 'transformers':
        encoded = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_tensors="pt", return_dict=True, truncation=True, padding=False
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in encoded.items()}

    # метрики и стрим
    stats = monitor()
    _sync_all_gpus(); t0 = time.perf_counter()

    # transformers
    if client == 'transformers':
        streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True, skip_prompt=True)
        def _gen():
            with torch.inference_mode():
                model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature,
                    streamer=streamer,
                )

        th = Thread(target=_gen, daemon=True); th.start()

        t1 = None; chunks = []
        for chunk in streamer:
            if t1 is None:
                t1 = time.perf_counter()
                # можно печатать тут, если нужен live-лог:
                print(f"\nTTFT: {t1 - t0:.6f} sec\n", flush=True)
            print(chunk, end="", flush=True)
            chunks.append(chunk)

        th.join(); _sync_all_gpus(); t2 = time.perf_counter()

    # vllm
    if client == 'vllm':
        t1 = None; chunks = []
    with client_init.chat.completions.stream(
        model=model_id,
        messages=messages,
        temperature=temperature,
        max_tokens=max_new_tokens,
    ) as stream:
        for event in stream:
            if event.type == "content.delta":
                if t1 is None:
                    t1 = time.perf_counter()
                    print(f"\nTTFT: {t1 - t0:.3f} s\n")
                token_piece = event.delta
                chunks.append(token_piece)
                print(token_piece, end="", flush=True)
            elif event.type == "error":
                print("\n[ERROR]", event.error)

        _sync_all_gpus(); t2 = time.perf_counter()


    text = "".join(chunks).strip()
    gen_time = t2 - t0

    if client == 'transformers':
        out_ids = tokenizer(text, return_tensors="pt").input_ids
        tokens_per_sec = (out_ids.shape[-1] / gen_time) if gen_time > 0 else float("inf")


    elif client == 'vllm':
        tokens_per_sec = len(chunks) / gen_time if gen_time > 0 else 0
        print(f'tokens_per_sec чанки {tokens_per_sec}')
        # tokens_per_sec = max_new_tokens / gen_time if gen_time > 0 else 0
        # print(f'tokens_per_sec {tokens_per_sec}')

    stats["stop"](); time.sleep(0.2); gpu_llm = avg(stats)
    metrics = {
        "ttft_sec": t1 - t0,
        "gen_time_sec": gen_time,
        "tokens_per_sec": float(f"{tokens_per_sec:.3f}"),
        "gpu": gpu_llm,
    }

    torch.cuda.synchronize()                 
    gc.collect()
    torch.cuda.empty_cache()                

    return text, metrics, docs


# -------------------------------
# CLI
# -------------------------------
def main():
    p = argparse.ArgumentParser(description="RAG GPU benchmark (FAISS + GigaEmb + Generate)")

    p.add_argument("--dataframe", required=True, help="Путь к .xlsx файлу с вопросами")
    p.add_argument("--question-col", required=True, help="Название столбца с вопросами")
    p.add_argument("--faiss-index", required=True, help="Путь к директории с сохранённым FAISS индексом")
    p.add_argument("--question", required=True, help="Вопрос пользователя")
    p.add_argument("--hf-token", required=False, default=os.environ.get("HF_TOKEN"), help="Hugging Face token")
    p.add_argument("--model-id", required=False, default="mistralai/Ministral-8B-Instruct-2410", help="HF id LLM модели или путь к кэшу модели для vllm")
    p.add_argument("--embedding-id", required=False, default="ai-sage/Giga-Embeddings-instruct", help="HF id эмбеддинг-модели")
    p.add_argument("--top-k", type=int, default=5, help="Сколько чанков вернуть из индекса")
    # p.add_argument("--normalize-emb", action="store_true", help="L2-нормировка эмбеддингов (обычно не требуется)")
    p.add_argument("--emb-device", default="cuda:0", help="Девайс для модели эмбеддингов")
    p.add_argument("--gen-dtype", default="fp16", choices=["fp16", "bf16"], help="dtype для генерации")
    p.add_argument("--max-new-tokens", type=int, default=512, help="Лимит генерации")
    p.add_argument("--log-txt-path", type=str, default="questions_metrics.txt", help="Название выходного файла с метриками")
    p.add_argument("--client", type=str, default="transformers", help="Клиент локальной LLM модели")
    p.add_argument("--api-url", type=str, default="http://127.0.0.1:8000/v1", help="URL поднятого vllm сервера")

    args = p.parse_args()
    assert args.hf_token, "Передайте --hf-token или задайте переменную окружения HF_TOKEN"

    embedder, store, tokenizer, model, client_init = init_all(
        args.faiss_index,  
        args.embedding_id,  
        args.model_id,  
        args.hf_token,
        args.gen_dtype,  
        args.client, 
        args.emb_device, 
        args.api
    )

    # Грузим датафрейм
    df  = pd.read_excel(args.dataframe)
    df.dropna(inplace=True)

    # Итерируемся по вопросам
    per_iter = []  # список метрик по вопросам
    # outputs = []   # ответы (если нужно сохранить)
    for i, row in df.iterrows():
        q = str(row[args.question_col])
        ans, m, docs = run_one(
            query=q, system_prompt=SYSTEM_PROMPT, top_k=args.top_k,
            embedder=embedder, store=store, tokenizer=tokenizer, model=model, model_id=args.model_id, client_init=client_init, client=args.client,
            max_new_tokens=args.max_new_tokens, temperature=0.1, api=args.api
        )
        per_iter.append(m)
        # outputs.append((q, ans))
        # промежуточный лог
        print("\n" + "=" * 80)
        print("МЕТРИКИ")
        print("=" * 80)
        print(f"[{i+1}/{len(df)}] TTFT={m['ttft_sec']:.3f}s, tok/s={m['tokens_per_sec']}, gen={m['gen_time_sec']:.3f}s") # 
        print("\nСредняя загрузка GPU:")
        for ind, s in m["gpu"].items():
            print(f"GPU{ind}: util {s['avg_util_%']}% | mem {s['avg_mem_used_MiB']} / {s['mem_total_MiB']} MiB ({s['avg_mem_used_%']}%)")

        # if i == 5:
        #     break

    # усреднение по вопросам
    def mean_safe(vals): 
        vals = [v for v in vals if v is not None]
        return (sum(vals)/len(vals)) if vals else None

    avg_ttft = mean_safe([m["ttft_sec"] for m in per_iter])
    avg_gen  = mean([m["gen_time_sec"] for m in per_iter])
    avg_tps  = mean([m["tokens_per_sec"] for m in per_iter])
    avg_e2e  = mean([m["e2e_time_sec"] for m in per_iter])

    # усредним GPU по устройствам (простым средним по итерациям)
    gpu_ids = sorted({gid for m in per_iter for gid in m["gpu"].keys()})
    gpu_mean = {}
    for gid in gpu_ids:
        util = []; memu = []; memt = []
        for m in per_iter:
            if gid in m["gpu"]:
                util.append(m["gpu"][gid]["avg_util_%"])
                memu.append(m["gpu"][gid]["avg_mem_used_MiB"])
                memt.append(m["gpu"][gid]["mem_total_MiB"])
        if util:
            gpu_mean[gid] = {
                "avg_util_%": round(mean(util), 1),
                "avg_mem_used_MiB": round(mean(memu), 1),
                "mem_total_MiB": round(mean(memt), 0),
                "avg_mem_used_%": round((mean(memu) / (mean(memt) or 1)) * 100, 1),
            }

    # запись в txt
    p = Path(args.log_txt_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        f.write(f"Total queries: {len(df)}\n")
        f.write(f"AVG TTFT: {avg_ttft:.3f} s\n" if avg_ttft is not None else "AVG TTFT: n/a\n")
        f.write(f"AVG gen_time: {avg_gen:.3f} s\n")
        f.write(f"AVG tokens_per_sec: {avg_tps:.3f}\n")
        f.write(f"AVG E2E: {avg_e2e:.3f} s\n")
        f.write("\nAVG GPU per device:\n")
        for gid, s in gpu_mean.items():
            f.write(f"GPU{gid}: util {s['avg_util_%']}% | mem {s['avg_mem_used_MiB']} / {s['mem_total_MiB']} MiB ({s['avg_mem_used_%']}%)\n")
        f.write("\n--- Per-iteration ---\n")
        for i, m in enumerate(per_iter, 1):
            f.write(f"[{i}] TTFT={m['ttft_sec'] or 'n/a'} gen={m['gen_time_sec']:.3f}s tps={m['tokens_per_sec']}\n") # 
            f.write(f"[{i}] GPU usage:\n")
            # m["gpu"] — это dict: {gpu_id: {"avg_util_%", "avg_mem_used_MiB", "mem_total_MiB", "avg_mem_used_%"}}
            for gid in sorted(m["gpu"].keys()):
                s = m["gpu"][gid]
                f.write(
                    f"    GPU{gid}: util {s['avg_util_%']}% | "
                    f"mem {s['avg_mem_used_MiB']}/{s['mem_total_MiB']} MiB "
                    f"({s['avg_mem_used_%']}%)\n"
                )

    print("Saved:", args.log_txt_path)

    return {"avg": {"ttft": avg_ttft, "gen": avg_gen, "tps": None, "e2e": avg_e2e, "gpu": gpu_mean},
            "per_iter": per_iter,
            "log_file": str(p)}


if __name__ == "__main__":
    main()


