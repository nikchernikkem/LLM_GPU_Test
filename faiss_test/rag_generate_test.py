#!/usr/bin/env python3
# rag_generate_test.py
# ------------------------------------------------------------
# Пример bash:
#   python rag_generate_test.py \
#     --faiss-index ./faiss_index \
#     --question "Кто ректор ТПУ?" \
#     --system-prompt "Ты — полезный ассистент. Отвечай кратко и по делу." \
#     --hf-token $HF_TOKEN \
#     --model-id mistralai/Ministral-8B-Instruct-2410 \
#     --top-k 5 --max-new-tokens 512

# Пример powershell:
# python .\rag_generate_test.py `
#   --faiss-index "D:\ChernovNK\rag_pipline\faiss_test\storage\faiss_index" `
#   --question "Кто ректор ТПУ?" `
#   --hf-token $env:HF_TOKEN `
#   --model-id "Qwen/Qwen3-14B" `
#   --top-k 5 --max-new-tokens 500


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

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel, TextIteratorStreamer
from threading import Thread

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
# Векторный поиск по FAISS
# -------------------------------
def vector_search(
    faiss_dir: str,
    embedder: GigaEmbeddings,
    query: str,
    top_k: int = 5,
):
    """
    Загружает FAISS индекс и возвращает top_k документов (Documents)
    через метод similarity_search (LangChain FAISS).
    """
    stats = monitor()
    # Разрешаем десериализацию (индекс уже собран)
    store = FAISS.load_local(
        folder_path=faiss_dir,
        embeddings=embedder,  # LangChain ожидает объект с .embed_query/.embed_documents
        allow_dangerous_deserialization=True,
    )
    q_vec = embedder.embed_query(query) # -> List[float]
    docs = store.similarity_search_by_vector(q_vec, k=top_k)
    stats["stop"]()
    time.sleep(0.3)  # дать дофлашить поток
    gpu_avg = avg(stats)
    return docs, gpu_avg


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


# -------------------------------
# Генерация ответа + метрики
# -------------------------------
def generate_with_metrics(
    model_id: str,
    hf_token: str,
    system_prompt: str,
    context_text: str,
    question_text: str,
    torch_dtype: torch.dtype = torch.float16,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
):
    """
    Запускает .generate с измерением TTFT/скорости и мониторингом GPU.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=hf_token,
        torch_dtype=torch_dtype,
        device_map="auto",  # распределит на доступные GPU
    )

    # Сообщения (chat template)
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Контекст:\n{context_text}\n\nВопрос:\n{question_text}",
        },
    ]

    # Подготовка входа
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        truncation=True,
        padding=False,
    )

    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Мониторинг и времена
    stats = monitor()
    t0 = time.perf_counter()
    _sync_all_gpus()
    t1 = time.perf_counter()

    streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True, skip_prompt=True)
    outputs_holder = []

    def run_gen():
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature,
                streamer=streamer,
            )
            outputs_holder.append(out)

    th = Thread(target=run_gen)
    th.start()

    # Первый токен — TTFT
    t2 = None
    collected_text = []
    for chunk in streamer:
        if t2 is None:
            t2 = time.perf_counter()
            print(f"\nTTFT: {t2 - t1:.6f} sec\n")
        print(chunk, end="", flush=True)
        collected_text.append(chunk)

    th.join()
    _sync_all_gpus()
    t3 = time.perf_counter()
    gen_time = t3 - t1
    text = "".join(collected_text).strip()   # ИЛИ  text = tokenizer.decode(generated, skip_special_tokens=True)

    outputs = outputs_holder[0]
    generated = outputs[0, inputs["input_ids"].shape[-1] :]
    tokens_per_sec = generated.shape[-1] / gen_time if gen_time > 0 else float("inf")

    # Завершаем мониторинг
    stats["stop"]()
    time.sleep(0.3)  # дать дофлашить поток
    gpu_avg = avg(stats)

    # Итоговые метрики
    report = {
        "ttft_sec": (t2 - t1) if t2 else None,
        "gen_time_sec": gen_time,
        "tokens_per_sec": float(f"{tokens_per_sec:.3f}"),
        "gpu": gpu_avg,
        "e2e_time_sec": time.perf_counter() - t0,
    }

    return text, report


# -------------------------------
# CLI
# -------------------------------
def main():
    p = argparse.ArgumentParser(description="RAG GPU benchmark (FAISS + GigaEmb + transformers.generate)")

    p.add_argument("--faiss-index", required=True, help="Путь к директории с сохранённым FAISS индексом")
    p.add_argument("--question", required=True, help="Вопрос пользователя")
    p.add_argument("--hf-token", required=False, default=os.environ.get("HF_TOKEN"), help="Hugging Face token")
    p.add_argument("--model-id", required=False, default="mistralai/Ministral-8B-Instruct-2410", help="HF id LLM модели")
    p.add_argument("--embedding-id", required=False, default="ai-sage/Giga-Embeddings-instruct", help="HF id эмбеддинг-модели")
    p.add_argument("--top-k", type=int, default=5, help="Сколько чанков вернуть из индекса")
    p.add_argument("--normalize-emb", action="store_true", help="L2-нормировка эмбеддингов (обычно не требуется)")
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"], help="dtype для генерации")
    p.add_argument("--max-new-tokens", type=int, default=512)

    args = p.parse_args()
    assert args.hf_token, "Передайте --hf-token или задайте переменную окружения HF_TOKEN"

    # 1) Энкодер для запроса (совместим с индексом)
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16}
    embedder = GigaEmbeddings(
        model_name=args.embedding_id,
        device="auto",
        normalize=args.normalize_emb,
        dtype=dtype_map["bf16"],  # эмбеддеру чаще подходит bf16
        hf_token=args.hf_token,
    )

    # 2) Векторный поиск
    docs, statistics = vector_search(args.faiss_index, embedder, args.question, top_k=args.top_k)
    if not docs:
        print("⚠️  Ничего не найдено в FAISS индексе.")
        return 2

    # 3) Сборка контекста
    context_text = build_context_block(docs)

    # 4) Генерация + метрики
    gen_dtype = dtype_map[args.dtype]
    answer, metrics = generate_with_metrics(
        model_id=args.model_id,
        hf_token=args.hf_token, 
        system_prompt=SYSTEM_PROMPT,
        context_text=context_text,
        question_text=args.question,
        torch_dtype=gen_dtype,
        max_new_tokens=args.max_new_tokens,
    )

    # 5) Вывод
    print("\n" + "=" * 80)
    print("ОТВЕТ МОДЕЛИ")
    print("=" * 80)
    print(answer)
    print("\n" + "=" * 80)
    print("МЕТРИКИ")
    print("=" * 80)
    print(f"TTFT:                {metrics['ttft_sec']:.3f} s" if metrics["ttft_sec"] else "TTFT: n/a")
    print(f"Время генерации:     {metrics['gen_time_sec']:.3f} s")
    print(f"Скорость генерации:  {metrics['tokens_per_sec']} tok/s")
    print(f"E2E:                 {metrics['e2e_time_sec']:.3f} s")
    print("\nСредняя загрузка GPU LLM:")
    for i, s in metrics["gpu"].items():
        print(f"GPU{i}: util {s['avg_util_%']}% | mem {s['avg_mem_used_MiB']} / {s['mem_total_MiB']} MiB ({s['avg_mem_used_%']}%)")
    print("\nСредняя загрузка GPU Embeddings:")
    for i, s in statistics.items():
        print(f"GPU{i}: util {s['avg_util_%']}% | mem {s['avg_mem_used_MiB']} / {s['mem_total_MiB']} MiB ({s['avg_mem_used_%']}%)")


if __name__ == "__main__":
    main()