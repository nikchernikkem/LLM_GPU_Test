import os, time, threading
from contextlib import redirect_stdout
from typing import Dict, List
from openai import OpenAI
from docx import Document

from src.monitor import monitor, avg, _sync_all_gpus

API_BASE = "http://127.0.0.1:8000/v1"

# Название модели, тот же с которым запущен сервер
MODEL = "mistralai/Mistral-Small-24B-Instruct-2501"
# MODEL = "/home/chernov/hf_cache/qwen3_14b"

# ---------- utils ----------
def load_docx_text(path: str) -> str:
    doc = Document(path)
    parts = []
    for p in doc.paragraphs:
        if p.text.strip():
            parts.append(p.text)
    for tbl in doc.tables:
        for row in tbl.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    txt = "\n".join(parts)
    while "\n\n\n" in txt:
        txt = txt.replace("\n\n\n", "\n\n")
    return txt.strip()


# ---------- main ----------
def main():
    # контекст из .docx
    context = load_docx_text("docs_data/test_gpu_llm_context.docx")
    question = "Кратко сформулируй основные тезисы из контекста."

    messages = [
        {"role":"system","content":"Ты — полезный ассистент. Отвечай кратко и по делу."},
        {"role":"user","content":f"Контекст:\n{context}\n\nВопрос:\n{question}"},
    ]

    client = OpenAI(base_url=API_BASE, api_key="EMPTY")  # ключ не проверяется

    stats = monitor()

    # --- стриминг, TTFT, сбор текста ---
    t0 = time.perf_counter()
    t_first = None
    text_parts: List[str] = []

    with client.chat.completions.stream(
        model=MODEL,
        messages=messages,
        temperature=0.0,
        max_tokens=8192,        # аналог max_new_tokens
    ) as stream:
        for event in stream:
            if event.type == "content.delta":
                if t_first is None:
                    t_first = time.perf_counter()
                    print(f"\nTTFT: {t_first - t1:.3f} s\n")
                token_piece = event.delta
                text_parts.append(token_piece)
                print(token_piece, end="", flush=True)
            elif event.type == "message.completed":
                usage = event.response.usage  # prompt_tokens, completion_tokens, total_tokens
            elif event.type == "error":
                print("\n[ERROR]", event.error)

    text = "".join(text_parts)
    t_end = time.perf_counter()
    stats["stop"](); time.sleep(0.3)

    # метрики
    ttft = t_first - t0
    gen_time = t_end - t0
    tokens_per_sec = len(text_parts) / gen_time if gen_time > 0 else 0
    # tokens_per_sec = max_new_tokens / gen_time if gen_time > 0 else 0
    # print(f'tokens_per_sec {tokens_per_sec}')

    # вывод
    print("\n\n--- Ответ ---\n" + text.strip())
    print("\n--- Статистика ---")
    print(f"TTFT:               {ttft:.3f} s")
    print(f"Время генерации:    {gen_time:.3f} s")
    if tokens_per_sec is not None: print(f"Скорость генерации: {tokens_per_sec:,.1f} tok/s")

    print("\n--- Средняя загрузка GPU ---")
    a = avg(stats)
    for i, s in a.items():
        print(f"GPU{i}: util {s['avg_util_%']}% | mem {s['avg_mem_used_MiB']} / {s['mem_total_MiB']} MiB ({s['avg_mem_used_%']}%)")

    try:

        # Сохранение в файл
        log_name = MODEL.split("/")[-1]
        os.makedirs("vllm_logs", exist_ok=True)
        with open(f"vllm_logs/{log_name}.txt", "a", encoding="utf-8") as f, redirect_stdout(f):
            print(text.strip())
            print("\n--- Средняя загрузка GPU ---")
            for i, s in a.items():
                print(f"GPU{i}: util {s['avg_util_%']}% | mem {s['avg_mem_used_MiB']} / {s['mem_total_MiB']} MiB ({s['avg_mem_used_%']}%)")
            print("\n--- Статистика генерации ---")
            if ttft is not None: print(f"TTFT:               {ttft:.3f} s")
            print(f"Время генерации:    {gen_time:.3f} s")
            if tokens_per_sec is not None: print(f"Скорость генерации: {tokens_per_sec:,.1f} tok/s")


    except FileNotFoundError:
        print('FileNotFoundError')
        pass

if __name__ == "__main__":
    main()
