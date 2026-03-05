import os, time

from src import monitor
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from contextlib import redirect_stdout
import gc
import torch
from docx import Document

from src.models.qwen_embeddings import Qwen3Embeddings  # :contentReference[oaicite:2]{index=2}
from src.models.giga_embeddings import GigaEmbeddings   # :contentReference[oaicite:3]{index=3}

from src.monitor import avg, _sync_all_gpus

HF_TOKEN = os.environ.get("HF_TOKEN")

def load_docx_text(path: str) -> str:
    doc = Document(path)
    parts = []

    # абзацы
    for p in doc.paragraphs:
        if p.text.strip():
            parts.append(p.text)

    # (опционально) таблицы — пройдёмся и сохраним как строки
    for tbl in doc.tables:
        for row in tbl.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    txt = "\n".join(parts)
    # лёгкая чистка
    while "\n\n\n" in txt:
        txt = txt.replace("\n\n\n", "\n\n")
    return txt.strip()


device = "cuda" if torch.cuda.is_available() else "cpu"


for MODEL_ID in [
                "Qwen/Qwen3-Embedding-4B",
                # "ai-sage/Giga-Embeddings-instruct"
                 ]:
    
    def main(): 

        print(f"\n--- {MODEL_ID} ---")
        # --- Засекаем время начала всего пайплайна E2E ---
        stats = monitor()
        t0 = time.perf_counter()

        if MODEL_ID.startswith('Qwen'):
            qwen_kwargs = {"model_kwargs": {"token": HF_TOKEN}} if HF_TOKEN else {}
            emb = Qwen3Embeddings(
                model_name=MODEL_ID,
                device=device,
                **qwen_kwargs,
                # backend="auto",          # "auto" / "transformers" / "sentence_transformers"
                # device_map="auto" if device == "cuda" else None,
                # torch_dtype="bfloat16",
            )
        elif 'Giga' in MODEL_ID:
            emb = GigaEmbeddings.for_retrieval(
                model_name=MODEL_ID,
                device=device,
                normalize=True,
            )

        # --- Засекаем время ---
        _sync_all_gpus()
        t1 = time.perf_counter()
        texts = load_docx_text("docs_data/test_gpu_llm_context.docx") 

        # --- Засекаем время ---
        t2 = time.perf_counter()
        doc_embeddings = emb.embed_documents(texts)

        # --- Засекаем время ---
        _sync_all_gpus()
        t3 = time.perf_counter()

        # --- Засекаем время ---
        t4 = time.perf_counter()
        q_embedding = emb.embed_query("Какие роли планируются в проекте БЯМ?")
        _sync_all_gpus()
        t5 = time.perf_counter()

        full_time = t5 - t0
        query_time = t5 - t4
        docs_time = t3 - t2
        init_time = t1 - t0

        print(f"\n--- {MODEL_ID} ---")

        # --- Статы времени --- 
        print("\n--- Статистика генерации ---")
        print(f"Обработка документа:   {docs_time:.3f} s")
        print(f"Обработка запроса:    {query_time:.3f} s")
        print(f"Инициализация: {init_time:.3f} s")
        print(f"Полное время (E2E): {full_time:.3f} s")

        # --- Статы GPU ---
        stats["stop"](); time.sleep(0.3)
        a = avg(stats)
        print("\n--- Средняя загрузка GPU ---")
        for i, s in a.items():
            print(f"GPU{i}: util {s['avg_util_%']}% | mem {s['avg_mem_used_MiB']} / {s['mem_total_MiB']} MiB ({s['avg_mem_used_%']}%)")
        
        try:

            # Сохранение в файл
            log_name = MODEL_ID.split("/")[-1]
            os.makedirs("logs/emb_logs", exist_ok=True)
            with open(f"logs/emb_logs/{log_name}.txt", "a", encoding="utf-8") as f, redirect_stdout(f):
                print("\n--- Средняя загрузка GPU ---")
                for i, s in a.items():
                    print(f"GPU{i}: util {s['avg_util_%']}% | mem {s['avg_mem_used_MiB']} / {s['mem_total_MiB']} MiB ({s['avg_mem_used_%']}%)")
                print("\n--- Статистика генерации ---")
                print(f"Обработка документа:   {docs_time:.3f} s")
                print(f"Обработка запроса:    {query_time:.3f} s")
                print(f"Инициализация: {init_time:.3f} s")
                print(f"Полное время (E2E): {full_time:.3f} s")

        except FileNotFoundError:
            print('FileNotFoundError')
            pass
    
        del emb
        # del doc_embeddings
        del q_embedding
        gc.collect()         
        torch.cuda.empty_cache()

    if __name__ == "__main__":
        main()
