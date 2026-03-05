import os, time, threading
# выбираем, какие GPU в области видимости
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"
from threading import Thread
from contextlib import redirect_stdout
import gc

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer, TextIteratorStreamer
from docx import Document

from src.monitor import monitor, avg, _sync_all_gpus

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



# DTYPE = torch.bfloat16 # для gpt-oss
DTYPE = torch.float16
USE_4BIT = False                      
USE_8BIT = False    

for MODEL_ID in [
                # "Qwen/Qwen2.5-7B-Instruct"  
                #  "Qwen/Qwen3-8B", 
                # "mistralai/Ministral-8B-Instruct-2410",
                #  "Qwen/Qwen3-14B", 
                #  "mistralai/Mistral-Small-24B-Instruct-2501", 
                # #  "Qwen/Qwen3-VL-30B-A3B-Instruct",  
                # "yandex/YandexGPT-5-Lite-8B-instruct", 
                # "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",  
                # "openai/gpt-oss-20b", 
                # "ZeroAgency/Zero-Mistral-24B", 
                # "google/gemma-3-27b-it", 
                # "Qwen/Qwen3-32B", 
                # "Qwen/Qwen3-32B-AWQ",
                # "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
                # "RefalMachine/RuadaptQwen3-32B-Instruct", 
                # "t-tech/T-pro-it-2.0" 

                 ]:
    
    def main(): 

        print(f"\n--- {MODEL_ID} ---")
        assert HF_TOKEN, "Передайте токен через переменную окружения HF_TOKEN"

        # --- подготовка токенизатора и модели ---
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, token=HF_TOKEN)

        load_kwargs = dict(
            torch_dtype=DTYPE, # "auto" if MODEL_ID == AWQ else DTYPE
            device_map="auto",  # auto 'balanced'  Accelerate разложит веса по нескольким GPU
            # attn_implementation="sdpa",
            token=HF_TOKEN        
        )

        if USE_4BIT:
            load_kwargs.update(dict(
                load_in_4bit=True,      # 4-бит через bitsandbytes
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            ))
        if USE_8BIT:
            load_kwargs.update(dict(
                load_in_8bit=True,      # 8-бит через bitsandbytes
            ))

        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
        streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True, skip_prompt=True)

        context = load_docx_text("docs_data/test_gpu_llm_context.docx") 
        question = "Кратко сформулируй основные тезисы из контекста."  

        messages = [
            {"role": "system", "content": "Ты — полезный ассистент. Отвечай кратко и по делу."},
            {"role": "user", "content": f"Контекст:\n{context}\n\nВопрос:\n{question}"},
        ]

        # --- Засекаем время начала всего пайплайна ---
        stats = monitor()
        t0 = time.perf_counter()

        # inputs = tokenizer(messages, return_tensors="pt").to(model.device)
        inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,    # важно!
        tokenize=True,                 # получаем тензоры
        return_dict=True,
        return_tensors="pt",           # pytorch тензоры
        padding=False,                 # при батче можно поставить True
        truncation=True,               # отрезать, если контекст слишком длинный
        # max_length=4096,             # общий лимит (вход); 
    )

        # Перенести все входы на тот же девайс, что и модель
        device = next(model.parameters()).device  # будет cuda:0
        print(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # --- Засекаем время начала непосредственно генерации ---
        _sync_all_gpus()
        t1 = time.perf_counter()

        # with torch.inference_mode():
        #     outputs = model.generate(
        #         **inputs,
        #         max_new_tokens=8192,
        #         do_sample=False,
        #         temperature=0.0,
        #         streamer=streamer,
        #     )

        # --- Генерацию запускаем в отдельном потоке ---  Если хотим стриминг
        outputs = []
        def run_generation():
            # with torch.no_grad():
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=8192,
                    do_sample=False,
                    temperature=0.0,
                    streamer=streamer,
                )
                outputs.append(out)

        thread = Thread(target=run_generation)
        thread.start()

        # --- Засекаем время генерации первого токена ---
        t2 = None
        ttft = None
        for chunk in streamer:
            if t2 is None:
                t2 = time.perf_counter()
                ttft = t2 - t1
                print(f"\nTTFT: {t2 - t1:.6f} sec\n")
                # _sync_all_gpus()    
            print(chunk, end="", flush=True)

        thread.join()

        # --- Засекаем время конца генерации ---
        _sync_all_gpus()
        t3 = time.perf_counter()
        gen_time = t3 - t1

        outputs = outputs[0] # Если стриминг
        generated = outputs[0, inputs["input_ids"].shape[-1]:]
        tokens_per_sec = generated.shape[-1] / gen_time

        # --- Текст генерации ---
        text = tokenizer.decode(generated, skip_special_tokens=True)

        # --- Засекаем общее время ---
        t4 = time.perf_counter()
        full_time = t4 - t0

        print(f"\n--- {MODEL_ID} ---")
        print(text.strip())  

        # --- Статы времени --- 
        print("\n--- Статистика генерации ---")
        print(f"TTFT:               {ttft:.3f} s")
        print(f"Время генерации:    {gen_time:.3f} s")
        print(f"Скорость генерации: {tokens_per_sec:,.1f} tok/s")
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
            os.makedirs("logs/transformers_llm_logs", exist_ok=True)
            with open(f"logs/transformers_llm_logs/{log_name}.txt", "a", encoding="utf-8") as f, redirect_stdout(f):
                print(text.strip())
                print("\n--- Средняя загрузка GPU ---")
                for i, s in a.items():
                    print(f"GPU{i}: util {s['avg_util_%']}% | mem {s['avg_mem_used_MiB']} / {s['mem_total_MiB']} MiB ({s['avg_mem_used_%']}%)")
                print("\n--- Статистика генерации ---")
                print(f"TTFT:               {ttft:.3f} s")
                print(f"Время генерации:    {gen_time:.3f} s")
                print(f"Скорость генерации: {tokens_per_sec:,.1f} tok/s")
                print(f"Полное время (E2E): {full_time:.3f} s")

        except FileNotFoundError:
            print('FileNotFoundError')
            pass
    
        del model
        del tokenizer
        del generated
        del outputs
        del streamer
        gc.collect()         
        torch.cuda.empty_cache()

    if __name__ == "__main__":
        main()
