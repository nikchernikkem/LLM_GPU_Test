import time, threading
from threading import Thread
import pynvml
from typing import Dict

import torch


def monitor(interval: float = 0.2):
    """
    Асинхронный сбор средней загрузки и памяти GPU.
    Возвращает dict с сумматорами и stop() колбэком.
    """
    pynvml.nvmlInit()
    n = pynvml.nvmlDeviceGetCount()
    sums = [{"u":0.0,"c":0,"mu":0.0,"mt":0.0} for _ in range(n)]
    run = True
    def loop():
        while run:
            for i in range(n):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                sums[i]["u"] += util
                sums[i]["mu"] += mem.used/(1024*1024)
                sums[i]["mt"] = mem.total/(1024*1024)
                sums[i]["c"] += 1
            time.sleep(interval)
    t = threading.Thread(target=loop, daemon=True); t.start()
    return {"sums":sums, "stop": lambda: (locals().update({"run":False}))}

def avg(stats: Dict[int, Dict[str,float]]):
    """
    Усреднение показателей GPU.
    """
    out = {}
    for i, s in enumerate(stats["sums"]):
        c = max(1, s["c"])
        out[i] = {
            "avg_util_%": round(s["u"]/c,1),
            "avg_mem_used_MiB": round(s["mu"]/c,1),
            "mem_total_MiB": round(s["mt"],0),
            "avg_mem_used_%": round((s["mu"]/c)/s["mt"]*100,1) if s["mt"] else 0.0
        }
    return out

def _sync_all_gpus():
    """
    Барьер синхронизации для точных измерений времени.
    """
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)