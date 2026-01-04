import psutil
import time
import os

pid = os.getpid()          # current python process
p = psutil.Process(pid)

p.cpu_percent(None)        # warm-up (IMPORTANT)
time.sleep(0.2)

cpu = p.cpu_percent(None)  # CPU %
mem = p.memory_info().rss / (1024**2)  # MB

print(f"pid={pid} cpu%={cpu} memMB={round(mem, 2)}")
