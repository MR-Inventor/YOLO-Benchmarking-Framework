from ultralytics import YOLO
import time
import psutil
import pandas as pd

# -------------------------
# Model Loading Benchmark
# -------------------------
start_load = time.perf_counter()

model = YOLO("yolo11n.pt")

end_load = time.perf_counter()

load_time = end_load - start_load

# -------------------------
# CPU & RAM Before
# -------------------------
cpu_before = psutil.cpu_percent(interval=1)
ram_before = psutil.virtual_memory().percent

# -------------------------
# Inference Benchmark
# -------------------------
start_inf = time.perf_counter()

results = model.predict(
    source="images/test.jpg",
    save=True,
    verbose=False
)

end_inf = time.perf_counter()

inference_time = end_inf - start_inf

fps = 1 / inference_time

# -------------------------
# CPU & RAM After
# -------------------------
cpu_after = psutil.cpu_percent(interval=1)
ram_after = psutil.virtual_memory().percent

# -------------------------
# Print Results
# -------------------------
print(f"Model Load Time : {load_time:.4f} sec")
print(f"Inference Time : {inference_time*1000:.2f} ms")
print(f"FPS            : {fps:.2f}")
print(f"CPU Before     : {cpu_before}%")
print(f"CPU After      : {cpu_after}%")
print(f"RAM Before     : {ram_before}%")
print(f"RAM After      : {ram_after}%")

# -------------------------
# Save CSV
# -------------------------
data = {
    "Model": ["YOLO11n"],
    "Load Time (s)": [round(load_time, 4)],
    "Inference (ms)": [round(inference_time * 1000, 2)],
    "FPS": [round(fps, 2)],
    "CPU Before (%)": [cpu_before],
    "CPU After (%)": [cpu_after],
    "RAM Before (%)": [ram_before],
    "RAM After (%)": [ram_after]
}

df = pd.DataFrame(data)

df.to_csv("results/benchmark.csv", index=False)

print("\nBenchmark saved to results/benchmark.csv")