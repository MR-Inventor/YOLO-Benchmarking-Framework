from ultralytics import YOLO
import os
import time
import statistics
import psutil
import pandas as pd
import platform

# ==========================================================
# SETTINGS
# ==========================================================

MODELS = [
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
]

IMAGE_FOLDER = "images"

SAVE_RESULTS = "results"

CONFIDENCE = 0.25

# Number of warmup runs (not measured)
WARMUP = 3

# Number of benchmark runs per image
RUNS_PER_IMAGE = 5

# ==========================================================
# SYSTEM INFORMATION
# ==========================================================

print("=" * 60)
print("SYSTEM INFORMATION")
print("=" * 60)

print("OS :", platform.system(), platform.release())
print("Python :", platform.python_version())
print("Processor :", platform.processor())

print()

# ==========================================================
# IMAGE LIST
# ==========================================================

images = []

for file in os.listdir(IMAGE_FOLDER):

    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        images.append(os.path.join(IMAGE_FOLDER, file))

if len(images) == 0:
    raise Exception("No images found inside images folder.")

print(f"Images Found : {len(images)}")
print()

# ==========================================================
# RESULT STORAGE
# ==========================================================

results_list = []

# ==========================================================
# BENCHMARK LOOP
# ==========================================================

for model_path in MODELS:

    print("=" * 60)
    print("Benchmarking :", model_path)
    print("=" * 60)

    # -------------------------------
    # Model Loading
    # -------------------------------

    load_start = time.perf_counter()

    model = YOLO(model_path)

    load_end = time.perf_counter()

    load_time = load_end - load_start

    # -------------------------------
    # Model Information
    # -------------------------------

    model_size = os.path.getsize(model_path) / (1024 * 1024)

    parameters = sum(p.numel() for p in model.model.parameters())

    # -------------------------------
    # Warmup
    # -------------------------------

    for _ in range(WARMUP):
        model.predict(
            images[0],
            conf=CONFIDENCE,
            verbose=False
        )

    # -------------------------------
    # CPU / RAM Before
    # -------------------------------

    cpu_before = psutil.cpu_percent(interval=1)

    ram_before = psutil.virtual_memory().percent

    inference_times = []

    # -------------------------------
    # Benchmark
    # -------------------------------

    for image in images:

        for _ in range(RUNS_PER_IMAGE):

            start = time.perf_counter()

            model.predict(
                source=image,
                conf=CONFIDENCE,
                verbose=False
            )

            end = time.perf_counter()

            inference_times.append(end - start)

    # -------------------------------
    # CPU / RAM After
    # -------------------------------

    cpu_after = psutil.cpu_percent(interval=1)

    ram_after = psutil.virtual_memory().percent

    # -------------------------------
    # Statistics
    # -------------------------------

    avg_time = statistics.mean(inference_times)

    min_time = min(inference_times)

    max_time = max(inference_times)

    std_time = statistics.stdev(inference_times)

    avg_fps = 1 / avg_time

    # -------------------------------
    # Print
    # -------------------------------

    print(f"Load Time           : {load_time:.4f} sec")
    print(f"Model Size          : {model_size:.2f} MB")
    print(f"Parameters          : {parameters:,}")

    print()

    print(f"Average Inference   : {avg_time*1000:.2f} ms")
    print(f"Minimum Inference   : {min_time*1000:.2f} ms")
    print(f"Maximum Inference   : {max_time*1000:.2f} ms")
    print(f"Std Deviation       : {std_time*1000:.2f} ms")
    print(f"Average FPS         : {avg_fps:.2f}")

    print()

    print(f"CPU Before          : {cpu_before}%")
    print(f"CPU After           : {cpu_after}%")

    print(f"RAM Before          : {ram_before}%")
    print(f"RAM After           : {ram_after}%")

    print()

    # -------------------------------
    # Save Row
    # -------------------------------

    results_list.append({

        "Model": model_path,

        "Images": len(images),

        "Runs / Image": RUNS_PER_IMAGE,

        "Load Time (s)": round(load_time,4),

        "Model Size (MB)": round(model_size,2),

        "Parameters": parameters,

        "Avg Inference (ms)": round(avg_time*1000,2),

        "Min Inference (ms)": round(min_time*1000,2),

        "Max Inference (ms)": round(max_time*1000,2),

        "Std Dev (ms)": round(std_time*1000,2),

        "Avg FPS": round(avg_fps,2),

        "CPU Before (%)": cpu_before,

        "CPU After (%)": cpu_after,

        "RAM Before (%)": ram_before,

        "RAM After (%)": ram_after

    })

# ==========================================================
# SAVE CSV
# ==========================================================

os.makedirs(SAVE_RESULTS, exist_ok=True)

df = pd.DataFrame(results_list)

csv_path = os.path.join(SAVE_RESULTS, "professional_benchmark.csv")

df.to_csv(csv_path, index=False)

print("=" * 60)
print("BENCHMARK COMPLETE")
print("=" * 60)

print(df)

print()

print("CSV Saved :", csv_path)