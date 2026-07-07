from ultralytics import YOLO
import os
import time
import psutil
import pandas as pd

# ----------------------------
# Models to Benchmark
# ----------------------------
models = [
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt"
]

# ----------------------------
# Read all images
# ----------------------------
image_folder = "images"

images = [
    os.path.join(image_folder, img)
    for img in os.listdir(image_folder)
    if img.lower().endswith((".jpg", ".jpeg", ".png"))
]

if len(images) == 0:
    print("No images found!")
    exit()

# ----------------------------
# Store benchmark results
# ----------------------------
benchmark_results = []

# ----------------------------
# Benchmark each model
# ----------------------------
for model_name in models:

    print("=" * 60)
    print(f"Benchmarking {model_name}")

    # Model Load Time
    load_start = time.perf_counter()
    model = YOLO(model_name)
    load_end = time.perf_counter()

    load_time = load_end - load_start

    # Warm-up
    model.predict(images[0], verbose=False)

    total_inference = 0

    cpu_before = psutil.cpu_percent(interval=1)
    ram_before = psutil.virtual_memory().percent

    # Benchmark every image
    for image in images:

        start = time.perf_counter()

        model.predict(
            source=image,
            verbose=False
        )

        end = time.perf_counter()

        total_inference += (end - start)

    cpu_after = psutil.cpu_percent(interval=1)
    ram_after = psutil.virtual_memory().percent

    avg_inference = total_inference / len(images)

    avg_fps = 1 / avg_inference

    benchmark_results.append({
        "Model": model_name,
        "Images": len(images),
        "Load Time (s)": round(load_time, 4),
        "Avg Inference (ms)": round(avg_inference * 1000, 2),
        "Avg FPS": round(avg_fps, 2),
        "CPU Before (%)": cpu_before,
        "CPU After (%)": cpu_after,
        "RAM Before (%)": ram_before,
        "RAM After (%)": ram_after
    })

    print(f"Average Inference : {avg_inference*1000:.2f} ms")
    print(f"Average FPS       : {avg_fps:.2f}")

# ----------------------------
# Save CSV
# ----------------------------
df = pd.DataFrame(benchmark_results)

os.makedirs("results", exist_ok=True)

output_file = "results/benchmark.csv"

df.to_csv(output_file, index=False)

print("\nBenchmark Complete!")
print(df)

print(f"\nResults saved to: {output_file}")