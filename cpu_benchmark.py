from ultralytics import YOLO
import torch
import time
import os
import csv
import cv2
from pathlib import Path


def main():

    MODEL_PATH = r"D:\ERIC_PROJECT\runs\stage2_finetune\weights\best.pt"
    DATA_YAML = r"D:\ERIC_PROJECT\datasets\combined\data.yaml"

    OUTPUT_DIR = r"D:\ERIC_PROJECT\cpu_evaluation"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    IMAGE_SIZE = 640
    WARMUP = 10
    ITERATIONS = 100

    # Load model
    model = YOLO(MODEL_PATH)

    print("Model classes:", model.names)

    # CPU validation
    print("\nStarting CPU validation...")

    metrics = model.val(
        data=DATA_YAML,
        imgsz=IMAGE_SIZE,
        batch=16,
        device="cpu",
        workers=0,
        half=False,
        plots=True,
        project=OUTPUT_DIR,
        name="cpu_validation",
        exist_ok=True
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)

    print("\n========== CPU ACCURACY ==========")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"mAP50: {map50:.4f}")
    print(f"mAP50-95: {map5095:.4f}")

    # Load a validation image
    image_dir = Path(
        r"D:\ERIC_PROJECT\datasets\combined\images\val"
    )

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in extensions
    ]

    if not images:
        raise RuntimeError("No validation images found.")

    frame = cv2.imread(str(images[0]))

    if frame is None:
        raise RuntimeError("Could not read validation image.")

    # Warm-up
    print("\nWarming up CPU...")

    for _ in range(WARMUP):
        model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            device="cpu",
            half=False,
            verbose=False
        )

    # Benchmark
    print("Running CPU benchmark...")

    times = []

    for _ in range(ITERATIONS):

        start = time.perf_counter()

        model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            device="cpu",
            half=False,
            verbose=False
        )

        end = time.perf_counter()

        times.append((end - start) * 1000)

    latency = sum(times) / len(times)
    fps = 1000 / latency

    model_size = os.path.getsize(MODEL_PATH) / (1024 ** 2)

    print("\n========== CPU PERFORMANCE ==========")
    print(f"Latency: {latency:.2f} ms")
    print(f"FPS: {fps:.2f}")
    print(f"Checkpoint size: {model_size:.2f} MB")

    # Save results
    result = {
        "Model": "Custom YOLO CPU FP32",
        "Device": "CPU",
        "Precision_Mode": "FP32",
        "Precision": precision,
        "Recall": recall,
        "mAP50": map50,
        "mAP50-95": map5095,
        "Latency_ms": round(latency, 2),
        "FPS": round(fps, 2),
        "Checkpoint_Size_MB": round(model_size, 2)
    }

    csv_path = os.path.join(
        OUTPUT_DIR, "cpu_results.csv"
    )

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=result.keys()
        )
        writer.writeheader()
        writer.writerow(result)

    print("\nResults saved:", csv_path)
    print("\nCPU evaluation completed.")


if __name__ == "__main__":
    main()
