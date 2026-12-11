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

    OUTPUT_DIR = r"D:\ERIC_PROJECT\fp16_evaluation"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    IMAGE_SIZE = 640
    DEVICE = 0

    WARMUP = 20
    ITERATIONS = 100

    # GPU check
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("GPU:", torch.cuda.get_device_name(0))

    # Load model
    model = YOLO(MODEL_PATH)

    print("Model classes:", model.names)
    print("Model parameters:", sum(p.numel() for p in model.model.parameters()))

    # Validate model
    print("\nStarting FP16 validation...")

    metrics = model.val(
        data=DATA_YAML,
        imgsz=IMAGE_SIZE,
        batch=16,
        device=DEVICE,
        half=True,
        workers=0,
        plots=True,
        project=OUTPUT_DIR,
        name="fp16_validation",
        exist_ok=True
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)

    print("\n========== FP16 ACCURACY ==========")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"mAP50: {map50:.4f}")
    print(f"mAP50-95: {map5095:.4f}")

    # Select a validation image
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
    for _ in range(WARMUP):
        model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            half=True,
            verbose=False
        )

    torch.cuda.synchronize()

    # Benchmark
    times = []

    for _ in range(ITERATIONS):

        start = time.perf_counter()

        model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            half=True,
            verbose=False
        )

        torch.cuda.synchronize()

        times.append(
            (time.perf_counter() - start) * 1000
        )

    latency = sum(times) / len(times)
    fps = 1000 / latency

    model_size = os.path.getsize(MODEL_PATH) / (1024 ** 2)

    print("\n========== FP16 PERFORMANCE ==========")
    print(f"Latency: {latency:.2f} ms")
    print(f"FPS: {fps:.2f}")
    print(f"Checkpoint size: {model_size:.2f} MB")

    # Save results
    result = {
        "Model": "Custom YOLOv8 FP16",
        "Device": torch.cuda.get_device_name(0),
        "Precision_Mode": "FP16",
        "Precision": precision,
        "Recall": recall,
        "mAP50": map50,
        "mAP50-95": map5095,
        "Latency_ms": round(latency, 2),
        "FPS": round(fps, 2),
        "Checkpoint_Size_MB": round(model_size, 2)
    }

    csv_path = os.path.join(
        OUTPUT_DIR, "fp16_results.csv"
    )

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=result.keys()
        )
        writer.writeheader()
        writer.writerow(result)

    print("\nResults saved:", csv_path)
    print("\nFP16 evaluation completed.")


if __name__ == "__main__":
    main()
