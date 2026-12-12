
from ultralytics import YOLO
import torch
import time
import os
import cv2

MODEL_PATH = r"D:\ERIC_PROJECT\runs\stage2_finetune\weights\best.pt"

model = YOLO(MODEL_PATH)

# Capture one fixed webcam frame
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Webcam could not be opened.")

ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Could not capture webcam frame.")

# Warm-up with FP16
for _ in range(20):
    model.predict(
        source=frame,
        imgsz=640,
        device=0,
        half=True,
        verbose=False
    )

torch.cuda.synchronize()

# Benchmark
times = []

for _ in range(100):
    start = time.perf_counter()

    model.predict(
        source=frame,
        imgsz=640,
        device=0,
        half=True,
        verbose=False
    )

    torch.cuda.synchronize()
    times.append((time.perf_counter() - start) * 1000)

avg_latency = sum(times) / len(times)

print("\n===== FP16 BENCHMARK =====")
print("Average latency:", round(avg_latency, 2), "ms")
print("Average FPS:", round(1000 / avg_latency, 2))
print("Original model size:",
      round(os.path.getsize(MODEL_PATH) / (1024**2), 2), "MB")
print("==========================")
