
import time
import torch
from ultralytics import YOLO
import cv2

MODEL_PATH = r"D:\ERIC_PROJECT\runs\stage2_finetune\weights\best.pt"

# Load model on CPU
model = YOLO(MODEL_PATH)

# Capture one webcam frame
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Could not capture webcam frame.")

# Warm-up
for _ in range(10):
    model.predict(
        source=frame,
        imgsz=640,
        device="cpu",
        verbose=False
    )

# Benchmark
runs = 100
start = time.perf_counter()

for _ in range(runs):
    model.predict(
        source=frame,
        imgsz=640,
        device="cpu",
        verbose=False
    )

end = time.perf_counter()

avg_latency = ((end - start) / runs) * 1000
fps = 1000 / avg_latency

print("\n===== CPU BENCHMARK =====")
print(f"Average latency: {avg_latency:.2f} ms")
print(f"CPU FPS: {fps:.2f}")
