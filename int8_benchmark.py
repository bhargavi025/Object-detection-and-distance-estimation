
from ultralytics import YOLO

MODEL_PATH = r"D:\ERIC_PROJECT\runs\stage2_finetune\weights\best_int8_openvino_model"
DATA_YAML = r"D:\ERIC_PROJECT\datasets\combined\data.yaml"

model = YOLO(MODEL_PATH, task="detect")

metrics = model.val(
    data=DATA_YAML,
    imgsz=640,
    device="cpu"
)

print("\n===== INT8 VALIDATION RESULTS =====")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
