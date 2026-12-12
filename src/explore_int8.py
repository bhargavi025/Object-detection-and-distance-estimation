from ultralytics import YOLO

MODEL_PATH = r"D:\ERIC_PROJECT\runs\stage2_finetune\weights\best.pt"
DATA_YAML = r"D:\ERIC_PROJECT\datasets\combined\data.yaml"

model = YOLO(MODEL_PATH)

int8_path = model.export(
    format="openvino",
    quantize=8,
    data=DATA_YAML,
    fraction=1.0,
    imgsz=640,
    device="cpu"
)

print("\nINT8 export completed!")
print("Exported model:", int8_path)
