from ultralytics import YOLO
from multiprocessing import freeze_support

def main():

    model = YOLO(
        r"D:\ERIC_PROJECT\runs\stage1_cool\weights\best.pt"
    )

    model.train(
        data=r"D:\ERIC_PROJECT\datasets\combined\data.yaml",

        epochs=10,
        imgsz=416,
        batch=4,
        device=0,
        workers=2,

        freeze=0,       # Unfreeze all layers
        lr0=0.001,      # Lower learning rate

        amp=True,
        cache=False,
        patience=8,
        close_mosaic=5,

        project=r"D:\ERIC_PROJECT\runs",
        name="stage2_finetune"
    )

if __name__ == "__main__":
    freeze_support()
    main()
