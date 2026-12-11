from ultralytics import YOLO
from multiprocessing import freeze_support

def main():
    model = YOLO(r"D:\ERIC_PROJECT\weights\yolo11n.pt")
    model.train(data=r"D:\ERIC_PROJECT\datasets\combined\data.yaml", epochs=10,  
       imgsz=416,
       batch=4,
       device=0,
       workers=2,
       freeze=10,
       amp=True,
       cache=False,
       patience=8,
       close_mosaic=5,
       project=r"D:\ERIC_PROJECT\runs",
       name="stage1_cool"
)
    
if __name__ == "__main__":
    freeze_support()
    main()