import torch
from ultralytics import YOLO

# 1. 모델 로드
model = YOLO("yolo11s.pt")  # 또는 yolov11n.pt

model.train(
    data="coco8.yaml", 
    epochs=10, 
    imgsz=640, 
    device="xpu"
)