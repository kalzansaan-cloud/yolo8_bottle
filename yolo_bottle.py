from pathlib import Path

import torch
from ultralytics import YOLO


DATA_FILE = "data_small.yaml" if Path("data_small.yaml").exists() else "data.yaml"
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Загружаем модель YOLOv8 small.
model = YOLO("yolov8s.pt")

# Обучаем модель. Если CUDA станет доступна, обучение автоматически пойдет на GPU.
model.train(
    data=DATA_FILE,
    epochs=30,
    imgsz=640,
    batch=16 if DEVICE == 0 else 8,
    device=DEVICE,
    augment=True,
    name="bottle_6classes_v30",
    save=True,
    save_period=10,
    val=True,
    plots=True,
)
