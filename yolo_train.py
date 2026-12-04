
from ultralytics import YOLO
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "yolo_dataset" / "data.yaml"

# Load pretrained YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Train the model
results = model.train(
    data=str(DATA_YAML),
    epochs=10,
    imgsz=416,
    batch=4,
    device="cpu",
    workers=0,
    patience=5,
    project=str(BASE_DIR / "runs" / "detect"),
    name="bird_drone_yolov8n",
    exist_ok=True,
    plots=True
)

# Load the best trained weights
best_model_path = (
    BASE_DIR / "runs" / "detect" /
    "bird_drone_yolov8n" / "weights" / "best.pt"
)

best_model = YOLO(str(best_model_path))

# Evaluate on the test dataset
test_results = best_model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=416,
    batch=4,
    device="cpu",
    workers=0,
    plots=True
)

print("\nYOLO training and testing completed!")
print("Best model saved at:", best_model_path)
print("Test mAP50:", test_results.box.map50)
print("Test mAP50-95:", test_results.box.map)
