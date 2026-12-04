
from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "runs" / "detect" /
    "bird_drone_yolov8n" / "weights" / "best.pt"
)


def load_yolo_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model weights not found: {MODEL_PATH}"
        )

    model = YOLO(str(MODEL_PATH))
    return model


def predict_yolo_image(model, image, confidence=0.25):

    # Convert uploaded image to RGB NumPy array
    image = image.convert("RGB")
    image_array = np.array(image)

    # Run object detection
    results = model.predict(
        source=image_array,
        conf=confidence,
        device="cpu",
        verbose=False
    )

    result = results[0]

    # Get annotated image
    annotated_image = result.plot()
    annotated_image = cv2.cvtColor(
        annotated_image, cv2.COLOR_BGR2RGB
    )

    # Extract detection details
    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        class_name = result.names[class_id]
        confidence_score = float(box.conf[0].item()) * 100

        coordinates = box.xyxy[0].tolist()

        detections.append({
            "class": class_name,
            "confidence": confidence_score,
            "box": coordinates
        })

    # Count detected objects
    object_counts = {}

    for detection in detections:
        class_name = detection["class"]
        object_counts[class_name] = (
            object_counts.get(class_name, 0) + 1
        )

    return {
        "annotated_image": annotated_image,
        "detections": detections,
        "object_counts": object_counts,
        "total_objects": len(detections)
    }
