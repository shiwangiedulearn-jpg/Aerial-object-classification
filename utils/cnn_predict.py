
import torch
import numpy as np

from pathlib import Path
from PIL import Image

from model import AerialModel


# ==========================================
# MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "aerial_cnn_best.pth"

CLASS_NAMES = ["Bird", "Drone"]

DEVICE = torch.device("cpu")


# ==========================================
# LOAD TRAINED CNN MODEL
# ==========================================

def load_cnn_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"CNN model weights not found: {MODEL_PATH}"
        )

    model = AerialModel()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    return model


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize to training image dimensions
    image = image.resize((416, 416))

    # Convert image into NumPy array
    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Normalize pixel values between 0 and 1
    image_array = image_array / 255.0

    # Convert HWC to CHW
    image_array = np.transpose(
        image_array,
        (2, 0, 1)
    )

    # Convert NumPy array into PyTorch tensor
    image_tensor = torch.from_numpy(
        image_array
    ).float()

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor.to(DEVICE)


# ==========================================
# CNN PREDICTION
# ==========================================

def predict_cnn_image(model, image):

    # Preprocess uploaded image
    image_tensor = preprocess_image(image)

    # Generate prediction
    with torch.no_grad():

        output = model(image_tensor)

        # Convert logits into probabilities
        probabilities = torch.softmax(
            output,
            dim=1
        )

        # Find predicted class
        predicted_index = torch.argmax(
            probabilities,
            dim=1
        ).item()

    # Extract confidence scores
    confidence_scores = probabilities[0].tolist()

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = confidence_scores[predicted_index] * 100

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": {
            "Bird": confidence_scores[0] * 100,
            "Drone": confidence_scores[1] * 100
        }
    }
