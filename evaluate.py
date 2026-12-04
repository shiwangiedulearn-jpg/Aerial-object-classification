
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

from dataset import AerialDataset
from model import AerialModel


# Load test dataset
test_data = AerialDataset("data/test")

test_loader = DataLoader(
    test_data,
    batch_size=32,
    shuffle=False
)

print("Test images:", len(test_data))


# Load trained model
model = AerialModel()

model.load_state_dict(
    torch.load(
        "aerial_cnn_best.pth",
        map_location="cpu"
    )
)

model.eval()


# Predictions
actual_labels = []
predicted_labels = []

with torch.no_grad():

    for labels, images in test_loader:

        output = model(images)

        predicted = torch.argmax(output, dim=1)

        actual_labels.extend(labels.tolist())
        predicted_labels.extend(predicted.tolist())


# Calculate accuracy
accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")


# Classification report
print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=["Bird", "Drone"],
        zero_division=0
    )
)


# Confusion matrix
cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)


# Plot confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Bird", "Drone"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("CNN Confusion Matrix")
plt.show()
