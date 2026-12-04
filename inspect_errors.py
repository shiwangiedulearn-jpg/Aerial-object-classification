
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from dataset import AerialDataset
from model import AerialModel


# Load test dataset
test_data = AerialDataset("data/test")

test_loader = DataLoader(
    test_data,
    batch_size=32,
    shuffle=False
)


# Load best CNN model
model = AerialModel()

model.load_state_dict(
    torch.load("aerial_cnn_best.pth", map_location="cpu")
)

model.eval()


# Collect misclassified drone images
wrong_images = []

with torch.no_grad():

    for labels, images in test_loader:

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        predictions = torch.argmax(outputs, dim=1)

        for i in range(len(labels)):

            actual = labels[i].item()
            predicted = predictions[i].item()

            # Actual Drone = 1, Predicted Bird = 0
            if actual == 1 and predicted == 0:

                wrong_images.append({
                    "image": images[i].clone(),
                    "confidence": probabilities[i][0].item(),
                    "drone_probability": probabilities[i][1].item()
                })


print("Misclassified drone images:", len(wrong_images))


# Display images in groups of 12
for start in range(0, len(wrong_images), 12):

    batch = wrong_images[start:start + 12]

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))

    for ax, item in zip(axes.flat, batch):

        image = item["image"].permute(1, 2, 0).numpy()

        ax.imshow(image)

        ax.set_title(
            f"Predicted: Bird\n"
            f"Bird: {item['confidence']:.1%} | "
            f"Drone: {item['drone_probability']:.1%}"
        )

        ax.axis("off")

    # Hide unused subplot spaces
    for ax in axes.flat[len(batch):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()
