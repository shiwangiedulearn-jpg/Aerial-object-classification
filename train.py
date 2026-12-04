from dataset import AerialDataset
from model import AerialModel
from torch.utils.data import DataLoader
import torch
import os

train_data = AerialDataset("data/train")
valid_data = AerialDataset("data/valid")
train_loader= DataLoader(
    train_data, 
    batch_size=32, 
    shuffle=True
    )
valid_loader= DataLoader(
    valid_data,
    batch_size=32,
    shuffle= False
)
print(len(train_data))
print(len(valid_data))

model= AerialModel()
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epochs= 10


best_accuracy = 0.0
model_save_path = "aerial_cnn_best.pth"
if os.path.exists(model_save_path):  #If an old aerial_cnn_best.pth file exists, this removes it before starting the new training run
    os.remove(model_save_path)

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for batch in train_loader:

        labels, images = batch

        optimizer.zero_grad()
        output = model(images)

        loss_value = criterion(output, labels)
        total_loss += loss_value.item()

        loss_value.backward()
        optimizer.step()

    avg_loss = total_loss / len(train_loader)

    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

    # Validation
    model.eval()

    correct = 0
    total = 0
    val_loss = 0

    with torch.no_grad():

        for batch in valid_loader:

            labels, images = batch

            output = model(images)

            predicted = torch.argmax(output, dim=1)

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            val_loss += criterion(output, labels).item()

    accuracy = (correct / total) * 100

    avg_val_loss = val_loss / len(valid_loader)

    # Save best model
    if accuracy > best_accuracy:

        best_accuracy = accuracy

        torch.save(model.state_dict(), model_save_path)

        print("Best model saved!")

    print(f"Validation Loss: {avg_val_loss:.4f}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Best Accuracy So Far: {best_accuracy:.2f}%")
