import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


# 1. Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# 2. MNIST Dataset
transform = transforms.ToTensor()

# Train Dataset 준비
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# Test Dataset 준비
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# CPU 실습을 위해 5000개만 사용
train_dataset = Subset(train_dataset, range(5000))

# CPU 실습을 위해 Test Images 1000개 사용
test_dataset = Subset(test_dataset, range(1000))

# Training / Validation 분할
train_size = int(len(train_dataset) * 0.8)
val_size = len(train_dataset) - train_size

train_dataset, val_dataset = random_split(
    train_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# Dataset 개수 확인
print(f"Training Dataset: {len(train_dataset)}")
print(f"Validation Dataset: {len(val_dataset)}")
print(f"Test Dataset: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 3.CNN Model
class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(1, 8, 3)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8 * 13 * 13, 10)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return(x)

# 4. Model / Loss / Optimizer
model = CNNModel().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# 5. Training History
epochs = 5

train_losses = []
train_accuracies = []

val_losses = []
val_accuracies = []

best_val_loss = float("inf")
best_epoch = 0
model_path = "best_model.pth"

for epoch in range(epochs):

    # 5.1 Training
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Loss accumulation
        running_loss += loss.item() * labels.size(0)

        # Accuracy calculation
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    # 5.2 Training results
    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_accuracy)

    # 5.3 Validation

    model.eval()

    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Forward
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Loss accumulation
            val_running_loss += loss.item() * labels.size(0)

            # Accuracy calculation
            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    # 5.4 Validation results
    val_epoch_loss = val_running_loss / val_total
    val_epoch_accuracy = 100 * val_correct / val_total

    val_losses.append(val_epoch_loss)
    val_accuracies.append(val_epoch_accuracy)

    # 5.5 Epoch results
    print(
        f"Epoch [{epoch + 1}/{epochs}], "
        f"Train Loss: {epoch_loss:.4f}, "
        f"Train Accuracy: {epoch_accuracy:.2f}%, "
        f"Val Loss: {val_epoch_loss:.4f}, "
        f"Val Accuracy: {val_epoch_accuracy:.2f}%"
    )

    # 5.6 Best Checkpoint
    if val_epoch_loss < best_val_loss:

        best_val_loss = val_epoch_loss
        best_epoch = epoch + 1

        torch.save(model.state_dict(), model_path)

        print("Best Model Saved!")

print("Training Completed!")

# Best Model Information
print(f"Best Epoch: {best_epoch}")
print(f"Best Validation Loss: {best_val_loss:.4f}")

# 6. Load Best Model
state_dict = torch.load(
    model_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)

print("Best Model Loaded!")

# 7. Test Mode
model.eval()

test_correct = 0
test_total = 0

# 8. Test Loop
with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward Pass
        outputs = model(images)

        # 예측 클래스
        predictions = outputs.argmax(dim=1)

        # 정답 개수 계산
        test_correct += (predictions == labels).sum().item()
        test_total += labels.size(0)

# 9. Test Accuracy 계산
test_accuracy = 100 * test_correct / test_total

print(f"Test Accuracy: {test_accuracy:.2f}%")
print(f"Correct: {test_correct}/{test_total}")

# 9. Prediction Visualization
model.eval()

# Test DataLoader에서 첫 번째 Batch 가져오기
images, labels = next(iter(test_loader))

# 모델이 사용하는 Device로 이미지 이동
images = images.to(device)

# CNN Prediction
with torch.no_grad():
    outputs = model(images)
    predictions = outputs.argmax(dim=1)

# Matplotlib 출력을 위해 CPU로 이동
images = images.cpu()
predictions = predictions.cpu()

# 이미지 5개를 가로로 배치
fig, axes = plt.subplots(1, 5, figsize=(12, 3))

for i in range(5):
    image = images[i].squeeze(0)

    axes[i].imshow(image, cmap="gray")

    pred = predictions[i].item()
    target = labels[i].item()

    axes[i].set_title(
        f"Pred: {pred}\nTrue: {target}",
        color="green" if pred == target else "red"
    )

    axes[i].axis("off")

# Predict Visualization
plt.tight_layout()

plt.savefig("mnist_prediction.png", dpi=150)
plt.close()

# 10. Training / Validation Visualization
epoch_list = range(1, epochs + 1)

plt.figure(figsize=(12, 5))

# Loss
plt.subplot(1, 2, 1)

plt.plot(
    epoch_list,
    train_losses,
    marker="o",
    color="blue",
    label="Training Loss"
)

plt.plot(
    epoch_list,
    val_losses,
    marker="o",
    color="orange",
    label="Validation Loss"
)

plt.title("Training / Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(epoch_list)
plt.legend()
plt.grid(True)

# Accuracy
plt.subplot(1, 2, 2)

plt.plot(
    epoch_list,
    train_accuracies,
    marker="o",
    color="blue",
    label="Training Accuracy"
)

plt.plot(
    epoch_list,
    val_accuracies,
    marker="o",
    color="orange",
    label="Validation Accuracy"
)

plt.title("Training / Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.xticks(epoch_list)
plt.ylim(0, 100)
plt.legend()
plt.grid(True)

# Save figure
plt.tight_layout()
plt.savefig("validation_history.png", dpi=150)
plt.close()