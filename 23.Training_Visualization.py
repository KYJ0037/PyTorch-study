import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# 1. Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# 2. MNIST Dataset
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# CPU 실습을 위해 5000개만 사용
train_dataset = Subset(train_dataset, range(5000))

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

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

# 5. Training
epochs = 5

train_losses = []
train_accuracies = []

model.train()

for epoch in range(epochs):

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

        # Loss accumulation, Batch 단위 Loss 누적
        running_loss += loss.item() * labels.size(0)

        # Accuracy calculation
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    # Epoch results, Epoch 단위 평균 Loss 계산
    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    # Training history 저장
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_accuracy)

    print(
        f"Epoch [{epoch + 1}/{epochs}], "
        f"Loss: {epoch_loss:.4f}, "
        f"Accuracy: {epoch_accuracy:.2f}%"
    )

# 6. 학습 종료
print("Training Completed!")

# 7. Test Dataset 준비
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# CPU 실습을 위해 Test Images 1000개 사용
test_dataset = Subset(test_dataset, range(1000))

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

# 8. Evaluation Mode
model.eval()

test_correct = 0
test_total = 0

# 9. Test Loop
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

# 10. Test Accuracy 계산
test_accuracy = 100 * test_correct / test_total

print(f"Test Accuracy: {test_accuracy:.2f}%")
print(f"Correct: {test_correct}/{test_total}")


# 11. Prediction Visualization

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

# Training history visualization
epoch_list = range(1, epochs + 1)

plt.figure(figsize=(12, 5))

# Training Loss
plt.subplot(1, 2, 1)
plt.plot(
    epoch_list,
    train_losses,
    marker="o",
    color="blue"
)

plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(epoch_list)
plt.grid(True)

# Training Accuracy
plt.subplot(1, 2, 2)
plt.plot(
    epoch_list,
    train_accuracies,
    marker="o",
    color="green"
)

plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.xticks(epoch_list)
plt.ylim(0, 100)
plt.grid(True)

# Save figure
plt.tight_layout()
plt.savefig("training_history.png", dpi=150)
plt.close()