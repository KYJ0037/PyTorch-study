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
epochs = 2

model.train()

for epoch in range(epochs):

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward
        outputs = model(images)

        # Loss
        loss = criterion(outputs, labels)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Loss 누적
        total_loss += loss.item() * images.size(0)

        # Accuracy 계산
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{epochs}]"
        f"Loss: {avg_loss:.4f}"
        f"Train Accuracy: {accuracy:.2f}%"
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

plt.tight_layout()

plt.savefig("mnist_prediction.png", dpi=150)
plt.close()