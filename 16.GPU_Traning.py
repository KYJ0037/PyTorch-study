import torch
import torch.nn as nn
import torch.optim as optim


# 1. Device 설정
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# 2. Model 정의
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)


# 3. Dataset
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = torch.tensor([[2.0], [4.0], [6.0], [8.0]])


# 4. Model과 Tensor를 GPU로 이동
model = MyModel().to(device)

x = x.to(device)
y = y.to(device)

print("Model device:", model.linear.weight.device)
print("Input device:", x.device)


# 5. Loss / Optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)


# 6. Training
model.train()

for epoch in range(1000):

    prediction = model(x)
    loss = criterion(prediction, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


# 7. Inference
model.eval()

new_x = torch.tensor([[5.0]]).to(device)

with torch.no_grad():
    prediction = model(new_x)


# 8. 결과 확인
print("Prediction:", prediction.item())
print("Weight:", model.linear.weight.item())
print("Bias:", model.linear.bias.item())
print("Prediction device:", prediction.device)
