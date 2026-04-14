import sys

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import DataLoader

sys.path.append("./data")
from dataset import FishDataset  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

train_dataset = FishDataset("./data", split="train", augment=True)
val_dataset = FishDataset("./data", split="val", augment=False)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

model = models.efficientnet_b0(weights="DEFAULT")
for param in model.parameters():
    param.requires_grad = False

num_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_features, 4)
model.to(device)

class_weights = torch.tensor([1.5, 1.2, 1.2, 1.4]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

best_val_acc = 0.0
best_model_path = "../model/fish_model_best.pth"

optimiser_p1 = optim.Adam(model.classifier[1].parameters(), lr=0.001)
scheduler_p1 = optim.lr_scheduler.StepLR(optimiser_p1, step_size=5, gamma=0.1)

PHASE1_EPOCHS = 26
PHASE2_EPOCHS = 15
p1_train_losses, p1_val_losses, p1_val_accuracies = [], [], []
p2_train_losses, p2_val_losses, p2_val_accuracies = [], [], []

for epoch in range(PHASE1_EPOCHS):
    model.train()
    train_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimiser_p1.zero_grad()
        loss.backward()
        optimiser_p1.step()
        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)
    p1_train_losses.append(avg_train_loss)
    model.eval()
    val_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            val_loss += criterion(outputs, labels).item()
            _, preds = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = correct / total
    p1_val_losses.append(avg_val_loss)
    p1_val_accuracies.append(val_accuracy)
    if val_accuracy > best_val_acc:
        best_val_acc = val_accuracy
        torch.save(model.state_dict(), best_model_path)
    scheduler_p1.step()

model.load_state_dict(torch.load(best_model_path, map_location=device))
for param in model.features[-3:].parameters():
    param.requires_grad = True

optimiser_p2 = optim.Adam(
    [
        {"params": model.features[-3:].parameters(), "lr": 1e-5},
        {"params": model.classifier[1].parameters(), "lr": 1e-4},
    ]
)
scheduler_p2 = optim.lr_scheduler.CosineAnnealingLR(optimiser_p2, T_max=10)

for epoch in range(PHASE2_EPOCHS):
    model.train()
    train_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimiser_p2.zero_grad()
        loss.backward()
        optimiser_p2.step()
        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)
    p2_train_losses.append(avg_train_loss)
    model.eval()
    val_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            val_loss += criterion(outputs, labels).item()
            _, preds = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = correct / total
    p2_val_losses.append(avg_val_loss)
    p2_val_accuracies.append(val_accuracy)
    if val_accuracy > best_val_acc:
        best_val_acc = val_accuracy
        torch.save(model.state_dict(), best_model_path)
    scheduler_p2.step()

all_train_losses = p1_train_losses + p2_train_losses
all_val_losses = p1_val_losses + p2_val_losses
all_val_accuracies = p1_val_accuracies + p2_val_accuracies
phase2_start = PHASE1_EPOCHS

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(all_train_losses, label="Train Loss", marker="o")
ax1.plot(all_val_losses, label="Val Loss", marker="s")
ax1.axvline(x=phase2_start, color="red", linestyle="--", label="Fine-tune start")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("Training & Validation Loss")
ax1.legend()
ax1.grid(True)

ax2.plot(all_val_accuracies, label="Val Accuracy", marker="o", color="green")
ax2.axvline(x=phase2_start, color="red", linestyle="--", label="Fine-tune start")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.set_title("Validation Accuracy")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig("training_results.png", dpi=150)
plt.show()
print("Saved training_results.png")
