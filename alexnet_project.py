"""
Project: AlexNet Architecture for Image Classification
Framework: PyTorch
Dataset: CIFAR-10
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
from torchsummary import summary
import torch.optim as optim
import matplotlib.pyplot as plt

# ====================== DEVICE ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using Device: {device}")

# ====================== MODEL ======================
model = models.alexnet(pretrained=True)
model.classifier[6] = nn.Linear(4096, 10)  # 10 classes for CIFAR-10
model = model.to(device)

print("\n=== AlexNet Model Architecture ===")
print(summary(model, (3, 227, 227)))

# ====================== DATA PREPROCESSING ======================
transform = transforms.Compose([
    transforms.Resize((227, 227)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])

# Load Dataset
train_dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = CIFAR10(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# ====================== TRAINING SETUP ======================
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

# ====================== TRAINING ======================
def train_model(epochs=5):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")

# ====================== EVALUATION ======================
def evaluate_model():
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f"\nFinal Test Accuracy: {accuracy:.2f}%")

# ====================== MAIN ======================
if __name__ == "__main__":
    print("\n=== Starting AlexNet Project Training ===\n")
    
    train_model(epochs=5)      # Change epochs as needed
    evaluate_model()
    
    # Save Model
    torch.save(model.state_dict(), 'alexnet_cifar10.pth')
    print("\n✅ Training Completed!")
    print("✅ Model Saved as 'alexnet_cifar10.pth'")