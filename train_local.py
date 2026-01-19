import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import numpy as np
import time
from datetime import timedelta
from tqdm import tqdm

# ===============================
# Hàm tính Class Weights (thay thế scikit-learn)
# ===============================
def compute_class_weight_balanced(labels):
    """
    Tính balanced class weights mà không cần scikit-learn
    weight_i = n_samples / (n_classes * n_samples_i)
    """
    labels = np.array(labels)
    classes, counts = np.unique(labels, return_counts=True)
    n_samples = len(labels)
    n_classes = len(classes)
    
    weights = n_samples / (n_classes * counts)
    return weights

# ===============================
# 1. Cấu hình & Thiết bịb
# ===============================
TRAIN_DIR = r"c:\Users\anhhu\Desktop\DermAI - NewModel training\DermAI - dataset\processed\train"
VAL_DIR   = r"c:\Users\anhhu\Desktop\DermAI - NewModel training\DermAI - dataset\processed\val"
MODEL_SAVE_PATH = "best_model.pth"

IMG_SIZE = 300
BATCH_SIZE = 128 # Giảm xuống 32 để tránh lỗi tràn bộ nhớ (OOM) trên Windows
EPOCHS = 100
LEARNING_RATE = 1e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Đang chạy trên thiết bị: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ===============================
# 2. Data Augmentation & Loading
# ===============================
# PyTorch dùng Transforms để xử lý ảnh
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # Chuẩn hóa theo ImageNet
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)

# DataLoader: num_workers=0 trên Windows thường ổn định hơn để tránh lỗi multiprocessing
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

num_classes = len(train_dataset.classes)
print(f"Tìm thấy {num_classes} lớp: {train_dataset.classes}")

# Tính Class Weights
labels = train_dataset.targets
weights = compute_class_weight_balanced(labels)
class_weights = torch.tensor(weights, dtype=torch.float).to(device)

# ===============================
# 3. Định nghĩa Model (EfficientNetV2-S)
# ===============================
model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)

# Đóng băng các lớp pre-trained (giống base_model.trainable = False)
for param in model.parameters():
    param.requires_grad = False

# Thay đổi phần Head (Phân loại) theo yêu cầu complex head
# Tìm số features từ classifier layer
num_ftrs = None
for layer in model.classifier:
    if isinstance(layer, nn.Linear):
        num_ftrs = layer.in_features
        break

model.classifier = nn.Sequential(
    nn.Linear(num_ftrs, 256),
    nn.ReLU(),
    nn.BatchNorm1d(256),
    nn.Linear(256, num_classes)
)

model = model.to(device)

# ===============================
# 4. Loss & Optimizer
# ===============================
# Focal Loss tự chế cho PyTorch
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, weight=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.ce = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.1)

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * ce_loss
        return focal_loss

criterion = FocalLoss(weight=class_weights)
optimizer = optim.AdamW(model.classifier.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ===============================
# 5. Training Loop
# ===============================
def train_model():
    best_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    epoch_times = []  # Track thời gian từng epoch để predict ETA chính xác

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        model.train()
        running_loss, correct = 0.0, 0
        
        # Progress bar cho training
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)
        for inputs, labels in train_pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data)
            
            train_pbar.set_postfix({'loss': running_loss / (len(train_dataset))})
        
        scheduler.step()
        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = correct.double() / len(train_dataset)

        # Progress bar cho validation
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]", leave=False)
        val_loss, val_correct = 0.0, 0
        model.eval()
        with torch.no_grad():
            for inputs, labels in val_pbar:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels.data)
                val_pbar.set_postfix({'loss': val_loss / (len(val_dataset))})

        val_epoch_loss = val_loss / len(val_dataset)
        val_epoch_acc = val_correct.double() / len(val_dataset)
        
        history['train_loss'].append(epoch_loss)
        history['val_loss'].append(val_epoch_loss)
        history['train_acc'].append(epoch_acc.cpu().item())
        history['val_acc'].append(val_epoch_acc.cpu().item())

        # Tính thời gian
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        avg_epoch_time = np.mean(epoch_times)
        remaining_epochs = EPOCHS - (epoch + 1)
        eta_seconds = avg_epoch_time * remaining_epochs
        eta_str = str(timedelta(seconds=int(eta_seconds)))

        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            status = "✓ [SAVED]"
        else:
            status = ""

        print(f"Epoch {epoch+1}/{EPOCHS} | TL: {epoch_loss:.4f} TA: {epoch_acc:.4f} | VL: {val_epoch_loss:.4f} VA: {val_epoch_acc:.4f} | ⏱️ {epoch_time:.1f}s | ⏳ ETA: {eta_str} {status}")

    total_time = sum(epoch_times)
    print(f"\n{'='*90}")
    print(f"✅ Training xong! Tổng thời gian: {str(timedelta(seconds=int(total_time)))}")
    print(f"{'='*90}\n")
    return history

if __name__ == "__main__":
    print("\n🚀 Bắt đầu huấn luyện trên PyTorch...")
    history = train_model()
    
    print("\n" + "="*80)
    print("📊 KẾT QUẢ HUẤN LUYỆN")
    print("="*80)
    print(f"{'Epoch':<8} {'Train Loss':<15} {'Train Acc':<15} {'Val Loss':<15} {'Val Acc':<15}")
    print("-"*80)
    for i in range(len(history['train_loss'])):
        print(f"{i+1:<8} {history['train_loss'][i]:<15.4f} {history['train_acc'][i]:<15.4f} {history['val_loss'][i]:<15.4f} {history['val_acc'][i]:<15.4f}")
    print("="*80)
    
    # Vẽ biểu đồ
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend(); plt.title('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.legend(); plt.title('Accuracy')
    plt.show()
