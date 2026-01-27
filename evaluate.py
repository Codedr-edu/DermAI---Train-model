import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import pandas as pd  # Thêm pandas để lưu bảng biểu
import os

# =========================
# CONFIG
# =========================
TEST_DIR = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\DermAI_Final_Clean\test"
MODEL_PATH = "best_convnext_weighted.pth"
IMG_SIZE = 300
BATCH_SIZE = 64
NUM_WORKERS = 0   
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 35  

# =========================
# MODEL BUILDER
# =========================
def build_model():
    # Sử dụng ConvNeXt Tiny đúng với kiến trúc bạn đã train
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    
    in_f = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Linear(in_f, 512),
        nn.LayerNorm(512),
        nn.GELU(),
        nn.Dropout(0.4),
        nn.Linear(512, NUM_CLASSES)
    )
    return model

# =========================
# DATA PREPARATION
# =========================
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("🔹 Loading test data...")
test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
class_names = test_dataset.classes

# =========================
# LOAD MODEL
# =========================
print(f"🔹 Loading model to {DEVICE}...")
model = build_model()
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
# Load weight từ key 'model' như trong code cũ của bạn
model.load_state_dict(checkpoint['model'])
model.to(DEVICE)
model.eval()

# =========================
# INFERENCE
# =========================
print("🔹 Running inference...")
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

y_pred = np.array(all_preds)
y_true = np.array(all_labels)

# =========================
# 1. SAVE CLASSIFICATION REPORT
# =========================
print("\n📊 Saving Classification Report...")
# Tạo report dạng dictionary để lưu vào DataFrame
report_dict = classification_report(y_true, y_pred, target_names=class_names, digits=4, output_dict=True)
df_report = pd.DataFrame(report_dict).transpose()

# Lưu thành CSV
df_report.to_csv("classification_report.csv", index=True)
# Lưu thành file Text để xem nhanh
with open("classification_report.txt", "w", encoding="utf-8") as f:
    f.write(classification_report(y_true, y_pred, target_names=class_names, digits=4))

print("✅ Saved: classification_report.csv & .txt")

# =========================
# 2. SAVE CONFUSION MATRIX (PNG)
# =========================
print("📊 Saving Confusion Matrix...")
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(18, 15)) # Tăng kích thước vì có 35 classes
sns.heatmap(
    cm, 
    annot=False, # Để False vì 35 class số sẽ rất khít, khó nhìn
    cmap="Blues", 
    xticklabels=class_names, 
    yticklabels=class_names
)
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.title("Confusion Matrix - ConvNeXt Tiny", fontsize=15)
plt.xticks(rotation=90) # Xoay tên class 90 độ cho dễ đọc
plt.tight_layout()

# Lưu ảnh chất lượng cao
plt.savefig("confusion_matrix.png", dpi=300)
print("✅ Saved: confusion_matrix.png")

plt.show() # Hiển thị cuối cùng