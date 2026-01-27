import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from collections import Counter

# =========================================================
# 1. CONFIG
# =========================================================
TRAIN_DIR = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\DermAI_Final_Clean\train"
VAL_DIR   = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\DermAI_Final_Clean\val"

IMG_SIZE = 300
BATCH_SIZE = 8
ACCUM_STEPS = 4           # effective batch = 32
EPOCHS = 120
FREEZE_EPOCHS = 5         # Giảm freeze xuống để backbone sớm thích nghi với ảnh da
WARMUP_EPOCHS = 5         # Thêm warmup để ổn định ban đầu
PATIENCE = 15             # Dừng nếu Val Acc không tăng sau 15 epoch

LR_HEAD = 1e-4            # Tốc độ học cho phần classifier
LR_BACKBONE = 1e-5        # Tốc độ học cực thấp cho backbone khi unfreeze
WEIGHT_DECAY = 0.05       # Tăng nhẹ để chống overfitting tốt hơn cho ConvNeXt
NUM_WORKERS = 0           # Windows-safe nếu có main guard
BEST_MODEL_PATH = "best_convnext_weighted.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔹 Device: {DEVICE}")

# =========================================================
# 2. TRANSFORMS & DATA (Đã cập nhật ở bước trước)
# =========================================================
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(90),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.4),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=15),
    transforms.RandomAutocontrast(p=0.2),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# =========================================================
# 3. FOCAL LOSS WITH WEIGHTS
# =========================================================
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.1, reduction='none')
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss)
        return focal_loss.mean()

# =========================================================
# 4. EARLY STOPPING
# =========================================================
class EarlyStopping:
    def __init__(self, patience=15, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_acc = 0
        self.early_stop = False

    def __call__(self, val_acc):
        if val_acc > self.best_acc + self.min_delta:
            self.best_acc = val_acc
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

# =========================================================
# 4. TRAIN / VAL FUNCTIONS
# =========================================================
def train_epoch(model, loader, criterion, optimizer, scaler, epoch):
    model.train()
    optimizer.zero_grad()
    total_loss, correct, total = 0, 0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch}", ncols=110)

    for i, (x, y) in enumerate(pbar):
        x, y = x.to(DEVICE), y.to(DEVICE)
        with autocast():
            out = model(x)
            loss = criterion(out, y) / ACCUM_STEPS

        scaler.scale(loss).backward()

        if (i + 1) % ACCUM_STEPS == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * ACCUM_STEPS * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
        
        pbar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total:.4f}")

    return total_loss/total, correct/total

@torch.no_grad()
def validate(model, loader, criterion, val_ds_len):
    model.eval()
    loss_sum, correct = 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        loss = criterion(out, y)
        loss_sum += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
    return loss_sum/val_ds_len, correct/val_ds_len

# =========================================================
# 5. MAIN EXECUTION
# =========================================================
if __name__ == '__main__':
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_ds   = datasets.ImageFolder(VAL_DIR,   transform=val_tf)
    num_classes = len(train_ds.classes)
    
    print(f"🔹 Classes: {num_classes}")

    # Công thức tính trọng số mượt hơn (Square Root)
    targets = train_ds.targets
    class_counts = Counter(targets)
    counts = [class_counts[i] for i in range(num_classes)]
    weights = torch.tensor([1.0 / (c ** 0.5) for c in counts], dtype=torch.float)
    weights = weights / weights.sum() * num_classes
    weights = weights.to(DEVICE)
    print(f"✅ Class Weights (Smooth) initialized.")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, 
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    criterion = FocalLoss(weight=weights).to(DEVICE)

    # Model: ConvNeXt Tiny
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    in_f = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Linear(in_f, 512),
        nn.LayerNorm(512),
        nn.GELU(),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes)
    )
    model = model.to(DEVICE)

    # Initial Freeze
    for p in model.features.parameters():
        p.requires_grad = False

    # Optimizer với LR cao cho head
    optimizer = optim.AdamW(model.parameters(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    
    # Scheduler: Cosine với Warmup
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        return 0.5 * (1 + math.cos(math.pi * (epoch - WARMUP_EPOCHS) / (EPOCHS - WARMUP_EPOCHS)))
    
    # Dùng CosineAnnealing đơn giản hơn (hoặc dùng LambdaLR nếu muốn warmup phức tạp)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = GradScaler()

    import math
    import time

    def format_time(seconds):
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        if h > 0:
            return f"{h}h {m}m {s}s"
        return f"{m}m {s}s"

    best_acc = 0.0
    early_stopping = EarlyStopping(patience=PATIENCE)
    start_time = time.time()
    print("🚀 Starting Training with Optimized Parameters...")

    for epoch in range(1, EPOCHS + 1):
        # Unfreeze backbone và áp dụng Differential LR
        if epoch == FREEZE_EPOCHS + 1:
            for p in model.features.parameters():
                p.requires_grad = True
            
            optimizer = optim.AdamW([
                {'params': model.features.parameters(), 'lr': LR_BACKBONE},
                {'params': model.classifier.parameters(), 'lr': LR_HEAD}
            ], weight_decay=WEIGHT_DECAY)
            
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(EPOCHS - FREEZE_EPOCHS))
            print(f"\n🔓 Backbone unfrozen - Differential LR: Backbone={LR_BACKBONE}, Head={LR_HEAD}")

        epoch_start = time.time()
        tl, ta = train_epoch(model, train_loader, criterion, optimizer, scaler, epoch)
        vl, va = validate(model, val_loader, criterion, len(val_ds))
        scheduler.step()

        # Tính toán thời gian
        elapsed_total = time.time() - start_time
        avg_epoch_time = elapsed_total / epoch
        remaining_epochs = EPOCHS - epoch
        eta_seconds = avg_epoch_time * remaining_epochs
        
        status = ""
        if va > best_acc:
            best_acc = va
            torch.save({
                "model": model.state_dict(),
                "classes": train_ds.classes,
                "weights": weights.cpu()
            }, BEST_MODEL_PATH)
            status = "⭐ (Best saved)"

        print(f"📊 Epoch {epoch:02d}/{EPOCHS}:")
        print(f"   Train Loss: {tl:.4f} | Acc: {ta:.4f}")
        print(f"   Val   Loss: {vl:.4f} | Acc: {va:.4f} {status}")
        print(f"⏱️  Elapsed: {format_time(elapsed_total)} | ETA: {format_time(eta_seconds)}")
        
        if early_stopping(va):
            print(f"\n🛑 Early stopping triggered at epoch {epoch}. Model hasn't improved in {PATIENCE} epochs.")
            break
            
        print("-" * 60)

    print(f"\n✅ Training complete. Best Accuracy: {best_acc:.4f} | Total Time: {format_time(time.time() - start_time)}")

