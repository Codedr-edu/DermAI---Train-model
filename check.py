import os
import hashlib
import random
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from sklearn.cluster import DBSCAN
from sklearn.model_selection import train_test_split


# =========================
# CONFIG
# =========================
DATASET_DIR = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\balanced_dataset\balanced_dataset"
OUTPUT_DIR = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\clean_dataset"

IMG_SIZE = 300
EMBED_SUBSET = 15000       # số ảnh dùng để detect near-duplicate
DBSCAN_EPS = 0.05          # càng nhỏ càng chặt

TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# UTILS
# =========================
def collect_images(dataset_dir):
    paths, labels = [], []
    for cls in os.listdir(dataset_dir):
        cls_dir = os.path.join(dataset_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        for f in os.listdir(cls_dir):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(cls_dir, f))
                labels.append(cls)
    return paths, labels


def hash_image(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


# =========================
# STEP 1: LOAD DATA
# =========================
print("📂 Collecting images...")
image_paths, labels = collect_images(DATASET_DIR)
print(f"Total images: {len(image_paths)}")
print(f"Total classes: {len(set(labels))}")


# =========================
# STEP 2: EXACT DUPLICATE CHECK
# =========================
print("\n🔴 Checking exact duplicates (MD5)...")
hash_map = defaultdict(list)

for p in tqdm(image_paths):
    hash_map[hash_image(p)].append(p)

exact_dupes = {k: v for k, v in hash_map.items() if len(v) > 1}
print(f"Exact duplicate groups: {len(exact_dupes)}")


# =========================
# STEP 3: REMOVE EXACT DUPLICATES
# =========================
print("\n🧹 Removing exact duplicates...")
clean_paths = set(image_paths)

for group in exact_dupes.values():
    for p in group[1:]:
        clean_paths.discard(p)

clean_paths = list(clean_paths)
print(f"Images after exact-dup removal: {len(clean_paths)}")

# =========================
# STEP 4: LOAD CNN FOR EMBEDDING
# =========================
print("\n🧠 Loading CNN (ResNet50)...")

model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Identity()   # lấy embedding 2048-dim
model = model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_image(path):
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0).to(DEVICE)


# =========================
# STEP 5: EXTRACT EMBEDDINGS
# =========================
print("\n🧠 Extracting embeddings (near-duplicate check)...")
subset_paths = clean_paths[:min(EMBED_SUBSET, len(clean_paths))]

embeddings = []

with torch.no_grad():
    for p in tqdm(subset_paths):
        img = load_image(p)
        emb = model(img)
        embeddings.append(emb.cpu().numpy()[0])

embeddings = np.array(embeddings)


# =========================
# STEP 6: NEAR DUPLICATE CLUSTERING
# =========================
print("\n⚠️ Detecting near-duplicates (DBSCAN)...")
db = DBSCAN(
    eps=DBSCAN_EPS,
    min_samples=2,
    metric="cosine"
).fit(embeddings)

clusters = defaultdict(list)
for i, label in enumerate(db.labels_):
    if label != -1:
        clusters[label].append(subset_paths[i])

print(f"Near-duplicate clusters: {len(clusters)}")


# =========================
# STEP 7: CLEAN NEAR DUPLICATES
# =========================
print("\n🧹 Removing near-duplicates...")
for group in clusters.values():
    for p in group[1:]:
        if p in clean_paths:
            clean_paths.remove(p)

print(f"Images after full cleaning: {len(clean_paths)}")


# =========================
# STEP 8: CLASS DISTRIBUTION
# =========================
print("\n📊 Class distribution:")
clean_labels = [os.path.basename(os.path.dirname(p)) for p in clean_paths]
dist = Counter(clean_labels)
print(pd.DataFrame.from_dict(dist, orient="index", columns=["count"]).sort_values("count"))


# =========================
# STEP 9: TRAIN / VAL / TEST SPLIT
# =========================
print("\n✂️ Splitting dataset...")

train_paths, temp_paths = train_test_split(
    clean_paths,
    test_size=(1 - TRAIN_RATIO),
    stratify=clean_labels,
    random_state=SEED
)

temp_labels = [os.path.basename(os.path.dirname(p)) for p in temp_paths]

val_paths, test_paths = train_test_split(
    temp_paths,
    test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
    stratify=temp_labels,
    random_state=SEED
)

print(f"Train: {len(train_paths)}")
print(f"Val:   {len(val_paths)}")
print(f"Test:  {len(test_paths)}")


# =========================
# STEP 10: EXPORT SPLITS
# =========================
def export_split(paths, split_name):
    out_dir = os.path.join(OUTPUT_DIR, split_name)
    os.makedirs(out_dir, exist_ok=True)

    for p in paths:
        cls = os.path.basename(os.path.dirname(p))
        cls_dir = os.path.join(out_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)

        fname = os.path.basename(p)
        dst = os.path.join(cls_dir, fname)

        if not os.path.exists(dst):
            os.link(p, dst)   # hard link, không tốn dung lượng

print("\n💾 Exporting dataset...")
export_split(train_paths, "train")
export_split(val_paths, "val")
export_split(test_paths, "test")

print("\n✅ DONE. Dataset cleaned & split safely (PyTorch).")
