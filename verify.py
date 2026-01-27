import os
import hashlib
from PIL import Image
import imagehash
from tqdm import tqdm
from collections import defaultdict
import itertools

# =========================================================
# CONFIG
# =========================================================
CLEAN_DIR = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\cleaned_dataset"
PHASH_THRESHOLD = 5

SPLITS = ["train", "val", "test"]

# =========================================================
# STEP 1: COLLECT ALL IMAGES
# =========================================================
print("🔍 Collecting images...")

data = {s: [] for s in SPLITS}

for split in SPLITS:
    split_dir = os.path.join(CLEAN_DIR, split)
    for cls in os.listdir(split_dir):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue

        for fname in os.listdir(cls_dir):
            path = os.path.join(cls_dir, fname)
            data[split].append(path)

for s in SPLITS:
    print(f"  {s}: {len(data[s])} images")

# =========================================================
# STEP 2: HASH ALL IMAGES (ONCE)
# =========================================================
print("\n🧠 Hashing images...")

hash_info = {}  # path -> (md5, phash)

for split in SPLITS:
    for path in tqdm(data[split], desc=f"Hashing {split}"):
        try:
            with open(path, "rb") as f:
                md5 = hashlib.md5(f.read()).hexdigest()
            ph = imagehash.phash(Image.open(path).convert("RGB"))
            hash_info[path] = (md5, ph)
        except:
            continue

# =========================================================
# STEP 3: CHECK EXACT DUPLICATE (MD5)
# =========================================================
print("\n🚨 Checking exact duplicates (MD5)...")

md5_map = defaultdict(list)
for path, (md5, _) in hash_info.items():
    md5_map[md5].append(path)

exact_leaks = []

for paths in md5_map.values():
    splits = {p.split(os.sep)[-3] for p in paths}
    if len(splits) > 1:
        exact_leaks.append(paths)

print(f"❌ Exact-duplicate leak clusters: {len(exact_leaks)}")

# =========================================================
# STEP 4: CHECK NEAR DUPLICATE (pHash BUCKET)
# =========================================================
print("\n🚨 Checking near-duplicates (pHash)...")

# bucket by first bits of phash
buckets = defaultdict(list)

for path, (_, ph) in hash_info.items():
    key = str(ph)[:8]
    buckets[key].append((path, ph))

near_leaks = []

for bucket in tqdm(buckets.values(), desc="Checking pHash buckets"):
    for (p1, h1), (p2, h2) in itertools.combinations(bucket, 2):
        if abs(h1 - h2) <= PHASH_THRESHOLD:
            s1 = p1.split(os.sep)[-3]
            s2 = p2.split(os.sep)[-3]
            if s1 != s2:
                near_leaks.append((p1, p2))

print(f"❌ Near-duplicate leak pairs: {len(near_leaks)}")

# =========================================================
# STEP 5: SUMMARY
# =========================================================
print("\n" + "=" * 60)
print("📊 FINAL LEAKAGE REPORT")
print("=" * 60)

if len(exact_leaks) == 0 and len(near_leaks) == 0:
    print("✅ NO DATA LEAKAGE DETECTED")
    print("✅ Dataset is SAFE to train")
else:
    print("❌ DATA LEAKAGE FOUND")
    print(f"Exact duplicate clusters : {len(exact_leaks)}")
    print(f"Near duplicate pairs     : {len(near_leaks)}")

print("=" * 60)
