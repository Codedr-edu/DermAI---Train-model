import os
import shutil
import hashlib
import numpy as np
import multiprocessing as mp
from pathlib import Path
from PIL import Image
import imagehash
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from numba import njit, prange

# ================= CONFIG =================
RAW_DATASET = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\balanced_dataset\balanced_dataset"
OUTPUT_DATASET = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\dataset_clean"
IMG_EXT = [".jpg", ".jpeg", ".png"]
TRAIN_DEDUP_THRESHOLD = 10 
LEAKAGE_THRESHOLD = 7     
SEED = 42
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.6, 0.2, 0.2
# =========================================

@njit(parallel=True, fastmath=True)
def get_dups_numba(hashes, threshold):
    n = len(hashes)
    # Đảm bảo hashes được hiểu là uint64 bên trong hàm
    to_remove_idx = np.zeros(n, dtype=np.bool_)
    
    for i in range(n):
        if to_remove_idx[i]: continue
        h1 = np.uint64(hashes[i]) # Ép kiểu tường minh
        
        for j in prange(i + 1, n):
            if to_remove_idx[j]: continue
            
            h2 = np.uint64(hashes[j])
            xor_val = h1 ^ h2
            
            # Thay vì dùng while tmp > 0, Numba hỗ trợ hàm đếm bit cực nhanh
            dist = np.uint64(0)
            tmp = xor_val
            # Cách đếm bit tối ưu cho Numba:
            while tmp > 0:
                tmp &= tmp - np.uint64(1)
                dist += 1
            
            if dist <= threshold:
                to_remove_idx[j] = True
    return to_remove_idx

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def compute_single_phash(path):
    """Hàm bổ trợ để chạy Multiprocessing mà không ngốn RAM"""
    try:
        with Image.open(path) as img:
            h = imagehash.phash(img.convert("RGB"))
            # Chuyển trực tiếp sang uint64 để tiết kiệm bộ nhớ
            bits = h.hash.flatten()
            val = np.uint64(0)
            for b in bits:
                val = (val << np.uint64(1)) | np.uint64(b)
            return val
    except:
        return None

if __name__ == "__main__":
    # 1️⃣ QUÉT ẢNH & SHA256 (EXACT DUP)
    print(f"🔹 [1/5] SHA256 Scanning...")
    all_paths = []
    for cls in sorted(os.listdir(RAW_DATASET)):
        cls_dir = Path(RAW_DATASET, cls)
        if cls_dir.is_dir():
            all_paths.extend([p for p in cls_dir.iterdir() if p.suffix.lower() in IMG_EXT])

    sha_map = {}
    unique_paths = [] # Định nghĩa lại ở đây để tránh NameError
    for p in tqdm(all_paths, desc="Checking SHA256"):
        h = sha256(p)
        if h not in sha_map:
            sha_map[h] = p
            unique_paths.append(p)
    
    print(f"✅ SHA256 Done. Unique: {len(unique_paths)}")

    # 2️⃣ TÍNH PHASH (MULTIPROCESSING + BIT-PACKING)
    print(f"\n🔹 [2/5] Computing pHash (Parallel uint64)...")
    # Sử dụng imap để xử lý từng ảnh một, không nạp toàn bộ vào RAM
    hash_ints = []
    with mp.Pool(mp.cpu_count()) as pool:
        results = list(tqdm(pool.imap(compute_single_phash, unique_paths), total=len(unique_paths)))
    
    # Lọc bỏ None và đồng bộ hóa path
    final_valid_paths = []
    final_hashes = []
    for p, h in zip(unique_paths, results):
        if h is not None:
            final_valid_paths.append(p)
            final_hashes.append(h)
    
    hashes_np = np.array(final_hashes, dtype=np.uint64)
    del results, final_hashes # Giải phóng bộ nhớ

    # 3️⃣ KHỬ TRÙNG (NUMBA SPEED)
    print(f"\n🔹 [3/5] Numba-Accelerated Deduplication (O(N^2) but Machine Code)...")
    to_remove_mask = get_dups_numba(hashes_np, TRAIN_DEDUP_THRESHOLD)
    
    clean_paths = [p for i, p in enumerate(final_valid_paths) if not to_remove_mask[i]]
    clean_hashes = hashes_np[~to_remove_mask]
    print(f"✅ Deduplication Done. Remaining: {len(clean_paths)}")

    # 4️⃣ CHIA DATASET
    print(f"\n🔹 [4/5] Splitting dataset...")
    labels = [p.parent.name for p in clean_paths]
    train_p, temp_p, train_l, temp_l = train_test_split(
        clean_paths, labels, test_size=(1 - TRAIN_RATIO), stratify=labels, random_state=SEED
    )
    val_p, test_p, val_l, test_l = train_test_split(
        temp_p, temp_l, test_size=TEST_RATIO/(VAL_RATIO+TEST_RATIO), stratify=temp_l, random_state=SEED
    )

    # 5️⃣ LEAKAGE CHECK (SỬ DỤNG LẠI HÀM NUMBA ĐỂ QUÉT)
    print(f"\n🔹 [5/5] Final Leakage Scan (Threshold={LEAKAGE_THRESHOLD})...")
    # Tạo map để lấy hash nhanh
    path_to_hash = {p: h for p, h in zip(clean_paths, clean_hashes)}
    train_h_list = np.array([path_to_hash[p] for p in train_p], dtype=np.uint64)
    
    leaks = set()
    vt_p = val_p + test_p
    
    for p_vt in tqdm(vt_p, desc="Checking Leakage"):
        h_vt = path_to_hash[p_vt]
        # So sánh 1 ảnh với toàn bộ mảng Train (Vectorized Numpy)
        # (Cách này nhanh hơn gọi Numba cho bước leakage đơn lẻ)
        # Phép XOR bitwise
        xors = h_vt ^ train_h_list
        # Đếm bit 1 nhanh bằng numpy bitcount
        dists = np.array([bin(x).count('1') for x in xors]) # Numpy ko có popcount uint64 sẵn, nhưng với array nhỏ thì ổn
        if np.any(dists <= LEAKAGE_THRESHOLD):
            leaks.add(p_vt)

    final_val_p = [p for p in val_p if p not in leaks]
    final_test_p = [p for p in test_p if p not in leaks]
    print(f"⚠️ Removed {len(leaks)} leaking images.")

    # 6️⃣ EXPORT
    print(f"\n🔹 Exporting clean dataset...")
    if os.path.exists(OUTPUT_DATASET): shutil.rmtree(OUTPUT_DATASET)
    for split, ps in zip(["train", "val", "test"], [train_p, final_val_p, final_test_p]):
        for p in ps:
            dest = Path(OUTPUT_DATASET, split, p.parent.name)
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest / p.name)

    print(f"\n✅ SUCCESS: Clean dataset at '{OUTPUT_DATASET}'")