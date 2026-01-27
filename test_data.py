import os
import imagehash
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from tqdm import tqdm

def get_image_hash(full_path):
    try:
        with Image.open(full_path) as img:
            # dhash là thuật toán cân bằng tốt nhất giữa tốc độ và độ chính xác cho near-dup
            return imagehash.dhash(img).hash.flatten()
    except:
        return None

def scan_deep_folder_with_progress(name, path):
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif')
    file_list = []
    for root, _, files in os.walk(path):
        for file in files:
            if file.lower().endswith(valid_exts):
                file_list.append(os.path.join(root, file))
    
    total_files = len(file_list)
    if total_files == 0:
        print(f"⚠️ Tập {name}: Không tìm thấy ảnh nào.")
        return np.array([])

    print(f"🚀 Đang băm dữ liệu tập {name}...")
    hashes = []
    # Sử dụng tqdm để theo dõi tiến trình đọc và băm ảnh
    with ThreadPoolExecutor() as executor:
        for result in tqdm(executor.map(get_image_hash, file_list), total=total_files, desc=f"Scanning {name}"):
            if result is not None:
                hashes.append(result)
    
    return np.array(hashes)

def fast_matrix_audit_with_eta(paths_dict, threshold=2):
    # Bước 1: Quét và băm ảnh toàn bộ các folder con
    dataset_hashes = {}
    for name, path in paths_dict.items():
        dataset_hashes[name] = scan_deep_folder_with_progress(name, path)

    results = []
    sets = list(dataset_hashes.keys())

    # Bước 2: So sánh rò rỉ chéo bằng ma trận Numpy
    print("\n🔍 Đang đối chiếu rò rỉ (Cross-checking)...")
    
    # Các cặp cần so sánh: (Train, Val), (Train, Test), (Val, Test)
    pairs = [('Train', 'Val'), ('Train', 'Test'), ('Val', 'Test')]

    for src_name, tgt_name in pairs:
        if src_name not in dataset_hashes or tgt_name not in dataset_hashes:
            continue
            
        src_m = dataset_hashes[src_name]
        tgt_m = dataset_hashes[tgt_name]

        if src_m.size == 0 or tgt_m.size == 0:
            results.append([src_name, tgt_name, 0, "0.00%"])
            continue

        leak_count = 0
        # Thêm thanh tiến trình cho phần so sánh chéo
        pbar = tqdm(tgt_m, desc=f"Checking {src_name} ↔ {tgt_name}")
        for h_tgt in pbar:
            # Tính khoảng cách Hamming bằng Vectorization (cực nhanh)
            distances = np.count_nonzero(h_tgt != src_m, axis=1)
            if np.any(distances <= threshold):
                leak_count += 1
            
            # Cập nhật số lượng leak lên thanh tiến trình để theo dõi realtime
            pbar.set_postfix({"leaks": leak_count})
        
        pct = (leak_count / len(tgt_m) * 100)
        results.append([src_name, tgt_name, leak_count, f"{pct:.2f}%"])

    # In báo cáo cuối cùng
    print("\n" + "="*65)
    print(f"{'KẾT QUẢ KIỂM TRA RÒ RỈ DỮ LIỆU (DATA LEAKAGE)':^65}")
    print("="*65)
    df = pd.DataFrame(results, columns=["Tập Nguồn", "Tập Đích", "Số ảnh Leak", "Tỷ lệ (%)"])
    print(df.to_string(index=False))
    print("="*65)


# --- NHẬP PATH CỦA BẠN VÀ CHẠY ---
path_train = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\DermAI_Final_Clean\train"
path_val   = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\DermAI_Final_Clean\val"
path_test  = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\DermAI_Final_Clean\test"

paths = {
    'Train': path_train,
    'Val': path_val,
    'Test': path_test
}
# Chạy code
fast_matrix_audit_with_eta(paths, threshold=10)