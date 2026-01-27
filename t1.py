import os
import shutil
import imagehash
from PIL import Image
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import train_test_split

def clean_and_resplit_with_classes(paths_dict, output_dir, ratio=(0.8, 0.1, 0.1), threshold=10):
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif')
    all_data = [] # List of tuples: (hash, original_full_path, class_name)
    
    print(f"🚀 Bước 1: Đang quét và băm dữ liệu (Threshold={threshold})...")
    
    # Duyệt qua các tập cũ để lấy ảnh và nhãn (tên folder con)
    for set_name, root_path in paths_dict.items():
        if not os.path.exists(root_path): continue
        
        # Lấy danh sách folder bệnh (class names)
        classes = [d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d))]
        
        for cls in classes:
            cls_path = os.path.join(root_path, cls)
            files = [f for f in os.listdir(cls_path) if f.lower().endswith(valid_exts)]
            
            for f in tqdm(files, desc=f"Scanning {set_name}/{cls}", leave=False):
                f_path = os.path.join(cls_path, f)
                try:
                    with Image.open(f_path) as img:
                        h = imagehash.dhash(img)
                        all_data.append((h, f_path, cls))
                except:
                    continue

    # --- BƯỚC 2: LỌC TRÙNG NỘI DUNG ---
    print("\n🚀 Bước 2: Đang loại bỏ ảnh trùng lặp...")
    unique_data = []
    if all_data:
        # Giữ lại ảnh đầu tiên, loại bỏ các ảnh sau nếu khoảng cách <= threshold
        unique_data.append(all_data[0])
        for i in tqdm(range(1, len(all_data)), desc="Deduplicating"):
            current_h, current_path, current_cls = all_data[i]
            is_dup = False
            for existing_h, _, _ in unique_data:
                if current_h - existing_h <= threshold:
                    is_dup = True
                    break
            if not is_dup:
                unique_data.append(all_data[i])

    print(f"✅ Đã lọc xong! Tổng ảnh ban đầu: {len(all_data)} -> Còn lại: {len(unique_data)} ảnh độc nhất.")

    # --- BƯỚC 3: CHIA LẠI (STRATIFIED SPLIT THEO CLASS) ---
    print(f"🚀 Bước 3: Đang chia lại dữ liệu theo tỷ lệ {ratio}...")
    
    # Tách lấy paths và labels để chia stratified (giữ cân bằng tỷ lệ các bệnh)
    paths_only = [d[1] for d in unique_data]
    labels_only = [d[2] for d in unique_data]

    # Chia Train - (Val + Test)
    train_idx, temp_idx = train_test_split(
        np.arange(len(paths_only)), 
        test_size=(ratio[1] + ratio[2]), 
        stratify=labels_only, 
        random_state=42
    )
    
    # Chia Val - Test
    val_rel_size = ratio[1] / (ratio[1] + ratio[2])
    val_idx, test_idx = train_test_split(
        temp_idx, 
        test_size=(1 - val_rel_size), 
        stratify=[labels_only[i] for i in temp_idx], 
        random_state=42
    )

    indices = {'train': train_idx, 'val': val_idx, 'test': test_idx}

    # --- BƯỚC 4: COPY VÀO CẤU TRÚC MỚI ---
    for s_name, idx_list in indices.items():
        print(f"📦 Đang tạo tập {s_name}...")
        for i in tqdm(idx_list, desc=f"Copying {s_name}"):
            _, src_path, cls_name = unique_data[i]
            dest_folder = os.path.join(output_dir, s_name, cls_name)
            os.makedirs(dest_folder, exist_ok=True)
            shutil.copy2(src_path, os.path.join(dest_folder, os.path.basename(src_path)))

    print(f"\n✨ HOÀN THÀNH! Dữ liệu đã sạch 100% tại: {output_dir}")

# --- CẤU HÌNH ĐƯỜNG DẪN ---
path_train = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\dataset_clean\train"
path_val   = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\dataset_clean\val"
path_test  = r"C:\Users\anhhu\Desktop\DermAI-SCIN\35_benh\dataset_clean\test"

paths = {
    'Train': path_train,
    'Val': path_val,
    'Test': path_test
}
output = r"C:\Data\DermAI_Final_Clean"

clean_and_resplit_with_classes(paths, output, threshold=10)