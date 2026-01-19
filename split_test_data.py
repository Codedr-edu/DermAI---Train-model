import os
import shutil
import random
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

# ===============================
# Cấu hình
# ===============================
TEST_DIR = r"c:\Users\anhhu\Desktop\DermAI - NewModel training\DermAI - dataset\processed\test"
OUTPUT_DIR = r"c:\Users\anhhu\Desktop\DermAI - NewModel training\DermAI - dataset\processed\test_splits"
NUM_SPLITS = 5  # Số folder test nhỏ cần tạo

# ===============================
# 1. Đọc dữ liệu từ test folder
# ===============================
def get_all_test_files(test_dir):
    """
    Đọc tất cả ảnh từ test folder, kèm theo category
    Return: dict {category: [list of file paths]}
    """
    files_by_category = defaultdict(list)
    
    print(f"📂 Đang quét test folder: {test_dir}")
    
    for category in os.listdir(test_dir):
        category_path = os.path.join(test_dir, category)
        
        if not os.path.isdir(category_path):
            continue
        
        # Lấy tất cả ảnh trong category
        for image_file in os.listdir(category_path):
            image_path = os.path.join(category_path, image_file)
            if os.path.isfile(image_path):
                files_by_category[category].append(image_path)
    
    # Print thống kê
    total_files = sum(len(files) for files in files_by_category.values())
    print(f"✅ Tìm thấy {len(files_by_category)} categories, tổng {total_files} ảnh")
    
    for category, files in files_by_category.items():
        print(f"  - {category}: {len(files)} ảnh")
    
    return files_by_category

# ===============================
# 2. Split dữ liệu thành các phần nhỏ
# ===============================
def split_test_data(files_by_category, num_splits, output_dir):
    """
    Split test data thành num_splits folder nhỏ
    Mỗi folder sẽ có tất cả categories nhưng với số ảnh chia đều
    """
    
    # Tạo output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Shuffle dữ liệu để random
    for category in files_by_category:
        random.shuffle(files_by_category[category])
    
    # Tạo num_splits folder
    print(f"\n🔄 Splitting data thành {num_splits} phần...")
    
    for split_idx in range(num_splits):
        split_folder = os.path.join(output_dir, f"test_split_{split_idx+1}")
        os.makedirs(split_folder, exist_ok=True)
        
        # Tạo subfolder cho mỗi category
        for category in files_by_category:
            category_folder = os.path.join(split_folder, category)
            os.makedirs(category_folder, exist_ok=True)
    
    # Distribute ảnh đều đặn vào các split
    for category, files in files_by_category.items():
        total_files = len(files)
        files_per_split = total_files // num_splits
        remainder = total_files % num_splits
        
        file_idx = 0
        
        for split_idx in range(num_splits):
            # Tính số ảnh cho split này
            num_files = files_per_split + (1 if split_idx < remainder else 0)
            
            split_folder = os.path.join(output_dir, f"test_split_{split_idx+1}", category)
            
            # Copy ảnh vào split folder
            for _ in range(num_files):
                if file_idx < len(files):
                    src_file = files[file_idx]
                    dst_file = os.path.join(split_folder, os.path.basename(src_file))
                    shutil.copy2(src_file, dst_file)
                    file_idx += 1
    
    print(f"✅ Đã split dữ liệu xong!")
    
    # Print thống kê
    print(f"\n📊 Thống kê các split folder:")
    for split_idx in range(num_splits):
        split_folder = os.path.join(output_dir, f"test_split_{split_idx+1}")
        total = 0
        for category in os.listdir(split_folder):
            category_path = os.path.join(split_folder, category)
            if os.path.isdir(category_path):
                num_files = len(os.listdir(category_path))
                total += num_files
        print(f"  - test_split_{split_idx+1}: {total} ảnh")

# ===============================
# 3. Tạo symlink thay vì copy (tiết kiệm dung lượng)
# ===============================
def split_test_data_symlink(files_by_category, num_splits, output_dir):
    """
    Split data bằng symlink (shortcut) - tiết kiệm dung lượng
    Chỉ hoạt động tốt trên Windows với admin privileges
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Shuffle dữ liệu
    for category in files_by_category:
        random.shuffle(files_by_category[category])
    
    print(f"\n🔗 Tạo symlink cho {num_splits} split folders...")
    
    # Tạo num_splits folder
    for split_idx in range(num_splits):
        split_folder = os.path.join(output_dir, f"test_split_{split_idx+1}")
        os.makedirs(split_folder, exist_ok=True)
        
        for category in files_by_category:
            category_folder = os.path.join(split_folder, category)
            os.makedirs(category_folder, exist_ok=True)
    
    # Distribute với symlink
    for category, files in files_by_category.items():
        total_files = len(files)
        files_per_split = total_files // num_splits
        remainder = total_files % num_splits
        
        file_idx = 0
        
        for split_idx in range(num_splits):
            num_files = files_per_split + (1 if split_idx < remainder else 0)
            split_folder = os.path.join(output_dir, f"test_split_{split_idx+1}", category)
            
            for _ in range(num_files):
                if file_idx < len(files):
                    src_file = files[file_idx]
                    dst_file = os.path.join(split_folder, os.path.basename(src_file))
                    
                    try:
                        # Tạo symlink
                        os.symlink(src_file, dst_file)
                    except Exception as e:
                        # Fallback: copy nếu symlink không hoạt động
                        shutil.copy2(src_file, dst_file)
                    
                    file_idx += 1
    
    print(f"✅ Đã tạo symlink xong!")

if __name__ == "__main__":
    print("🚀 Bắt đầu split test data...")
    print(f"📁 Input: {TEST_DIR}")
    print(f"📁 Output: {OUTPUT_DIR}")
    print(f"🔀 Số splits: {NUM_SPLITS}\n")
    
    # Đọc dữ liệu
    files_by_category = get_all_test_files(TEST_DIR)
    
    if not files_by_category:
        print("❌ Không tìm thấy ảnh nào!")
        exit()
    
    # Chọn phương pháp split
    print("\n💾 Phương pháp lưu trữ:")
    print("  1. Copy (copy ảnh, tốn dung lượng nhưng safe)")
    print("  2. Symlink (tạo shortcut, tiết kiệm dung lượng)")
    
    method = input("Chọn (1 hoặc 2): ").strip()
    
    if method == "2":
        split_test_data_symlink(files_by_category, NUM_SPLITS, OUTPUT_DIR)
    else:
        split_test_data(files_by_category, NUM_SPLITS, OUTPUT_DIR)
    
    print(f"\n✨ Xong! Output folder: {OUTPUT_DIR}")
