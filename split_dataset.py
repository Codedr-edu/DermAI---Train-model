
import os
import shutil
import random
from glob import glob
# from tqdm import tqdm # Removed to avoid dependency issues

# Configuration
SOURCE_DIR = r"c:\Users\anhhu\Desktop\DermAI - NewModel training\DermAI - dataset\balanced_dataset\balanced_dataset"
DEST_DIR = r"c:\Users\anhhu\Desktop\DermAI - NewModel training\DermAI - dataset\processed"
SPLIT_RATIOS = (0.1, 0.1, 0.1)  # Train, Val, Test
SEED = 42

def setup_directories(class_names):
    for split in ['train', 'val', 'test']:
        for class_name in class_names:
            os.makedirs(os.path.join(DEST_DIR, split, class_name), exist_ok=True)

def split_dataset():
    random.seed(SEED)
    
    # Get class names from source directory
    # Only verify directories that actually contain images or are subdirectories
    classes = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]
    
    print(f"Found {len(classes)} classes.")
    setup_directories(classes)
    
    summary = {"train": 0, "val": 0, "test": 0}
    
    for class_name in classes:
        print(f"Processing {class_name}...")
        class_path = os.path.join(SOURCE_DIR, class_name)
        images = glob(os.path.join(class_path, "*.*")) # Grab all files
        # Filter for likely image extensions if needed, but *.* is usually safe enough if clean
        images = [img for img in images if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
        
        random.shuffle(images)
        
        n_total = len(images)
        n_train = int(n_total * SPLIT_RATIOS[0])
        n_val = int(n_total * SPLIT_RATIOS[1])
        # n_test is the rest
        
        splits = {
            'train': images[:n_train],
            'val': images[n_train:n_train+n_val],
            'test': images[n_train+n_val:]
        }
        
        for split_name, split_images in splits.items():
            summary[split_name] += len(split_images)
            for img_path in split_images:
                dest_path = os.path.join(DEST_DIR, split_name, class_name, os.path.basename(img_path))
                if not os.path.exists(dest_path):
                    shutil.copy2(img_path, dest_path)
    
    print("\nDataset Split Summary:")
    print(f"Train: {summary['train']} images")
    print(f"Val:   {summary['val']} images")
    print(f"Test:  {summary['test']} images")
    print(f"Total: {sum(summary.values())} images")
    print(f"\nSaved to: {DEST_DIR}")

if __name__ == "__main__":
    if not os.path.exists(SOURCE_DIR):
        print(f"Error: Source directory not found at {SOURCE_DIR}")
    else:
        split_dataset()
