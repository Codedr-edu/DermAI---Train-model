# EfficientnetV2-S Fine-tune

import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.applications import EfficientNetV2S
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from collections import defaultdict
from tensorflow.keras import mixed_precision
#import tensorflow_addons as tfa # Cần cho AdamW

# ===============================
# Thiết lập Môi trường và Thiết bị
# ===============================
# Auto detect: TPU -> GPU -> CPU
try:
    tpu = tf.distribute.cluster_resolver.TPUClusterResolver.connect(tpu='local')
    strategy = tf.distribute.TPUStrategy(tpu)
    print("✅ Đang chạy trên TPU Colab/Kaggle")
except:
    try:
        tpu = tf.distribute.cluster_resolver.TPUClusterResolver()
        tf.config.experimental_connect_to_cluster(tpu)
        tf.tpu.experimental.initialize_tpu_system(tpu)
        strategy = tf.distribute.TPUStrategy(tpu)
        print("✅ Đang chạy trên TPU VM")
    except:
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            strategy = tf.distribute.MirroredStrategy()
            print("✅ Đang chạy trên GPU")
        else:
            strategy = tf.distribute.get_strategy()
            print("✅ Đang chạy trên CPU")

print(f"Số replica: {strategy.num_replicas_in_sync}")
mixed_precision.set_global_policy("mixed_float16")

# ===============================
# Siêu Tham số và Đường dẫn
# ===============================
train_dir = "/kaggle/input/helloowowow/train"
val_dir = "/kaggle/input/helloowowow/valid"

img_height, img_width = 300, 300
epochs_stage2 = 50 # Tăng nhẹ epoch để đảm bảo hội tụ Fine-Tuning
batch_size_per_replica = 32
batch_size = batch_size_per_replica * strategy.num_replicas_in_sync
seed = 123
AUTOTUNE = tf.data.AUTOTUNE

# 💡 THAM SỐ FINE-TUNING
LR_STAGE2 = 5e-6           # Giảm LR từ 1.2e-3 xuống 1e-5
WD_STAGE2 = 1e-6             # Giảm Weight Decay từ 1e-4 xuống 1e-6
LABEL_SMOOTHING_STAGE2 = 0 # Giảm Label Smoothing từ 0.1 xuống 0.05
UNFREEZE_LAYERS = 200        # Bỏ đóng băng khoảng 200 lớp cuối của EfficientNetV2L

print(f"Tổng batch size: {batch_size}")


# ===============================
# Định nghĩa Loss Function (Điều chỉnh Label Smoothing)
# ===============================
def categorical_focal_loss_with_smoothing_stage2(gamma=2., alpha=0.25, label_smoothing=LABEL_SMOOTHING_STAGE2):
    """Focal Loss với Label Smoothing được điều chỉnh cho Fine-Tuning."""
    def loss(y_true, y_pred):
        num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
        # Áp dụng Label Smoothing thấp hơn
        y_true = y_true * (1.0 - label_smoothing) + (label_smoothing / num_classes)
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)
        cross_entropy = -y_true * tf.math.log(y_pred)
        # Áp dụng Focal Loss
        weight = alpha * tf.pow(1 - y_pred, gamma)
        loss = tf.reduce_sum(weight * cross_entropy, axis=-1)
        return loss
    return loss


# ===============================
# Tải Dataset và Preprocessing
# ===============================
def get_labels_and_counts(directory):
    labels_count = defaultdict(int)
    for class_folder in os.listdir(directory):
        class_path = os.path.join(directory, class_folder)
        if os.path.isdir(class_path):
            labels_count[class_folder] = len(glob.glob(os.path.join(class_path, "*")))
    return labels_count

train_labels_counts = get_labels_and_counts(train_dir)
class_names = sorted(train_labels_counts.keys())
num_classes = len(class_names)
total_samples = sum(train_labels_counts.values())

# Tải data (Giữ nguyên Batch Size = 128)
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir, image_size=(img_height, img_width),
    batch_size=batch_size, label_mode="categorical", seed=seed
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir, image_size=(img_height, img_width),
    batch_size=batch_size, label_mode="categorical", seed=seed
)

# Keras Augmentation (Basic)
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.1),
    layers.RandomContrast(0.1),
])

def preprocess_image(image, label):
    # Chuẩn hóa về [0, 1] (sẽ tự động chuyển sang float16)
    image = tf.image.convert_image_dtype(image, dtype=tf.float32)
    return image, label

# Xử lý Dataset: Chỉ dùng Augmentation cơ bản
train_ds = train_ds.cache().shuffle(2048).prefetch(AUTOTUNE)
train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y),
                        num_parallel_calls=AUTOTUNE)
train_ds = train_ds.map(preprocess_image, num_parallel_calls=AUTOTUNE)

val_ds = val_ds.map(preprocess_image, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)

# Tính Class Weights (cần cho fit)
class_weights = {}
for i, class_name in enumerate(class_names):
    count = train_labels_counts[class_name]
    class_weights[i] = total_samples / (num_classes * count) if count > 0 else 0


# ===============================
# Tải Model và Cấu hình Fine-Tuning
# ===============================
with strategy.scope():
    # 1. Tải model tốt nhất từ Stage 1
    custom_objects = {
        # Cần cung cấp hàm loss đã định nghĩa trước đó
        "loss": categorical_focal_loss_with_smoothing_stage2(), 
        "AdamW": tf.keras.optimizers.AdamW
    }
    model = keras.models.load_model(
        "/kaggle/input/f/tensorflow2/default/1/dermatology_final_finetuned (2).keras", 
        custom_objects=custom_objects,
        compile=False # QUAN TRỌNG: Phải compile lại
    )
    
    base_model = model.layers[0] 
    
    # 2. Bỏ đóng băng các lớp
    base_model.trainable = True
    
    # 3. Đóng băng các lớp BN (Batch Normalization)
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    # 4. Giới hạn số lớp bỏ đóng băng (nếu cần)
    # Tùy chọn: Đóng băng lại các lớp đầu
    # if UNFREEZE_LAYERS is not None:
    #     for layer in base_model.layers[:-UNFREEZE_LAYERS]:
    #         layer.trainable = False
            
    print(f"Mô hình nền có {len(base_model.layers)} lớp. Đang tinh chỉnh lớp.")
    
    # 5. Cấu hình lại Optimizer và Compile
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LR_STAGE2,
        decay_steps=epochs_stage2 * len(train_ds),
        alpha=1e-8
    )

    optimizer = tf.keras.optimizers.AdamW(
        weight_decay=WD_STAGE2,
        learning_rate=lr_schedule
    )
    
    model.compile(
        optimizer=optimizer,
        loss=categorical_focal_loss_with_smoothing_stage2(),
        metrics=["accuracy"]
    )
    
    print("\nModel đã được cấu hình lại cho Fine-Tuning. Summary:")
    model.summary()


# ===============================
# Huấn luyện Giai đoạn 2
# ===============================
early_stop_stage2 = EarlyStopping(
    monitor="val_loss",
    patience=15, # Tăng patience lên 15
    restore_best_weights=True,
    verbose=1
)

model_checkpoint_stage2 = ModelCheckpoint(
    filepath="finetune_best_weights.keras", # Tên file để lưu
    monitor="val_loss",                     # Theo dõi Val Loss
    save_best_only=True,                    # CHỈ lưu lại model tốt nhất
    mode="min",                             # Mục tiêu là Val Loss nhỏ nhất
    verbose=1
)

print("\n🚀 Bắt đầu huấn luyện Giai đoạn 2 (Fine-Tuning)...")

history_stage2 = model.fit(
    train_ds,
    epochs=epochs_stage2,
    validation_data=val_ds,
    callbacks=[early_stop_stage2,model_checkpoint_stage2],
    class_weight=class_weights 
)

# Lưu model cuối cùng
model.metadata = {"class_names": class_names}
model.save("dermatology_final_finetuned.keras", save_format='keras') 
print("✅ Huấn luyện xong Stage 2, model cuối cùng đã lưu.")