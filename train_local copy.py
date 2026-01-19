
import os
# CRITICAL: Set backend to tensorflow BEFORE importing keras
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0'

import keras
from keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
# Cấu hình để không bị tranh chấp bộ nhớ
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("Đã ép Keras chạy trên GPU!")
    except RuntimeError as e:
        print(e)

# ===============================
# Configuration
# ===============================
TRAIN_DIR = r"c:\Users\anhhu\Desktop\DermAI - NewModel training\DermAI - dataset\processed\train"
VAL_DIR = r"c:\Users\anhhu\Desktop\DermAI - NewModel training\DermAI - dataset\processed\val"
#TEST_DIR = r"c:\Users\anhhu\Desktop\DermAI - NewModel training\DermAI - dataset\processed\test"
MODEL_SAVE_PATH = "best_model.keras"

IMG_HEIGHT, IMG_WIDTH = 300, 300
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 1e-4

# Check backend/GPU
print(f"Using Keras backend: {keras.backend.backend()}")
import torch
print(f"PyTorch GPU Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")

# ===============================
# Data Loading (Using Keras utilities)
# ===============================
print("Loading datasets...")
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True
)

val_ds = keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

"""
test_ds = keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)
"""

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"Found {num_classes} classes.")

# Calculate Class Weights (Keras expects a dict {index: weight})
# We need to extract labels from the directory structure for sklearn
labels = []
for class_idx, class_name in enumerate(class_names):
    class_path = os.path.join(TRAIN_DIR, class_name)
    num_imgs = len(os.listdir(class_path))
    labels.extend([class_idx] * num_imgs)

cw = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
class_weights = {i: weight for i, weight in enumerate(cw)}

# ===============================
# Preprocessing & Augmentation
# ===============================
augmentation_layer = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
])

def preprocess(images, labels):
    # EfficientNetV2 expects pixels in [0, 255] if include_preprocessing is True in constructor
    # or it has internal rescaling. For Keras 3 applications, it's safer to check.
    # Generally, we normalize to [0, 1] or leave as is.
    return images, labels

# Augmentation is now integrated into the model architecture below.
# This avoids NotImplementedError with Torch backend when mapping tf.data datasets.

# ===============================
# Custom Loss function (Focal Loss)
# ===============================
def categorical_focal_loss(gamma=2.0, alpha=0.25, label_smoothing=0.1):
    def loss(y_true, y_pred):
        # Apply label smoothing
        num_classes = keras.ops.cast(keras.ops.shape(y_true)[1], "float32")
        y_true = y_true * (1.0 - label_smoothing) + (label_smoothing / num_classes)
        
        # Focal Loss logic
        epsilon = keras.backend.epsilon()
        y_pred = keras.ops.clip(y_pred, epsilon, 1.0 - epsilon)
        cross_entropy = -y_true * keras.ops.log(y_pred)
        weight = alpha * keras.ops.power(1.0 - y_pred, gamma)
        return keras.ops.sum(weight * cross_entropy, axis=-1)
    return loss

# ===============================
# Model Definition
# ===============================
print("Initializing EfficientNetV2-S with complex head...")
base_model = keras.applications.EfficientNetV2S(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    pooling="avg"
)

base_model.trainable = False

inputs = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
# Augmentation layer is applied here as part of the model
x = augmentation_layer(inputs)
x = base_model(x)

# Complex Head as requested
x = layers.Dense(256, kernel_regularizer=keras.regularizers.l2(1e-4))(x)
x = layers.Activation("relu")(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)

# Calculate total steps for CosineDecay
total_steps = EPOCHS * len(train_ds)

lr_schedule = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=LEARNING_RATE,
    decay_steps=total_steps,
    alpha=0.01  # Minimum LR as fraction of initial
)

# Optimization
model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-5),
    loss=categorical_focal_loss(gamma=2.0, alpha=0.25, label_smoothing=0.1),
    metrics=["accuracy"]
)

model.summary()

# ===============================
# Training
# ===============================
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
    keras.callbacks.ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True)
]

print("\n🚀 Starting Training on PyTorch backend...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights
)

def plot_history(history):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss History')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Accuracy History')
    plt.legend()
    plt.savefig("training_results.png")
    print("Results plot saved to training_results.png")

if __name__ == "__main__":
    plot_history(history)
    print(f"Model saved in Keras format: {MODEL_SAVE_PATH}")
    print("You can load this in TensorFlow using: keras.models.load_model('best_model.keras')")
