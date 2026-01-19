import os
import torch
import torch.nn as nn
from torchvision import models
import numpy as np

# ===============================
# Cấu hình
# ===============================
MODEL_PTH_PATH = "best_model.pth"
MODEL_ONNX_PATH = "best_model.onnx"
MODEL_KERAS_PATH = "best_model.keras"

IMG_SIZE = 300
NUM_CLASSES = 36  # Sửa theo số classes của bạn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 Thiết bị: {device}")

# ===============================
# 1. Load PyTorch Model
# ===============================
print(f"\n📦 Loading PyTorch model từ {MODEL_PTH_PATH}...")

model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)

# Tìm số features
num_ftrs = None
for layer in model.classifier:
    if isinstance(layer, nn.Linear):
        num_ftrs = layer.in_features
        break

# Xây dựng classifier
model.classifier = nn.Sequential(
    nn.Linear(num_ftrs, 256),
    nn.ReLU(),
    nn.BatchNorm1d(256),
    nn.Linear(256, NUM_CLASSES)
)

model = model.to(device)

# Load weights
if os.path.exists(MODEL_PTH_PATH):
    model.load_state_dict(torch.load(MODEL_PTH_PATH, map_location=device))
    print(f"✅ Đã load PyTorch model")
else:
    print(f"❌ Không tìm thấy {MODEL_PTH_PATH}")
    exit()

model.eval()

# ===============================
# 2. Convert PyTorch to ONNX
# ===============================
print(f"\n🔄 Converting PyTorch → ONNX...")

# Create dummy input
dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(device)

try:
    torch.onnx.export(
        model,
        dummy_input,
        MODEL_ONNX_PATH,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        },
        verbose=False
    )
    print(f"✅ Đã convert sang ONNX: {MODEL_ONNX_PATH}")
except Exception as e:
    print(f"❌ Lỗi convert ONNX: {e}")
    exit()

# ===============================
# 3. Convert ONNX to Keras
# ===============================
print(f"\n🔄 Converting ONNX → Keras...")

try:
    # Import keras conversion library
    try:
        from onnx2keras import onnx_to_keras
        import onnx
    except ImportError:
        print("⚠️  cần cài: pip install onnx2keras onnx")
        print("💡 Đang cài đặt...")
        os.system("pip install onnx2keras onnx")
        from onnx2keras import onnx_to_keras
        import onnx
    
    # Load ONNX model
    onnx_model = onnx.load(MODEL_ONNX_PATH)
    onnx.checker.check_model(onnx_model)
    
    # Convert to Keras
    keras_model = onnx_to_keras(onnx_model, verbose=False)
    
    # Save Keras model (prefer .keras). Fallback to .h5 if needed.
    try:
        keras_model.save(MODEL_KERAS_PATH)
        print(f"✅ Đã convert sang Keras: {MODEL_KERAS_PATH}")
    except Exception as e:
        alt_h5 = MODEL_KERAS_PATH.replace('.keras', '.h5')
        try:
            keras_model.save(alt_h5)
            print(f"⚠️ Không thể lưu .keras ({e}). Đã lưu sang HDF5: {alt_h5}")
            MODEL_KERAS_PATH = alt_h5
        except Exception as e2:
            print(f"❌ Lỗi khi lưu Keras: {e2}")
    
except ImportError:
    print("⚠️  onnx2keras không khả dụng, thử phương pháp thay thế...")
    try:
        import tensorflow as tf
        print("💡 Sử dụng: tf2onnx (PyTorch → ONNX đã ok)")
        print("📌 Để convert ONNX → Keras, vui lòng dùng:")
        print("   - Online tool: https://convertmodel.com/")
        print("   - Hoặc: pip install onnx2keras onnx")
    except:
        pass

# ===============================
# 4. Verify Conversion
# ===============================
print(f"\n✅ Quá trình convert hoàn tất!")
print(f"\n📊 File outputs:")
print(f"  • PyTorch: {MODEL_PTH_PATH}")
print(f"  • ONNX: {MODEL_ONNX_PATH}")
print(f"  • Keras: {MODEL_KERAS_PATH if os.path.exists(MODEL_KERAS_PATH) else '(chưa tạo)'}")

# ===============================
# 5. Test Models (optional)
# ===============================
print(f"\n🧪 Test model inference...")

# Test PyTorch
with torch.no_grad():
    pth_output = model(dummy_input).cpu().numpy()
print(f"✅ PyTorch output shape: {pth_output.shape}")

# Test ONNX
try:
    import onnxruntime as rt
    sess = rt.InferenceSession(MODEL_ONNX_PATH)
    onnx_output = sess.run(None, {'input': dummy_input.cpu().numpy()})
    print(f"✅ ONNX output shape: {onnx_output[0].shape}")
except Exception as e:
    print(f"⚠️  Không test ONNX: {e}")

# Test Keras
try:
    import tensorflow as tf
    if os.path.exists(MODEL_KERAS_PATH):
        keras_model = tf.keras.models.load_model(MODEL_KERAS_PATH)
        keras_output = keras_model.predict(dummy_input.cpu().numpy())
        print(f"✅ Keras output shape: {keras_output.shape}")
except Exception as e:
    print(f"⚠️  Không test Keras: {e}")

print(f"\n{'='*70}")
print("🎉 Conversion complete!")
print(f"{'='*70}")
