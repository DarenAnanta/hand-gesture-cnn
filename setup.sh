#!/bin/bash
# setup.sh — jalankan sekali untuk menyiapkan environment
# Untuk macOS Apple Silicon (M1/M2/M3/M4)
# Cara pakai: bash setup.sh

set -e

echo "========================================"
echo "  Setup Hand Gesture CNN — Apple Silicon"
echo "========================================"

# 1. Cek Python 3.9
if ! command -v python3.9 &>/dev/null; then
  echo "[ERROR] Python 3.9 tidak ditemukan."
  echo "Install dulu: brew install python@3.9"
  exit 1
fi
echo "[OK] Python 3.9 ditemukan: $(python3.9 --version)"

# 2. Buat virtual environment
if [ ! -d "venv" ]; then
  echo "[...] Membuat virtual environment..."
  python3.9 -m venv venv
  echo "[OK] venv dibuat"
else
  echo "[OK] venv sudah ada, skip"
fi

# 3. Aktifkan venv
source venv/bin/activate
echo "[OK] venv aktif: $(which python)"

# 4. Upgrade pip
pip install --upgrade pip --quiet

# 5. Install tensorflow-macos dan tensorflow-metal
echo "[...] Install TensorFlow untuk Apple Silicon..."
pip install tensorflow-macos==2.13.0 --quiet
pip install tensorflow-metal==1.0.1 --quiet
echo "[OK] TensorFlow terinstall"

# 6. Install library lainnya
echo "[...] Install library pendukung..."
pip install \
  "opencv-python==4.8.0.76" \
  "numpy==1.24.3" \
  "matplotlib==3.7.2" \
  "scikit-learn==1.3.0" \
  "Pillow==10.0.0" \
  "seaborn==0.12.2" \
  --quiet
echo "[OK] Semua library terinstall"

# 7. Verifikasi TensorFlow
echo ""
echo "[...] Verifikasi TensorFlow..."
python -c "
import tensorflow as tf
print(f'  TensorFlow versi : {tf.__version__}')
print(f'  GPU/Metal devices: {tf.config.list_physical_devices(\"GPU\")}')
"

echo ""
echo "========================================"
echo "  Setup selesai!"
echo ""
echo "  Langkah selanjutnya:"
echo "  1. source venv/bin/activate"
echo "  2. Taruh dataset di folder dataset/leapGestRecog/"
echo "  3. python src/train.py"
echo "  4. python src/evaluate.py"
echo "  5. python src/realtime_predict.py"
echo "========================================"
