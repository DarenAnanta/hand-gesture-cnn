# config.py — 10 gesture + label Bahasa Indonesia

import os

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "..", "dataset", "leapGestRecog")
MODEL_DIR   = os.path.join(BASE_DIR, "..", "models")
OUTPUT_DIR  = os.path.join(BASE_DIR, "..", "outputs")

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "gesture_cnn.h5")

# ── 10 gesture + label Bahasa Indonesia ───────────────────────────────────────
GESTURE_FOLDERS = {
    "01_palm":       "Telapak",
    "02_l":          "Huruf L",
    "03_fist":       "Kepalan",
    "04_fist_moved": "Kepalan Gerak",
    "05_thumb":      "Jempol",
    "06_index":      "Telunjuk",
    "07_ok":         "Oke",
    "08_palm_moved": "Telapak Gerak",
    "09_c":          "Huruf C",
    "10_down":       "Bawah",
}

CLASS_NAMES = list(GESTURE_FOLDERS.values())
NUM_CLASSES = len(CLASS_NAMES)   # 10

IMG_HEIGHT   = 64
IMG_WIDTH    = 64
IMG_CHANNELS = 1

BATCH_SIZE       = 32
EPOCHS           = 35
VALIDATION_SPLIT = 0.15
TEST_SPLIT       = 0.15
RANDOM_SEED      = 42
LEARNING_RATE    = 1e-4

EARLY_STOP_PATIENCE = 7