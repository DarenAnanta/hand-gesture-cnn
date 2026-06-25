# Hand Gesture CNN
Klasifikasi 5 gesture tangan menggunakan CNN + LeapGestRecog dataset.
MacBook M4 Air (Apple Silicon) | Python 3.9 | TensorFlow-macos

---

## Struktur folder

```
hand_gesture_cnn/
├── dataset/
│   └── leapGestRecog/
│       └── 00/
│           ├── 01_palm/
│           ├── 02_l/
│           ├── 03_fist/
│           ├── 05_thumb/
│           └── 07_ok/
├── models/            ← dibuat otomatis
├── outputs/           ← dibuat otomatis
├── src/
│   ├── config.py
│   ├── train.py
│   ├── evaluate.py
│   └── realtime_predict.py
├── requirements.txt
├── setup.sh
└── README.md
```

---

## Langkah 1 — Siapkan dataset

1. Download dataset: https://www.kaggle.com/datasets/gti-upm/leapgestrecog
2. Ekstrak, ambil hanya folder `00/`
3. Taruh di `dataset/leapGestRecog/00/`
4. Pastikan ada 5 subfolder: `01_palm`, `02_l`, `03_fist`, `05_thumb`, `07_ok`

---

## Langkah 2 — Setup environment (jalankan sekali)

```bash
# Di terminal, masuk ke folder project
cd hand_gesture_cnn

# Jalankan setup otomatis
bash setup.sh
```

Kalau Python 3.9 belum ada:
```bash
brew install python@3.9
```

---

## Langkah 3 — Aktifkan environment (setiap buka terminal baru)

```bash
source venv/bin/activate
```

---

## Langkah 4 — Training

```bash
python src/train.py
```

Output:
- `models/gesture_cnn.h5` — model tersimpan
- `outputs/training_plot.png` — grafik loss & accuracy

---

## Langkah 5 — Evaluasi

```bash
python src/evaluate.py
```

Output:
- `outputs/confusion_matrix.png`
- `outputs/sample_predictions.png`
- Classification report di terminal (precision, recall, F1)

---

## Langkah 6 — Real-time prediksi via webcam

```bash
python src/realtime_predict.py
```

- Arahkan tangan ke kotak di tengah layar
- Label + confidence muncul di atas kotak
- Tekan `Q` untuk keluar

---

## Ubah parameter training

Edit `src/config.py`:
- `EPOCHS` — jumlah epoch maksimum (default 25)
- `BATCH_SIZE` — ukuran batch (default 32)
- `LEARNING_RATE` — learning rate Adam (default 0.001)
- `EARLY_STOP_PATIENCE` — berhenti jika val_acc tidak naik N epoch (default 5)
# hand-gesture-cnn
