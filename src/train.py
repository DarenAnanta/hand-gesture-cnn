# train.py — 10 gesture, semua subjek, label Bahasa Indonesia
# Jalankan: python src/train.py

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split


def load_dataset():
    images, labels = [], []
    print("\n[1/4] Memuat dataset semua subjek (10 gesture)...")

    if not os.path.isdir(cfg.DATASET_DIR):
        print(f"[ERROR] Folder tidak ditemukan: {cfg.DATASET_DIR}")
        sys.exit(1)

    subjects = sorted([
        d for d in os.listdir(cfg.DATASET_DIR)
        if os.path.isdir(os.path.join(cfg.DATASET_DIR, d))
        and not d.startswith(".")
    ])
    print(f"  Subjek ditemukan : {subjects}")
    print(f"  Gesture dipakai  : {cfg.NUM_CLASSES} gesture\n")

    total_per_class = {name: 0 for name in cfg.CLASS_NAMES}

    for subject in subjects:
        subject_path = os.path.join(cfg.DATASET_DIR, subject)
        for folder_name, class_label in cfg.GESTURE_FOLDERS.items():
            folder_path = os.path.join(subject_path, folder_name)
            if not os.path.isdir(folder_path):
                continue
            class_idx = cfg.CLASS_NAMES.index(class_label)
            file_list = sorted([
                f for f in os.listdir(folder_path)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ])
            for fname in file_list:
                fpath = os.path.join(folder_path, fname)
                try:
                    img = tf.keras.preprocessing.image.load_img(
                        fpath,
                        color_mode="grayscale",
                        target_size=(cfg.IMG_HEIGHT, cfg.IMG_WIDTH)
                    )
                    arr = tf.keras.preprocessing.image.img_to_array(img)
                    images.append(arr)
                    labels.append(class_idx)
                    total_per_class[class_label] += 1
                except Exception as e:
                    print(f"  [SKIP] {fpath}: {e}")

    if not images:
        print("[ERROR] Tidak ada gambar ditemukan!")
        sys.exit(1)

    print("  Jumlah gambar per gesture:")
    for cls, count in total_per_class.items():
        bar = "█" * (count // 100)
        print(f"  {cls:20s}: {bar} {count}")

    X = np.array(images, dtype="float32") / 255.0
    y = np.array(labels, dtype="int32")
    print(f"\n  Total: {len(X)} gambar, {cfg.NUM_CLASSES} kelas")
    return X, y


def build_augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.08),
    ], name="augmentasi")


def build_model():
    inp = layers.Input(shape=(cfg.IMG_HEIGHT, cfg.IMG_WIDTH, cfg.IMG_CHANNELS))
    x   = build_augmentation()(inp)

    # Block 1
    x = layers.Conv2D(32, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 4 — tambahan untuk 10 kelas
    x = layers.Conv2D(256, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # Classifier
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(cfg.NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs=inp, outputs=x, name="GestureCNN_10kelas")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=cfg.LEARNING_RATE,
            clipnorm=1.0
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def save_training_plot(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Hasil Training — CNN Pengenalan Gesture Tangan (10 Gesture)", fontsize=13)

    ax1.plot(history.history["loss"],     label="Loss Training", color="#7F77DD")
    ax1.plot(history.history["val_loss"], label="Loss Validasi",  color="#1D9E75")
    ax1.set_title("Loss per Epoch")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(history.history["accuracy"],     label="Akurasi Training", color="#7F77DD")
    ax2.plot(history.history["val_accuracy"], label="Akurasi Validasi",  color="#1D9E75")
    ax2.set_title("Akurasi per Epoch")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Akurasi")
    ax2.set_ylim([0, 1])
    ax2.legend(); ax2.grid(alpha=0.3)

    out = os.path.join(cfg.OUTPUT_DIR, "training_plot.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Grafik disimpan: {out}")


def main():
    print("=" * 60)
    print("  CNN Pengenalan Gesture Tangan — Training 10 Gesture")
    print("=" * 60)
    print(f"  Learning rate  : {cfg.LEARNING_RATE}")
    print(f"  Batch size     : {cfg.BATCH_SIZE}")
    print(f"  Maks epoch     : {cfg.EPOCHS}")
    print(f"  Jumlah kelas   : {cfg.NUM_CLASSES}")

    X, y = load_dataset()

    print("\n  Distribusi label:")
    for i, cls in enumerate(cfg.CLASS_NAMES):
        count = np.sum(y == i)
        print(f"  [{i:2d}] {cls:20s}: {count} gambar")

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=cfg.TEST_SPLIT,
        random_state=cfg.RANDOM_SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=cfg.VALIDATION_SPLIT / (1 - cfg.TEST_SPLIT),
        random_state=cfg.RANDOM_SEED, stratify=y_trainval
    )

    print(f"\n[2/4] Pembagian dataset:")
    print(f"  Training   : {len(X_train)} gambar")
    print(f"  Validasi   : {len(X_val)} gambar")
    print(f"  Pengujian  : {len(X_test)} gambar")

    np.save(os.path.join(cfg.MODEL_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(cfg.MODEL_DIR, "y_test.npy"), y_test)

    print(f"\n[3/4] Membangun model CNN...")
    model = build_model()
    model.summary()

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=cfg.EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=cfg.MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
    ]

    print(f"\n[4/4] Training dimulai...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=cfg.EPOCHS,
        batch_size=cfg.BATCH_SIZE,
        callbacks=cb_list,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    actual_epochs = len(history.history["loss"])

    print(f"\n{'='*60}")
    print(f"  Epoch berjalan   : {actual_epochs} / {cfg.EPOCHS}")
    print(f"  Akurasi pengujian: {test_acc*100:.2f}%")
    print(f"  Loss pengujian   : {test_loss:.4f}")
    print(f"  Model disimpan   : {cfg.MODEL_PATH}")
    print(f"{'='*60}")

    save_training_plot(history)
    print("\nTraining selesai! Jalankan: python src/evaluate.py")


if __name__ == "__main__":
    main()