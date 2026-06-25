# evaluate.py — evaluasi model 10 gesture, output Bahasa Indonesia
# Jalankan: python src/evaluate.py

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix


def load_test_data():
    X_path = os.path.join(cfg.MODEL_DIR, "X_test.npy")
    y_path = os.path.join(cfg.MODEL_DIR, "y_test.npy")
    if not os.path.exists(X_path):
        print("[ERROR] File X_test.npy tidak ditemukan.")
        print("  Jalankan train.py terlebih dahulu.")
        sys.exit(1)
    return np.load(X_path), np.load(y_path)


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    # Buat label pendek supaya muat di plot
    short_labels = [cls[:10] for cls in cfg.CLASS_NAMES]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        linewidths=0.5, ax=ax
    )
    ax.set_title("Matriks Konfusi — CNN Pengenalan Gesture Tangan", fontsize=13, pad=14)
    ax.set_xlabel("Label Prediksi", fontsize=11)
    ax.set_ylabel("Label Sebenarnya", fontsize=11)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    out = os.path.join(cfg.OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Matriks konfusi disimpan: {out}")


def plot_sample_predictions(model, X_test, y_test, n=10):
    indices = np.random.choice(len(X_test), n, replace=False)
    fig, axes = plt.subplots(2, 5, figsize=(15, 7))
    fig.suptitle("Contoh Hasil Prediksi", fontsize=13)

    for i, idx in enumerate(indices):
        ax = axes[i // 5][i % 5]
        img = X_test[idx].squeeze()
        ax.imshow(img, cmap="gray")
        ax.axis("off")

        pred_probs = model.predict(X_test[idx:idx+1], verbose=0)[0]
        pred_idx   = np.argmax(pred_probs)
        conf       = pred_probs[pred_idx] * 100
        true_lbl   = cfg.CLASS_NAMES[y_test[idx]]
        pred_lbl   = cfg.CLASS_NAMES[pred_idx]
        color      = "green" if pred_idx == y_test[idx] else "red"

        ax.set_title(
            f"Asli: {true_lbl}\nPrediksi: {pred_lbl}\n({conf:.0f}%)",
            fontsize=8, color=color
        )

    plt.tight_layout()
    out = os.path.join(cfg.OUTPUT_DIR, "sample_predictions.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Contoh prediksi disimpan: {out}")


def plot_per_class_accuracy(y_true, y_pred):
    """Bar chart akurasi per gesture — bagus untuk presentasi."""
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#1D9E75" if a >= 95 else "#FAC775" if a >= 85 else "#E24B4A"
              for a in per_class_acc]
    bars = ax.bar(cfg.CLASS_NAMES, per_class_acc, color=colors, edgecolor="white", linewidth=0.5)

    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{acc:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="500")

    ax.set_title("Akurasi per Gesture", fontsize=13, pad=12)
    ax.set_xlabel("Gesture", fontsize=11)
    ax.set_ylabel("Akurasi (%)", fontsize=11)
    ax.set_ylim([0, 110])
    ax.axhline(y=95, color="gray", linestyle="--", alpha=0.5, label="Target 95%")
    ax.legend(fontsize=9)
    plt.xticks(rotation=20, ha="right", fontsize=9)
    plt.tight_layout()

    out = os.path.join(cfg.OUTPUT_DIR, "akurasi_per_gesture.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Akurasi per gesture disimpan: {out}")


def main():
    print("=" * 60)
    print("  CNN Pengenalan Gesture Tangan — Evaluasi")
    print("=" * 60)

    if not os.path.exists(cfg.MODEL_PATH):
        print(f"[ERROR] Model tidak ditemukan: {cfg.MODEL_PATH}")
        sys.exit(1)

    print(f"\n[1/3] Memuat model dari {cfg.MODEL_PATH}...")
    model = tf.keras.models.load_model(cfg.MODEL_PATH)

    print("[2/3] Memuat data pengujian...")
    X_test, y_test = load_test_data()
    print(f"  {len(X_test)} gambar pengujian")

    print("[3/3] Menghitung prediksi...")
    y_pred_probs = model.predict(X_test, batch_size=cfg.BATCH_SIZE, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    acc = np.mean(y_pred == y_test) * 100
    print(f"\n{'='*60}")
    print(f"  Akurasi keseluruhan: {acc:.2f}%")
    print(f"{'='*60}")

    print("\nLaporan Klasifikasi:")
    print(classification_report(
        y_test, y_pred,
        target_names=cfg.CLASS_NAMES,
        digits=3
    ))

    plot_confusion_matrix(y_test, y_pred)
    plot_sample_predictions(model, X_test, y_test, n=10)
    plot_per_class_accuracy(y_test, y_pred)

    print("\nEvaluasi selesai! File tersimpan di folder outputs/:")
    print("  - confusion_matrix.png")
    print("  - sample_predictions.png")
    print("  - akurasi_per_gesture.png")
    print("\nJalankan selanjutnya: python src/realtime_predict.py")


if __name__ == "__main__":
    main()