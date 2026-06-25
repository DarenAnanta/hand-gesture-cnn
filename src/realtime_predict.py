# realtime_predict.py — 10 gesture, output Bahasa Indonesia
# Jalankan: python src/realtime_predict.py
# Tekan Q untuk keluar | C untuk ganti kamera

import os
import sys
import argparse
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg
import tensorflow as tf

# ── Warna per gesture (BGR) ───────────────────────────────────────────────────
COLORS = [
    (86,  180, 233),   # Telapak        — biru muda
    (230, 159,   0),   # Huruf L        — oranye
    (240, 228,  66),   # Kepalan        — kuning
    (180, 200,  80),   # Kepalan Gerak  — hijau muda
    (0,   158, 115),   # Jempol         — hijau tua
    (213,  94,   0),   # Telunjuk       — coklat oranye
    (204, 121, 167),   # Oke            — pink
    (0,   114, 178),   # Telapak Gerak  — biru tua
    (230,  50, 100),   # Huruf C        — merah muda
    (100, 100, 240),   # Bawah          — ungu
]

ROI_SIZE = 500


def get_roi(frame):
    h, w = frame.shape[:2]
    x0 = max(0, (w - ROI_SIZE) // 2)
    y0 = max(50, (h - ROI_SIZE) // 2)
    x1 = min(w, x0 + ROI_SIZE)
    y1 = min(h, y0 + ROI_SIZE)
    return x0, y0, x1, y1


def preprocess(frame, x0, y0, x1, y1):
    roi = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (cfg.IMG_WIDTH, cfg.IMG_HEIGHT))
    return (resized.astype("float32") / 255.0).reshape(
        1, cfg.IMG_HEIGHT, cfg.IMG_WIDTH, 1
    )


def draw_overlay(frame, pred_idx, confidence, all_probs, x0, y0, x1, y1):
    label = cfg.CLASS_NAMES[pred_idx]
    color = COLORS[pred_idx % len(COLORS)]
    roi_w = x1 - x0

    # ── Kotak ROI ──
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 3)

    # ── Label di dalam kotak ──
    text = f"{label}  {confidence:.1f}%"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(frame, (x0, y0), (x0 + tw + 16, y0 + th + 18), (0, 0, 0), -1)
    cv2.putText(frame, text, (x0 + 8, y0 + th + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

    # ── Bar confidence di bawah kotak ──
    bar_y0, bar_y1 = y1 + 8, y1 + 20
    if bar_y1 < frame.shape[0]:
        bar_w = int(roi_w * confidence / 100)
        cv2.rectangle(frame, (x0, bar_y0), (x1, bar_y1), (40, 40, 40), -1)
        cv2.rectangle(frame, (x0, bar_y0), (x0 + bar_w, bar_y1), color, -1)

    # ── Panel semua probabilitas (kiri layar) ──
    panel_x = 10
    panel_y = 50
    panel_h = cfg.NUM_CLASSES * 26 + 30
    cv2.rectangle(frame,
                  (panel_x - 4, panel_y - 22),
                  (panel_x + 220, panel_y + panel_h),
                  (0, 0, 0), -1)
    cv2.putText(frame, "Semua Probabilitas:",
                (panel_x, panel_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    for i, (cls, prob) in enumerate(zip(cfg.CLASS_NAMES, all_probs)):
        py   = panel_y + i * 26 + 20
        blen = int(180 * prob)
        c    = COLORS[i % len(COLORS)]
        # highlight baris prediksi tertinggi
        if i == pred_idx:
            cv2.rectangle(frame, (panel_x - 2, py - 16),
                          (panel_x + 218, py + 4), (40, 40, 40), -1)
        cv2.rectangle(frame, (panel_x, py - 12), (panel_x + blen, py), c, -1)
        cv2.putText(frame, f"{cls}: {prob*100:.1f}%",
                    (panel_x + 3, py - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    # ── Info kamera + instruksi ──
    h_frame = frame.shape[0]
    cv2.putText(frame, "Q=Keluar  C=Ganti Kamera",
                (10, h_frame - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)


def scan_cameras(max_idx=5):
    available = []
    for i in range(max_idx):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("  CNN Pengenalan Gesture Tangan — Prediksi Real-time")
    print("=" * 60)

    available_cams = scan_cameras()
    print(f"\n[INFO] Kamera tersedia : {available_cams}")

    cam_idx = args.camera if args.camera is not None \
              else (available_cams[0] if available_cams else 0)
    print(f"[INFO] Kamera dipakai  : {cam_idx}")
    print(f"[INFO] Gesture dikenali: {cfg.NUM_CLASSES} gesture")
    for i, cls in enumerate(cfg.CLASS_NAMES):
        print(f"       [{i:2d}] {cls}")

    if not os.path.exists(cfg.MODEL_PATH):
        print(f"\n[ERROR] Model tidak ditemukan: {cfg.MODEL_PATH}")
        print("  Jalankan train.py terlebih dahulu.")
        sys.exit(1)

    print(f"\n[OK] Memuat model...")
    model = tf.keras.models.load_model(cfg.MODEL_PATH)
    print(f"[OK] Model siap. Input shape: {model.input_shape}")

    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        print(f"[ERROR] Kamera {cam_idx} tidak bisa dibuka.")
        sys.exit(1)
    print(f"[OK] Kamera {cam_idx} aktif.")
    print("[OK] Arahkan tangan ke kotak. Tekan Q untuk keluar.\n")

    cam_list_idx = available_cams.index(cam_idx) if cam_idx in available_cams else 0
    frame_count  = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_count += 1

        x0, y0, x1, y1 = get_roi(frame)
        img_input = preprocess(frame, x0, y0, x1, y1)
        probs     = model.predict(img_input, verbose=0)[0]
        pred_idx  = int(np.argmax(probs))
        conf      = float(probs[pred_idx]) * 100

        draw_overlay(frame, pred_idx, conf, probs, x0, y0, x1, y1)

        # Print terminal tiap 30 frame
        if frame_count % 30 == 0:
            label = cfg.CLASS_NAMES[pred_idx]
            bar   = "█" * int(conf / 5) + "░" * (20 - int(conf / 5))
            print(f"  Gesture: {label:20s} | {bar} {conf:.1f}%", end="\r")

        cv2.imshow("Pengenalan Gesture Tangan — CNN", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("c") and len(available_cams) > 1:
            cam_list_idx = (cam_list_idx + 1) % len(available_cams)
            new_cam = available_cams[cam_list_idx]
            cap.release()
            cap = cv2.VideoCapture(new_cam)
            if cap.isOpened():
                cam_idx = new_cam
                print(f"\n[OK] Ganti ke kamera {cam_idx}")

    cap.release()
    cv2.destroyAllWindows()
    print("\n\n[OK] Program dihentikan.")


if __name__ == "__main__":
    main()