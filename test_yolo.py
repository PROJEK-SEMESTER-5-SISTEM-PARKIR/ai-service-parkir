import time
import cv2
import numpy as np
from app.config import YOLO_ACCEPT_CONF
from app.vision import yolo_recognizer

# 1. Load model + warm-up
yolo_recognizer.load()
yolo_recognizer.predict_detail(np.zeros((480, 640, 3), np.uint8))

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Kamera gagal dibuka!")

latensi_list = []
print("Tekan [Q] di jendela kamera untuk berhenti...")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Ukur murni latensi YOLO saja
    t_mulai = time.perf_counter()
    d = yolo_recognizer.predict_detail(frame)
    latensi_ms = (time.perf_counter() - t_mulai) * 1000
    fps_yolo = 1000.0 / latensi_ms if latensi_ms > 0 else 0
    latensi_list.append(latensi_ms)

    # Gambar kotak jika wajah terdeteksi
    if d is not None:
        wx, wy, ww, wh = map(int, d["box"])
        cocok = d["conf"] >= YOLO_ACCEPT_CONF
        warna = (0, 230, 80) if cocok else (40, 40, 240)
        label = f"{d['name']} ({d['conf']*100:.1f}%)" if cocok else f"Asing ({d['name']} {d['conf']*100:.1f}%)"
        cv2.rectangle(frame, (wx, wy), (wx + ww, wy + wh), warna, 2)
        cv2.putText(frame, label, (wx, max(wy - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, warna, 2)

    # Tampilkan Latensi & FPS murni YOLO
    info = f"YOLO Latensi: {latensi_ms:.1f} ms | FPS: {fps_yolo:.1f}"
    cv2.putText(frame, info, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 240), 2)

    cv2.imshow("Test Khusus YOLO26n", frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()

# Cetak rata-rata akhir setelah ditutup
if latensi_list:
    rata_lat = sum(latensi_list) / len(latensi_list)
    print(f"\n=== HASIL BENCHMARK YOLO SAJA ({len(latensi_list)} frame) ===")
    print(f"Rata-rata Latensi : {rata_lat:.2f} ms")
    print(f"Rata-rata FPS     : {1000 / rata_lat:.2f} FPS")