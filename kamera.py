"""Bilgisayar kamerasından canlı barkod tespiti.

Kullanım:
    python kamera.py                      # varsayılan kamera, last640.pt
    python kamera.py --kamera 1           # ikinci kamera
    python kamera.py --model best.pt --conf 0.4

Çıkış için pencere açıkken 'q' veya ESC, ekran görüntüsü için 's'.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJE_DIZINI = Path(__file__).resolve().parent


def argumanlar():
    p = argparse.ArgumentParser(description="Kamera ile canlı barkod tespiti")
    p.add_argument("--model", default=str(PROJE_DIZINI / "last640.pt"), help="YOLO ağırlık dosyası")
    p.add_argument("--kamera", type=int, default=0, help="Kamera indeksi")
    p.add_argument("--conf", type=float, default=0.5, help="Güven eşiği")
    p.add_argument("--imgsz", type=int, default=640, help="Çıkarım görüntü boyutu")
    return p.parse_args()


def kamera_ac(indeks):
    # Windows'ta DirectShow daha hızlı açılır; açılmazsa varsayılan arka uca dön.
    cap = cv2.VideoCapture(indeks, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(indeks)
    if not cap.isOpened():
        raise SystemExit(f"Kamera açılamadı (indeks {indeks}).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main():
    args = argumanlar()
    model = YOLO(args.model)
    cap = kamera_ac(args.kamera)
    pencere = "Barkod Tespiti - cikis: q"
    onceki = time.time()

    try:
        while True:
            ok, kare = cap.read()
            if not ok:
                print("Kameradan görüntü alınamadı.")
                break

            sonuc = model.predict(kare, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
            cizili = sonuc.plot()

            simdi = time.time()
            fps = 1.0 / max(simdi - onceki, 1e-6)
            onceki = simdi
            bilgi = f"Barkod: {len(sonuc.boxes)}  FPS: {fps:.1f}"
            cv2.putText(cizili, bilgi, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            cv2.imshow(pencere, cizili)
            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), 27):
                break
            if tus == ord("s"):
                dosya = PROJE_DIZINI / f"yakalama_{int(simdi)}.jpg"
                cv2.imwrite(str(dosya), cizili)
                print(f"Kaydedildi: {dosya}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
