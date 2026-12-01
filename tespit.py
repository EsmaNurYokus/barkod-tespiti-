"""Fotoğraf, klasör veya video üzerinde barkod tespiti.

Kullanım:
    python tespit.py resim.jpg
    python tespit.py resimler_klasoru/
    python tespit.py video.mp4 --conf 0.4

Sonuçlar runs/detect/ altına kaydedilir.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

PROJE_DIZINI = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description="Dosya üzerinde barkod tespiti")
    p.add_argument("kaynak", help="Resim, klasör veya video yolu")
    p.add_argument("--model", default=str(PROJE_DIZINI / "last640.pt"))
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    model = YOLO(args.model)
    for sonuc in model.predict(args.kaynak, conf=args.conf, imgsz=args.imgsz, save=True, stream=True, verbose=False):
        print(f"{Path(sonuc.path).name}: {len(sonuc.boxes)} barkod")
    print("Çizilmiş görseller runs/detect/ klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
