"""YOLO11 barkod modeli eğitimi.

Proje aşamalı eğitildi: önce 640 çözünürlükte (last640.pt), ardından bu ağırlıklar
üzerinden daha yüksek çözünürlükte ince ayar.

Kullanım (önce: python veri_hazirla.py):
    python egit.py --imgsz 640                           # sıfırdan (yolo11n.pt ile) 640 eğitimi
    python egit.py --model last640.pt --imgsz 960        # 640 -> 960 ince ayar
    python egit.py --model runs/detect/train/weights/best.pt --imgsz 1248 --batch 8
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

PROJE_DIZINI = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description="Barkod modeli eğitimi")
    p.add_argument("--model", default="yolo11n.pt", help="Başlangıç ağırlıkları")
    p.add_argument("--data", default=str(PROJE_DIZINI / "barkod_dataset" / "data.yaml"))
    p.add_argument("--imgsz", type=int, default=640, help="32'nin katı olmalı (640, 960, 1248 ...)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=-1, help="-1: GPU belleğine göre otomatik")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--cache", action="store_true", help="Görselleri RAM'e önbelleğe al (çok bellek ister)")
    args = p.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"{args.data} yok. Önce 'python veri_hazirla.py' çalıştırın.")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=args.cache,
        device=args.device,
    )
    model.val(data=args.data, split="test", imgsz=args.imgsz)


if __name__ == "__main__":
    main()
