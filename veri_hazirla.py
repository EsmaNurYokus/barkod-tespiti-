"""barkod.zip dosyasını barkod_dataset/ klasörüne açar ve eğitim için data.yaml yazar.

Veri seti: https://universe.roboflow.com/sha1/barcode-detection-test-slny9 (CC BY 4.0)
"""
import zipfile
from pathlib import Path

PROJE_DIZINI = Path(__file__).resolve().parent
ZIP = PROJE_DIZINI / "barkod.zip"
HEDEF = PROJE_DIZINI / "barkod_dataset"


def main():
    if not ZIP.exists():
        raise SystemExit(f"{ZIP.name} bulunamadı. Veri setini Roboflow'dan indirip proje klasörüne koyun.")
    if not (HEDEF / "train" / "images").exists():
        print(f"{ZIP.name} açılıyor -> {HEDEF} ...")
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(HEDEF)

    # Roboflow'un data.yaml'ındaki göreli yollar ("../train/images") ultralytics ile
    # sorun çıkardığı için mutlak 'path' içeren yeni bir dosya yazıyoruz.
    (HEDEF / "data.yaml").write_text(
        f"path: {HEDEF.as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "nc: 1\n"
        "names: ['Barcode']\n",
        encoding="utf-8",
    )
    for bolum in ("train", "valid", "test"):
        print(f"{bolum}: {len(list((HEDEF / bolum / 'images').glob('*')))} görsel")
    print(f"Hazır: {HEDEF / 'data.yaml'}")


if __name__ == "__main__":
    main()
