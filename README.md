# Depo Barkod Tespiti (YOLO11)

Depolarda barkodları görüntüden otomatik tespit eden bir yapay zeka projesi.
Model, Ultralytics **YOLO11n** üzerine barkod veri setiyle eğitildi ve bilgisayar
kamerasından canlı olarak çalışır.

## Sonuçlar

`last640.pt` modelinin, eğitimde kullanılmayan test setindeki (277 görsel) başarımı:

| Precision | Recall | mAP50 | mAP50-95 | Hız (RTX 4080) |
|---|---|---|---|---|
| 0.985 | 1.000 | 0.993 | 0.892 | ~3 ms / görsel |

## Kurulum

```bash
pip install -r requirements.txt
```

GPU ile çalıştırmak için CUDA destekli PyTorch kurulu olmalıdır (CPU'da da çalışır, daha yavaştır).

## Kullanım

### Canlı kamera

```bash
python kamera.py
```

- `q` / `ESC`: çıkış
- `s`: o anki kareyi kaydet
- Seçenekler: `--kamera 1` (başka kamera), `--conf 0.4` (güven eşiği), `--model dosya.pt`

### Fotoğraf / klasör / video

```bash
python tespit.py ornek.jpg
python tespit.py resimler/
```

Çizilmiş sonuçlar `runs/detect/` altına kaydedilir.

## Modeli yeniden eğitme

1. Veri setini [Roboflow - Barcode Detection Test](https://universe.roboflow.com/sha1/barcode-detection-test-slny9)
   sayfasından YOLOv11 formatında indirip `barkod.zip` adıyla proje klasörüne koyun.
2. Veriyi hazırlayın:
   ```bash
   python veri_hazirla.py
   ```
3. Eğitin (aşamalı: önce 640, sonra yüksek çözünürlükte ince ayar):
   ```bash
   python egit.py --imgsz 640
   python egit.py --model last640.pt --imgsz 960
   ```

Veri seti: 14.100 eğitim, 692 doğrulama, 277 test görseli, tek sınıf (`Barcode`).

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `last640.pt` | Eğitilmiş model (640 px) |
| `kamera.py` | Kameradan canlı barkod tespiti |
| `tespit.py` | Dosyalar üzerinde barkod tespiti |
| `veri_hazirla.py` | Veri setini açar, `data.yaml` oluşturur |
| `egit.py` | Model eğitimi |

## Lisans

Veri seti Roboflow üzerinden CC BY 4.0 lisansıyla paylaşılmıştır.
