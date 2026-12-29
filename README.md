# TrafficTrack — Land Transport Detection, Tracking & KNN Classification

Sistem deteksi, pelacakan, klasifikasi 4 kelas transportasi darat (**Motor**, **Mobil**, **Minibus**, **Bus**), dan penghitungan lintasan garis virtual berbasis **YOLO Dual-Model (`yolov8s-visdrone.pt` + `yolo11s.pt`)**, **UnifiedVehicleTracker / CentroidTracker**, **KNN 12-Dimensi**, **OpenCV**, serta antarmuka web **FastAPI + JavaScript**.

## Fitur Utama
- **8 Tahap Analisis (`T1–T8`)**: Video Asli (T1), Hapus Background MOG2/KNN/Diff (T2), Grayscale (T3), Canny (T4), Moving Object (T5), Bounding Box (T6), Centeroid (T7), dan Yolo/Bytrack/KNN (T8).
- **Dual-Model Fusion + KNN 4-Kelas**: Memadukan `yolov8s-visdrone.pt` dengan `yolo11s.pt`, pemulih motor gelap berbasis gradien Sobel (`motor_bs`), serta klasifikasi KNN terkalibrasi perspektif (`models/knn_vehicle_dataset.npz`).
- **Pelacakan & Garis Hitung Virtual**: Histeresis `LineCounter`, *velocity coasting*, dedup kotak ganda, dan pemblokiran area non-jalan (trotoar, pos polisi, daun palem, watermark).
- **Antarmuka Web & Laporan Excel**: Kalibrasi garis `P1–P2` interaktif, pratinjau langsung, pemutar MP4 H.264, grafik arus kendaraan SVG, tabel *click-to-seek*, dan ekspor Excel `.xlsx` multi-sheet.

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Buka browser ke `http://127.0.0.1:8000`.

## Menjalankan di Google Colab (T4 GPU)
1. Buka [`TrafficTrack_Colab.ipynb`](TrafficTrack_Colab.ipynb) di Google Colab dan pilih **Runtime > Change runtime type > T4 GPU**.
2. Clone repository ini atau unggah folder project ke Google Drive (`MyDrive/TrafficTrack` atau `MyDrive/UAS Animal Detection`).
3. Jalankan Cell 1, Cell 2, dan Cell 3 untuk mendapatkan tautan web publik.

## Verifikasi & Dokumentasi
- Jalankan pengujian terpadu: `python -u tests/test_core.py`
- Dokumentasi teknis lengkap tersedia di [`Dokumentasi_Teknis_TrafficTrack.pdf`](Dokumentasi_Teknis_TrafficTrack.pdf).
