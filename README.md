# TrafficTrack — Traffic Vehicle Detection, Tracking & Classification System

Aplikasi web deteksi, pelacakan multi-objek, klasifikasi 4 kategori transportasi darat (**Motor**, **Mobil**, **Minibus**, **Bus**), statistik lalu lintas, dan ekspor laporan Excel otomatis berbasis **YOLO Dual-Model**, **ByteTrack-style Velocity & IoU Tracking (`UnifiedVehicleTracker` / `CentroidTracker`)**, **KNN 12-Dimensi**, **OpenCV**, **FastAPI**, dan **JavaScript**.

---

## Identitas Kelompok
| No | Nama Mahasiswa | NIM |
|---:|---|---|
| 1 | **Raflian Taofiq Z.M** | `24.01.53.0008` |
| 2 | **Jonathan Andrean S** | `24.01.53.0007` |
| 3 | **Aditya Bagas P** | `24.01.53.0003` |

---

## Kesesuaian Fitur dengan Ketentuan UAS
Proyek ini mengimplementasikan seluruh alur **Traffic Vehicle Detection and Monitoring System** dan memperluasnya ke antarmuka web modern (**FastAPI + Vanilla JS** yang lebih ringan dari Streamlit saat streaming video hasil) beserta mode edukasi bertahap:

| Aspek Ketentuan UAS | Implementasi di TrafficTrack |
|---|---|
| **1. Video Detection** | Unggah atau pilih rekaman lalu lintas `.mp4`/`.webm`/`.mov`/`.avi`, tentukan potongan detik uji (`Cepat 20 dtk`, `Standar 65 dtk`, `Video penuh`), dan tampilkan kotak deteksi + ID unik + skor keyakinan per kendaraan. |
| **2. Vehicle Counting (Garis Virtual)** | Penghitungan dilakukan tepat **1 kali** saat titik pusat kendaraan melewati garis virtual **`P1 → P2`** yang dapat diseret bebas di kanvas (bukan dihitung berulang per frame YOLO), dilengkapi histeresis `LineCounter` (`deadzone`), `cooldown_sec`, *jumper rescue*, dan filter anti-duplikat geometris. |
| **3. Kategori Kendaraan** | Disesuaikan dengan karakteristik video CCTV jalan raya menjadi 4 kelas utama: **Motor**, **Mobil**, **Minibus**, dan **Bus** menggunakan **KNN 12-Dimensi terkalibrasi perspektif** ([`models/knn_vehicle_dataset.npz`](models/knn_vehicle_dataset.npz)). |
| **4. Dashboard Analitik** | Pemutar video MP4 H.264, 4 kartu KPI utama (Total Melintas + Arah, Jenis Terklasifikasi, Kendaraan Terlacak + Keyakinan, Kecepatan Olah FPS), diagram tren arus per 15 detik/menit (SVG), batang proporsi jenis kendaraan, kesimpulan otomatis, dan 3 tab tabel interaktif (*Riwayat melintas* klik-untuk-*seek* video, *Pergerakan individu*, *Bandingkan model*). |
| **5. Excel Reporting** | Menghasilkan file `.xlsx` rapi dengan **5 worksheet** (melampaui syarat minimum 3 worksheet wajib) beserta grafik tersemat: `ringkasan`, `per_menit`, `Detail kendaraan`, `Analisis_Pergerakan`, dan `Perbandingan_Model`. |

---

## Fitur Utama Sistem

### 1. Mesin Deteksi, Pelacakan, dan Klasifikasi ([`engine.py`](engine.py))
- **Dual-Model YOLO Fusion**: Memadukan bobot utama `yolov8s-visdrone.pt` (peka pada sudut CCTV tinggi dan kendaraan kecil/motor jauh) dengan `yolo11s.pt` (COCO) untuk mengoreksi kelas mobil MPV/SUV dan bus besar secara akurat di GPU CUDA (FP16 adaptif + batch paralel 3-thread).
- **Pemulih Motor Gelap (`motor_bs`)**: Menggabungkan pengurangan latar belakang MOG2 adaptif dengan deteksi tepi **Sobel** untuk menangkap sepeda motor berpakaian gelap yang sering luput saat berada di bayangan aspal atau keramaian (*crowd*).
- **Pelacakan Cerdas & Anti-Duplikat**:
  - `UnifiedVehicleTracker` dengan pencocokan **Hungarian Algorithm (`linear_sum_assignment`)**, prediksi kecepatan (*velocity coasting* saat tertutup kabel hingga 6 frame), pengaman IoU, serta pencegahan lompatan ID mundur di antrean macet.
  - Penolakan kotak ganda (*twin-box*), tumpukan pengendara+motor, fragmen motor di dalam kabin mobil, serta pemblokiran area non-jalan (`is_in_road_corridor`) seperti trotoar, Pos Polisi, daun pohon palem, dan watermark `GAJAHMADA`.
- **Klasifikasi Pergerakan**: Otomatis mengelompokkan kecepatan menjadi **Berhenti / Macet**, **Melaju Normal**, dan **Melaju Cepat**.

### 2. Mode Pembelajaran 8 Tahap (`T1–T8`)
Selain mode produksi penuh, antarmuka menyediakan tombol **Belajar tahap T1 ke T8** untuk meninjau alur pengolahan citra langkah demi langkah:
1. **1. Video Asli** — Menayangkan video sumber untuk evaluasi kualitas gambar dan sudut kamera.
2. **2. Hapus Background** — Memisahkan objek bergerak dari latar jalan (MOG2, KNN, atau selisih antarframe).
3. **3. Grayscale** — Konversi ke skala keabuan (+ opsional peningkatan kontras **CLAHE**).
4. **4. Canny** — Ekstraksi peta tepi biner khusus menggunakan algoritma **Canny**.
5. **5. Moving Object** — Menandai setiap kendaraan bergerak dengan kotak hijau tanpa ID untuk pengecekan kelengkapan objek dan *crowd*.
6. **6. Bounding Box** — Menampilkan kotak berwarna sesuai jenis KNN, nomor ID unik, dan nilai keyakinan.
7. **7. Centeroid** — Melacak koordinat titik pusat `(x,y)` kendaraan beserta garis jejak (*trail*) arah geraknya.
8. **8. Yolo/Bytrack/KNN** — Pipeline lengkap pelacakan, klasifikasi 4 kelas, penghitungan lintas garis virtual, analitik, dan laporan Excel.

### 3. Antarmuka Web & API ([`app.py`](app.py) & [`static/`](static/))
- **Kalibrasi Interaktif**: Geser titik hijau **P1** dan **P2** langsung pada pratinjau video atau pakai preset garis mendatar/tegak.
- **Pratinjau & Streaming Ringan**: Progress bar real-time (`FPS`, jumlah melintas, pratinjau JPEG), pemutar video H.264 berkompresi streaming (*keyframe* tiap 1 detik), serta unduh video `.mp4` dan laporan `.xlsx`.
- **Filter & Eksplorasi Data**: Klik jenis kendaraan pada proporsi untuk menyaring tabel, sortir berdasarkan waktu/keyakinan/kecepatan, serta klik baris pada *Riwayat melintas* untuk langsung melompat ke detik kejadian di pemutar video.

### 4. Format Laporan Excel (`.xlsx`)
1. `ringkasan` — Kartu angka utama, tabel & grafik proporsi kelas, kesimpulan analisis otomatis, sebaran kecepatan, tren arus per interval (+ grafik garis), dan info teknis model.
2. `per_menit` — Volume kendaraan tiap menit untuk ke-4 kolom jenis (`motor`, `mobil`, `minibus`, `bus`) dan total per menit + grafik batang.
3. `Detail kendaraan` — Waktu video, menit ke, Track ID, jenis kendaraan, confidence, arah lintasan, kecepatan (`px/s`), status gerak, dan ringkasan sisi kanan.
4. `Analisis_Pergerakan` — Rincian jejak setiap ID unik (durasi terlihat, jarak tempuh pixel, status melintas garis) + grafik distribusi kecepatan.
5. `Perbandingan_Model` — Histori perbandingan antar pengujian/model/tahap dalam satu sesi.

---

## Menjalankan Secara Lokal

### Prasyarat
- Python `3.10+`
- GPU NVIDIA (CUDA) direkomendasikan untuk kecepatan optimal, atau CPU sebagai fallback otomatis

### Langkah Menjalankan
```bash
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Buka browser lalu akses `http://127.0.0.1:8000`.

---

## Menjalankan di Google Colab (T4 / L4 GPU)
1. Buka [`TrafficTrack_Colab.ipynb`](TrafficTrack_Colab.ipynb) di Google Colab.
2. Pilih menu **Runtime > Change runtime type > `T4 GPU` > Save**.
3. Clone repository ini atau unggah folder project ke Google Drive (`MyDrive/TrafficTrack` atau `MyDrive/UAS Animal Detection`).
4. Jalankan **Cell 1**, **Cell 2**, dan **Cell 3** berurutan untuk memperoleh URL publik `https://....trycloudflare.com` yang dapat langsung diuji coba oleh tim.

---

## Struktur File Proyek
- `app.py` — Backend API FastAPI, manajemen job latar belakang, preload model, streaming video, dan unduh Excel.
- `engine.py` — Pipeline inti YOLO Dual-Model, `MotionAnalyzer`, `TrafficKNNClassifier`, `UnifiedVehicleTracker`, `CentroidTracker`, `LineCounter`, FFmpeg writer, dan generator Excel.
- `static/` — Antarmuka frontend (`index.html`, `app.js`, `styles.css`, `base.css`, `tokens.css`).
- `models/` — Dataset terlatih KNN 12-dimensi (`knn_vehicle_dataset.npz`) dan laporan pelatihan (`knn_training_report.json`).
- `scripts/` — Skrip pendukung pelatihan/scraping fitur KNN (`scrape_and_train_knn.py`).
- `tests/` — Suite pengujian otomatis (`test_core.py`).
- `TrafficTrack_Colab.ipynb` — Notebook runner siap pakai di Google Colab.
- `Dokumentasi_Teknis_TrafficTrack.pdf` — Dokumen penjelasan rinci komponen AI/Web serta analisis masalah & penanganannya.

## Pengujian & Verifikasi
Jalankan suite pengujian terpadu untuk memverifikasi pelacakan, garis hitung, klasifikasi KNN, ekspor Excel, seluruh tahap `T1–T8`, dan endpoint FastAPI:
```bash
python -u tests/test_core.py
```
