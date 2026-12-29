# TrafficTrack — Traffic Vehicle Detection, Tracking & Classification System

Aplikasi web deteksi, pelacakan multi-objek, klasifikasi 4 kategori transportasi darat (**Motor**, **Mobil**, **Minibus**, **Bus**), statistik lalu lintas, video output H.264 siap unduh, dan ekspor laporan Excel otomatis berbasis **YOLO Dual-Model**, **ByteTrack-style Velocity & IoU Tracking (`UnifiedVehicleTracker` / `CentroidTracker`)**, **KNN 12-Dimensi**, **OpenCV**, **FastAPI**, dan **JavaScript**.

---

## Identitas Kelompok
| No | Nama Mahasiswa | NIM |
|---:|---|---|
| 1 | **Raflian Taofiq Z.M** | `24.01.53.0008` |
| 2 | **Jonathan Andrean S** | `24.01.53.0007` |
| 3 | **Aditya Bagas P** | `24.01.53.0003` |

---

## Kesesuaian Fitur dengan Ketentuan UAS
Proyek ini mengimplementasikan seluruh ketentuan **Traffic Vehicle Detection and Monitoring System** dan memperluasnya ke antarmuka web modern (**FastAPI + Vanilla JS** yang lebih ringan dari Streamlit saat streaming video hasil) beserta mode edukasi bertahap:

| Aspek Ketentuan UAS | Implementasi di TrafficTrack |
|---|---|
| **1. Video Detection** | Unggah atau pilih rekaman lalu lintas `.mp4`/`.webm`/`.mov`/`.avi`, tentukan potongan detik uji (`Cepat 20 dtk`, `Standar 65 dtk`, `Video penuh`), dan tampilkan kotak deteksi + ID unik + skor keyakinan per kendaraan. |
| **2. Vehicle Counting (Garis Virtual)** | Penghitungan dilakukan tepat **1 kali** saat titik pusat kendaraan melewati garis virtual **`P1 → P2`** yang dapat diseret bebas di kanvas (bukan dihitung berulang per frame YOLO), dilengkapi histeresis `LineCounter` (`deadzone`), `cooldown_sec`, *jumper rescue*, dan filter anti-duplikat geometris. |
| **3. Kategori Kendaraan** | Disesuaikan dengan karakteristik video CCTV jalan raya menjadi 4 kelas utama: **Motor**, **Mobil**, **Minibus**, dan **Bus** menggunakan **KNN 12-Dimensi terkalibrasi perspektif** ([`models/knn_vehicle_dataset.npz`](models/knn_vehicle_dataset.npz)). |
| **4. Dashboard Analitik** | Pemutar video MP4 H.264, 4 kartu KPI utama (Total Melintas + Arah, Jenis Terklasifikasi, Kendaraan Terlacak + Keyakinan, Kecepatan Olah FPS), diagram tren arus per 15 detik/menit (SVG), batang proporsi jenis kendaraan, kesimpulan otomatis, dan 3 tab tabel interaktif (*Riwayat melintas* klik-untuk-*seek* video, *Pergerakan individu*, *Bandingkan model*). |
| **5. Excel Reporting** | Menghasilkan file `.xlsx` rapi dengan **5 worksheet** (melampaui syarat minimum 3 worksheet wajib) beserta grafik tersemat: `ringkasan`, `per_menit`, `Detail kendaraan`, `Analisis_Pergerakan`, dan `Perbandingan_Model`. |
| **6. Video Output & Unduh Video** | Menyimpan video hasil deteksi lengkap (kotak, ID, label kelas, jejak lintasan, garis batas, dan papan HUD) ke format **MP4 H.264 (`libx264`, `-movflags +faststart`)** terkompresi agar ringan diputar langsung di browser maupun diunduh lewat tombol **Unduh video** (`/api/jobs/{job_id}/video?download=1`). |

---

## Arsitektur Lengkap Sistem

TrafficTrack memisahkan lapisan antarmuka web (`static/`), orkestrator API (`app.py`), dan pipeline pemrosesan visi komputer paralel 3-*thread* (`engine.py`) agar UI tetap responsif saat GPU memproses video.

```mermaid
flowchart LR
    UI["Browser Web UI (HTML + JS + Canvas P1-P2)"] -->|"POST /api/jobs/start (JSON Config)"| API["FastAPI Backend (app.py)"]
    API -->|"Worker Thread"| T1

    subgraph PIPE["Pipeline Pemrosesan Paralel 3-Thread (engine.py)"]
        direction LR
        T1["Thread 1: Baca Video + ROI + Resize + CLAHE (OpenCV)"] --> T2["Thread 2: Batch GPU CUDA / CPU (YOLOv8s-VisDrone + YOLO11s)"]
        T2 --> T3["Thread 3: Koridor Jalan, motor_bs Sobel, KNN 12D, Tracker, LineCounter, Render Frame"]
    end

    T3 -->|"Update Status + Preview JPG"| API
    API -->|"Polling GET /api/jobs/job_id tiap 300ms"| UI
    T3 -->|"FFmpeg libx264 MP4"| VID["Video Hasil (.mp4)"]
    T3 -->|"XlsxWriter 5 Worksheet"| XLS["Laporan Excel (.xlsx)"]
    VID -->|"GET /video (Inline Stream / ?download=1)"| UI
    XLS -->|"GET /excel (Download .xlsx)"| UI
```

### Lapisan Arsitektur & Alur Data
1. **Frontend (`static/index.html`, `static/app.js`, CSS tokens)**:
   - Menampilkan frame awal video di `<canvas>` untuk kalibrasi garis **`P1`–`P2`**.
   - Mengirim payload konfigurasi (`video_id`, `model_path`, `conf`, `imgsz`, `frame_stride`, `analysis_stage`, koordinat garis) ke backend, melakukan *polling* progres tiap **300 ms**, merender grafik SVG dan tabel interaktif, serta memutar atau mengunduh hasil `.mp4` dan `.xlsx`.
2. **Backend API (`app.py`)**:
   - Menyediakan endpoint REST ringan: `/api/system` (info CUDA/CPU), `/api/videos`, `/api/models`, `/api/upload-video`, `/api/upload-model`, `/api/frame-preview`, `/api/tugas2-inspect`, `/api/jobs/start`, `/api/jobs/{job_id}`, `/api/jobs/{job_id}/preview.jpg`, `/api/jobs/{job_id}/video` (streaming *inline* dengan cache & mode unduh `?download=1`), `/api/jobs/{job_id}/excel`, `/api/jobs/{job_id}/stop`, dan `/api/comparison/reset`.
   - Mendukung pemanasan model awal saat startup (`TRAFFICTRACK_PRELOAD=1`) agar eksekusi pertama di cloud/Colab langsung cepat.
3. **Engine Pemrosesan (`engine.py`)**:
   - Menjalankan *reader thread* (`cv2.VideoCapture` + `detect_content_roi` + resize), *inference loop* batch GPU (FP16 adaptif & ukuran batch menyesuaikan VRAM), dan *postprocess worker* (klasifikasi KNN, pelacakan, dedup kotak ganda, `LineCounter`, rendering HUD, serta pipa **FFmpeg H.264** via `BrowserVideoWriter`).

---

## Penjelasan Komponen & Konsep Inti

### 1. YOLO (*You Only Look Once*)
- **Apa itu:** Algoritma deteksi objek berbasis *deep learning* yang memindai seluruh frame dalam satu kali proses untuk memprediksi lokasi *bounding box*, label awal, dan skor keyakinan (*confidence*).
- **Fungsi & Cara Kerja di Sistem:**
  - Sebelum inferensi, `detect_content_roi` memangkas area hitam kiri-kanan (*pillarbox*) serta pita jam di atas agar GPU fokus ke area jalan aktif.
  - Menggunakan **Dual-Model Fusion**: model utama **`yolov8s-visdrone.pt`** (terlatih dari sudut pandang kamera atas/CCTV sehingga sensitif terhadap motor dan mobil kecil di kejauhan) dikombinasikan dengan model pendamping **`yolo11s.pt`** (COCO) yang mengoreksi bias label `van/truck` VisDrone pada mobil MPV/SUV serta memperkuat deteksi bus besar.
  - Label awal dari YOLO kemudian disaring koridor jalan dan disempurnakan oleh **KNN 12-Dimensi** (`TrafficKNNClassifier`) menjadi 4 kelas: **motor**, **mobil**, **minibus**, dan **bus**.

### 2. ByteTrack (*Bytrack*) & `UnifiedVehicleTracker`
- **Apa itu:** Pendekatan *Multi-Object Tracking* yang mempertahankan deteksi ber-skor rendah (*low-confidence detections*) saat proses pencocokan frame agar nomor ID kendaraan tidak putus meski skornya turun sesaat akibat tertutup kabel listrik atau bayangan.
- **Fungsi & Cara Kerja di Sistem:**
  - Diterapkan melalui penurunan ambang terkalibrasi (`yolo_conf`) bersama kelas `UnifiedVehicleTracker` (`engine.py`) yang memadukan **Hungarian Algorithm (`linear_sum_assignment`)**, jarak posisi prediksi kecepatan (`vx, vy`), serta tumpang-tindih kotak (**IoU**).
  - Fitur ***velocity coasting*** (`coast_frames=6`) menjaga ID tetap hidup selama maksimal 6 frame saat kendaraan terhalang kabel/kendaraan lain, sambil mencegah track motor mencuri ID mobil atau track depan melompat mundur menyedot antrean di belakangnya (`back_tol`).

### 3. Bounding Box (Tahap 6)
- **Apa itu:** Kotak pembatas persegi panjang `[x1, y1, x2, y2]` yang menandai posisi serta ukuran tiap kendaraan pada gambar.
- **Fungsi & Cara Kerja di Sistem:**
  - Pada **Tahap 6 (Bounding Box)** dan **Tahap 8**, tiap kotak diwarnai sesuai kelas (**Amber** untuk motor, **Hijau** untuk mobil, **Biru** untuk minibus, **Merah** untuk bus) lengkap dengan nomor ID (`#148`), kelas KNN, dan skor keyakinan.
  - Sistem menyaring kotak duplikat/bertumpuk (`_is_twin_vehicle_box` dan `_dedup_resolved_obs`) agar 1 mobil yang terpotong kabel atau 1 motor+pengendara tidak memunculkan kotak ganda, serta mengunci stabilitas label lewat histeresis suara lintas-frame.

### 4. Centeroid / Centroid (Tahap 7)
- **Apa itu:** Titik pusat koordinat tengah sebuah *bounding box*, dihitung dari `cx = (x1 + x2) / 2` dan `cy = (y1 + y2) / 2`.
- **Fungsi & Cara Kerja di Sistem:**
  - Pada **Tahap 7 (Centeroid)**, `CentroidTracker` melacak perpindahan titik pusat tiap kendaraan (dilengkapi konsistensi grup motor/non-motor, penjagaan IoU, dan penghapusan ID yang keluar batas frame), lalu menggambar titik tengah `(cx, cy)` beserta **garis jejak lintasan (*trail*)** untuk memantau arah gerak kendaraan.
  - Pada **Tahap 8**, transisi posisi titik pusat dari satu sisi garis virtual **`P1 → P2`** ke sisi seberangnya menjadi pemicu resmi `LineCounter` untuk menghitung 1 kendaraan melintas.

### 5. FastAPI + JavaScript (`app.py` + `static/`)
- **Apa itu:** Kombinasi **FastAPI** (framework web Python berkecepatan tinggi di server/backend) dan **JavaScript murni** (di browser/frontend) untuk menghadirkan antarmuka real-time yang ringan tanpa beban re-render penuh ala dashboard sinkron.
- **Fungsi & Cara Kerja di Sistem:**
  - Saat user klik **Mulai analisis**, JS mengirim konfigurasi JSON ke `POST /api/jobs/start`. FastAPI langsung mengembalikan `job_id` dan menjalankan `run_detection_job` di *background thread*.
  - JS memantau progres setiap **300 ms** via `GET /api/jobs/{job_id}` dan memperbarui thumbnail pratinjau `/preview.jpg`, bar progres, FPS, grafik SVG, tabel interaktif, hingga pemutar MP4 streaming dan tombol **Unduh video** / **Unduh Excel**.

### 6. Remove Background / Hapus Background (Tahap 2)
- **Apa itu:** Teknik pengurangan latar belakang (*background subtraction*) untuk memisahkan piksel objek yang bergerak (kendaraan = putih) dari latar statis yang diam (aspal, marka jalan = hitam).
- **Fungsi & Cara Kerja di Sistem:**
  - Di `MotionAnalyzer`, sistem menyediakan metode **MOG2 adaptif**, **KNN adaptif**, dan **Selisih antarframe (`diff`)**, lalu menyaringnya dengan masker koridor jalan (`_build_road_corridor_mask`) dan operasi morfologi (`MORPH_CLOSE`).
  - Pada mode YOLO + KNN, teknik MOG2 khusus bernama **`motor_bs`** dipakai bersama filter tepi gradien Sobel untuk menyelamatkan sepeda motor berjaket gelap yang sering dianggap bayangan oleh background subtractor standar.

### 7. Grayscale (Tahap 3)
- **Apa itu:** Konversi gambar berwarna 3-channel (BGR) menjadi citra intensitas kecerahan 1-channel (`0–255`, hitam sampai putih) memakai `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`.
- **Fungsi & Cara Kerja di Sistem:**
  - Mengurangi kompleksitas data warna dari 3 channel menjadi 1 channel agar algoritma klasik (MOG2, blur Gaussian `5x5`, dan deteksi tepi Canny) bekerja jauh lebih cepat dan stabil.
  - Dapat dipadukan dengan opsi **CLAHE** (`apply_clahe_bgr` pada channel *L* ruang warna *Lab*) untuk meratakan kontras lokal di area gelap/terang sebelum masuk ke tahap berikutnya.

### 8. Deteksi Tepi Canny (Tahap 4)
- **Apa itu:** Algoritma deteksi tepi multi-tahap (`cv2.Canny`) yang mencari perubahan intensitas piksel tajam untuk memetakan garis batas (*outline*) kendaraan dan struktur jalan dalam bentuk gambar biner.
- **Fungsi & Cara Kerja di Sistem:**
  - Di `MotionAnalyzer`, citra grayscale yang sudah dihaluskan dengan *Gaussian blur* diproses oleh `cv2.Canny(blurred, lo, min(255, int(lo * 2.5)))` (*dual-threshold hysteresis*, `lo` diturunkan dari parameter `edge_thresh` UI) dan dibatasi masker koridor jalan untuk memvisualisasikan kepadatan garis tepi kendaraan.

---

## Mode Pembelajaran 8 Tahap (`T1–T8`)
Selain mode produksi penuh (**Tahap 8**), antarmuka menyediakan pilihan **Belajar tahap T1 ke T8**:
1. **1. Video Asli** — Menayangkan video sumber untuk mengecek sudut kamera dan kualitas pencahayaan.
2. **2. Hapus Background** — Visualisasi masker foreground hitam-putih pada area jalan aktif.
3. **3. Grayscale** — Tampilan citra monokrom jalan (+ opsional peningkatan kontras **CLAHE**).
4. **4. Canny** — Peta garis tepi biner hasil algoritma deteksi tepi Canny.
5. **5. Moving Object** — Menandai setiap kendaraan bergerak dengan kotak hijau tanpa nomor ID.
6. **6. Bounding Box** — Kotak berwarna per kelas + ID unik + klasifikasi KNN 4-kelas.
7. **7. Centeroid** — Titik pusat koordinat `(x,y)` + kotak tipis + jalur lintasan kendaraan.
8. **8. Yolo/Bytrack/KNN** — Pipeline lengkap pelacakan, klasifikasi, penghitungan lintas garis, analitik web, video MP4 unduhan, dan laporan Excel 5 worksheet.

---

## Format Laporan Excel (`.xlsx`)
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
- `app.py` — Backend API FastAPI, manajemen job latar belakang, preload model, streaming & unduh video MP4, dan ekspor Excel.
- `engine.py` — Pipeline inti YOLO Dual-Model, `MotionAnalyzer`, `TrafficKNNClassifier`, `UnifiedVehicleTracker`, `CentroidTracker`, `LineCounter`, `BrowserVideoWriter` (FFmpeg H.264), dan generator Excel.
- `static/` — Antarmuka frontend (`index.html`, `app.js`, `styles.css`, `base.css`, `tokens.css`).
- `models/` — Dataset terlatih KNN 12-dimensi (`knn_vehicle_dataset.npz`) dan laporan pelatihan (`knn_training_report.json`).
- `scripts/` — Skrip pendukung pelatihan/scraping fitur KNN (`scrape_and_train_knn.py`).
- `tests/` — Suite pengujian otomatis (`test_core.py`).
- `TrafficTrack_Colab.ipynb` — Notebook runner siap pakai di Google Colab.
- `Dokumentasi_Teknis_TrafficTrack.pdf` — Dokumen penjelasan rinci komponen AI/Web serta analisis masalah & penanganannya.

## Pengujian & Verifikasi
Jalankan suite pengujian terpadu untuk memverifikasi pelacakan, garis hitung, klasifikasi KNN, ekspor Excel, seluruh tahap `T1–T8`, unduhan MP4, dan endpoint FastAPI:
```bash
python -u tests/test_core.py
```
