<div align="center">

# RET503 — Deteksi Balok PBL End-to-End (MLflow, Optimasi & ROS2 2D/3D)

### Fokus Laporan: Pertemuan 9–13 (Dilengkapi Konteks Model Champion PJ1)

| Keterangan | Informasi |
|---|---|
| **Nama / NIM** | Fairus / `4222401043` |
| **Mata Kuliah** | RET503 — Computer Vision and Deep Learning |
| **Jalur Praktik** | **Jalur B — Non-Jetson** (Windows P1–P11 · Ubuntu 24.04 + ROS2 Jazzy P12–P13) |
| **Objek / Kelas** | 3 balok PBL: `balok_hijautua`, `balok_hitam`, `balok_merahmuda` |
| **Model Champion (P9)** | `E1_pretrained` (`yolo26n.pt`, `epochs=30`, `imgsz=416`, `val_mAP50_95=0.9700`) |
| **Model Deploy (P11)** | `E1-onnx` (`champion/best.onnx`, `73.6 FPS` CPU, `mAP50-95=0.9673`, `conf=0.33`) |
| **Pengujian 3D (P13)** | Simulasi **Gazebo Harmonic RGB-D** (`40/60/80 cm`) + **Intel RealSense Asli** (`35/40/45 cm`) |

</div>

---

## Status Progres Lengkap

| Tahap | Topik | Lingkungan | Status | Hasil Utama |
|---|---|---|---|---|
| **PJ1 (P4–P7)** | Dataset 359 gambar, anotasi, split, latih `E1`–`E3` | Windows (RTX 3050) | ✅ Selesai | `E1_pretrained` terpilih (`val` & `test mAP50-95 = 0.970`) |
| **P9** | MLflow tracking (`pj1-4222401043`), `E4_epochs50`, pilih `champion` | Windows | ✅ Selesai | `E1_pretrained` → **`stage = champion`** |
| **P10** | Export ONNX & OpenVINO FP32, benchmark `batch=1` | Windows (CPU i5-13450HX) | ✅ Selesai | ONNX `73.8 FPS` vs PyTorch `58.4 FPS` |
| **P11** | OpenVINO INT8, pruning 30%, trade-off, pilih `deploy` | Windows (CPU i5-13450HX) | ✅ Selesai | `E1-onnx` → **`stage = deploy`** (`73.6 FPS`, `13.58 ms`, `p95 16.89 ms`) |
| **P12** | Node ROS2 `deteksi_node.py` + uji 3 kondisi cahaya + `logs/` | Ubuntu 24.04 + ROS2 Jazzy | ✅ Selesai | Stabil di 3 cahaya (`rata 37.1–40.5 ms`, `p95 39.6–46.1 ms`) + bugfix EOF |
| **P13** | Node ROS2 `posisi3d_node.py` + Gazebo & RealSense + RViz2 | Ubuntu 24.04 + ROS2 Jazzy | ✅ Selesai | Tabel *sim-to-real* lengkap + RViz2 RGB `PointCloud2` & `/posisi_objek` |

---

## Ringkasan Konteks — Asal Model Champion (PJ1)

Bagian ini hanya ringkasan singkat dari proyek PJ1 agar asal dataset dan bobot `champion` tetap jelas:
- **Dataset `dataset_v1`** (sidik jari label SHA-256: `DF16F37A14AC`): **359 gambar** (`train=251`, `val=71`, `test=37`, `0` masalah anotasi), 3 kelas: `balok_hijautua` (`119`), `balok_hitam` (`120`), `balok_merahmuda` (`120`).
- **Pelatihan:** YOLO26n pada **NVIDIA GeForce RTX 3050 6GB** (`batch=8`, `seed=0`, `epochs=30`).
- **Pemilihan baseline:** `E1_pretrained` (`imgsz=416`) mengungguli `E2_scratch` (`mAP50-95: 0.970` vs `0.688`) dan `E3_tuning` (`imgsz=640`, `mAP50-95: 0.961`), dengan hasil **`test` set (37 gambar): `mAP50 = 0.995` | `mAP50-95 = 0.970`**.

| Contoh Anotasi (3 Kelas) | Hasil Uji `test` Set (`E1_pretrained`) |
| :---: | :---: |
| ![Anotasi 3 kelas](README_ASSETS/01_contoh_anotasi_3kelas.jpg) | ![Test 3 kelas](README_ASSETS/07_hasil_test_3kelas.jpg) |

*(Arsip penuh PJ1 juga tersedia di [README_ASSETS/](README_ASSETS/) dan repo terpisah [RET503-PJ1](https://github.com/fairus1702/RET503-PJ1).)*

---

## 1. Pertemuan 9 — MLflow Tracking, `E4_epochs50`, & Pemilihan `champion`

Seluruh eksperimen (`E1_pretrained`, `E2_scratch`, `E3_tuning`, dan eksperimen baru `E4_epochs50`) dicatat ke experiment MLflow **`pj1-4222401043`** memakai [`08_catat_mlflow.py`](08_catat_mlflow.py) tanpa melatih ulang.

| Eksperimen | Perubahan | `epochs` | `imgsz` | `val_mAP50` | `val_mAP50_95` | Precision | Recall | Tag MLflow |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`E1_pretrained`** | Baseline | 30 | 416 | **`0.9939`** | **`0.9700`** | `0.9687` | **`0.9959`** | **`stage = champion`** |
| `E2_scratch` | Train from scratch | 30 | 416 | `0.9420` | `0.6880` | `0.9177` | `0.9524` | — |
| `E3_tuning` | `imgsz=640` | 30 | 640 | `0.9919` | `0.9613` | `0.9488` | `0.9770` | — |
| `E4_epochs50` | `epochs=50` *(dari E1)* | 50 | 416 | `0.9854` | `0.9665` *(ep 39)* | `0.9692` | `0.9861` | — |

**Hipotesis `E4_epochs50` & keputusan champion:** menambah epoch dari `30` ke `50` diharapkan menaikkan akurasi. Kenyataannya, walaupun `train_box_loss` (`0.314 → 0.301`) dan `val_box_loss` (`0.268 → 0.246`) sedikit turun, metrik deteksi utama (`val_mAP50_95`: `0.9700 → 0.9665`, terbaik di epoch 39 lalu turun ke `0.9611` di epoch 50; `val_mAP50`: `0.9939 → 0.9854`; `val_recall`: `0.9959 → 0.9861`) justru menurun. Karena itu **`E1_pretrained`** dipilih sebagai **`stage = champion`** (run ID `b32bc576284845c29da973c807dd7348`).

Dari `BoxF1_curve.png`, **ambang `conf` optimal adalah `0.329` (dibulatkan `0.33`) dengan puncak F1 = `0.98`** — nilai inilah yang dipakai di node ROS2 pada P12–P13.

| F1-Confidence Curve | Normalized Confusion Matrix | Training Results |
| :---: | :---: | :---: |
| ![BoxF1](docs/eval/BoxF1_curve.png) | ![CM](docs/eval/confusion_matrix_normalized.png) | ![Results](docs/eval/results.png) |

| Pencatatan MLflow | Daftar Run MLflow |
| :---: | :---: |
| ![P9 Terminal](docs/screenshots/p9_01_catat_mlflow_terminal.png) | ![P9 Runs](docs/screenshots/p9_02_mlflow_runs.png) |

| Compare E1 vs E4 (Plot) | Compare E1 vs E4 (Metrics) |
| :---: | :---: |
| ![P9 Plot](docs/screenshots/p9_03_compare_e1_vs_e4_plot.png) | ![P9 Metrics](docs/screenshots/p9_04_compare_e1_vs_e4_metrics.png) |

| Compare E1 vs E4 (Tags) | Champion Tag (`stage = champion`) |
| :---: | :---: |
| ![P9 Tags](docs/screenshots/p9_05_compare_e1_vs_e4_tags.png) | ![P9 Champion](docs/screenshots/p9_06_champion_tag.png) |

---

## 2. Pertemuan 10 — Konversi Model & Benchmark

Model champion `E1_pretrained` diambil lewat [`10_ambil_champion.py`](10_ambil_champion.py), diekspor ke **ONNX** dan **OpenVINO FP32** (`imgsz=416`), lalu diukur dengan [`10_benchmark.py`](10_benchmark.py) (`batch=1`, 10 pemanasan, 50 gambar val) di **Intel Core i5-13450HX (CPU)**:

| Model | Format | `mAP50-95` | Selisih vs Champion | FPS | Latency (ms) | Ukuran |
|---|---|---:|---:|---:|---:|---:|
| `E1-pt` | PyTorch | `0.9698` | `-0.0002` | `58.4` | `17.14` | `5.42 MB` |
| **`E1-onnx`** | **ONNX** | `0.9673` | `-0.0027` | **`73.8`** | **`13.55`** | `9.76 MB` |
| `E1-openvino` | OpenVINO FP32 | `0.9673` | `-0.0027` | `61.2` | `16.35` | `9.97 MB` |

| Ambil Champion & Export | Export ONNX & OpenVINO |
| :---: | :---: |
| ![P10 Export 1](docs/screenshots/p10_01_ambil_champion_export_onnx.png) | ![P10 Export 2](docs/screenshots/p10_02_export_onnx_openvino.png) |

| Benchmark 3 Model | Daftar 7 Run MLflow |
| :---: | :---: |
| ![P10 Bench](docs/screenshots/p10_03_benchmark_3_models.png) | ![P10 Runs](docs/screenshots/p10_04_mlflow_runs_7.png) |

| Compare 3 Model (Plot) | Compare 3 Model (Metrics) |
| :---: | :---: |
| ![P10 Plot](docs/screenshots/p10_05_compare_3_models_plot.png) | ![P10 Metrics](docs/screenshots/p10_06_compare_3_models_metrics.png) |

---

## 3. Pertemuan 11 — OpenVINO INT8, Pruning 30%, & Pilih `deploy`

Keempat format diukur ulang dalam satu perintah agar adil, ditambah eksperimen opsional **L1 unstructured pruning 30%** ([`11_pruning.py`](11_pruning.py)). Data mentah tersimpan di [`hasil_konversi.json`](hasil_konversi.json).

| Model | Format | `mAP50-95` | AP `hijautua` | AP `hitam` | AP `merahmuda` | FPS | Latency (ms) | p95 (ms) | Ukuran | Keputusan |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `E1-pt` | PyTorch | `0.9698` | `0.9889` | `0.9501` | `0.9702` | `58.9` | `16.97` | `18.70` | `5.42 MB` | Baseline |
| **`E1-onnx`** | **ONNX** | **`0.9673`** | **`0.9892`** | **`0.9460`** | **`0.9668`** | **`73.6`** | **`13.58`** | `16.89` | `9.76 MB` | **`stage = deploy`** |
| `E1-openvino` | OpenVINO FP32 | `0.9673` | `0.9892` | `0.9458` | `0.9670` | `65.8` | `15.19` | **`16.30`** | `9.97 MB` | — |
| `E1-openvino-int8` | OpenVINO INT8 | `0.9007` | `0.9183` | `0.8939` | `0.8899` | `70.3` | `14.22` | `23.48` | **`3.28 MB`** | Ditolak |
| `E1-pruned30` | PyTorch (pruned 30%) | `0.9188` | `0.9245` | `0.9151` | `0.9167` | `59.3` | `16.85` | `18.41` | `5.45 MB` | Pembanding |

**Alasan memilih `E1-onnx` (`champion/best.onnx`) sebagai `stage = deploy`:**
- **Tercepat & stabil:** `73.6 FPS` (`1.25×` PyTorch), latency `13.58 ms`, `p95 16.89 ms`, penurunan AP per kelas maksimal hanya `-0.0041` (`balok_hitam`).
- **`E1-openvino-int8` ditolak:** FPS rata-rata lebih lambat (`70.3`), `p95` paling lambat (`23.48 ms`), dan **seluruh kelas turun > 0,05** vs `E1-pt` (`balok_hijautua -0.0706`, `balok_hitam -0.0562`, `balok_merahmuda -0.0803`) karena kalibrasi hanya memakai 71 gambar val (rekomendasi OpenVINO > 300).
- **`E1-pruned30`:** tanpa fine-tuning ulang, `mAP50-95` turun `-0.0512` sementara ukuran (`5.45 MB`) dan FPS (`59.3`) tetap karena tensor tetap dense.

| Export OpenVINO INT8 | Benchmark 4 Model |
| :---: | :---: |
| ![P11 INT8](docs/screenshots/p11_01_export_int8.png) | ![P11 Bench](docs/screenshots/p11_02_benchmark_4_models.png) |

| Parallel Coordinates (4 Model) | Scatter Plot (`FPS` vs `val_mAP50_95`) |
| :---: | :---: |
| ![P11 Parallel](docs/screenshots/p11_04_compare_4_models_parallel.png) | ![P11 Scatter](docs/screenshots/p11_05_compare_4_models_scatter.png) |

| Compare 4 Model (Metrics) | Parallel Coordinates (5 Model + Pruning) |
| :---: | :---: |
| ![P11 Metrics](docs/screenshots/p11_06_compare_4_models_metrics.png) | ![P11 Pruning](docs/screenshots/p11_07_compare_5_models_pruning.png) |

| Daftar 8 Run MLflow | Deploy Tag (`stage = deploy` di `E1-onnx`) |
| :---: | :---: |
| ![P11 Runs](docs/screenshots/p11_03_mlflow_runs_8.png) | ![P11 Deploy](docs/screenshots/p11_08_deploy_tag_e1_onnx.png) |

---

## 4. Pertemuan 12 — Node ROS2 Deteksi & Uji 3 Kondisi Cahaya (Ubuntu 24.04 + ROS2 Jazzy)

Model deploy `champion/best.onnx` dijalankan di **Ubuntu 24.04.5 LTS + ROS2 Jazzy** menggunakan paket [`ros2/deteksi_sampah/`](ros2/deteksi_sampah/) (`ONNX Runtime 1.32.0 CPUExecutionProvider`, `imgsz=416`, `conf=0.33`, `numpy=1.26.4`, `cv_bridge`, `image_publisher`).
- Node menerbitkan kotak deteksi ke **`/deteksi`** (`vision_msgs/Detection2DArray`) dan kelas skor tertinggi ke **`/aksi_pemilah`** (`std_msgs/String`).
- **Model card & catatan perawatan:** tersedia di [`MODEL_CARD.md`](MODEL_CARD.md).

### 4.1 Tabel Hasil Uji Deteksi & Latency End-to-End (`publish_rate = 10 Hz`)

| Kondisi Uji | Terdeteksi Benar / Stabil? | Latency rata-rata (ms) | p95 (ms) | Distribusi `/aksi_pemilah` | Jumlah / Catatan Frame Gagal di `logs/` |
|---|---|---:|---:|---|---|
| `video_uji.mp4` (71 gambar val) | Ya, stabil | `41.4` | `44.9` | *(uji launch awal)* | **8 file** (**2 frame unik** berulang): keduanya **`balok_hitam`** — cahaya redup/kontras rendah, bayangan gelap menyatu, sudut miring |
| Cahaya normal (`video_normal.mp4`) | Ya, sangat stabil (1000 frame) | **`38.6`** *(36.6–41.1)* | **`42.8`** *(maks 47.4)* | `hijautua`: 64 (46.7%), `merahmuda`: 38 (27.7%), `hitam`: 35 (25.5%) | `0` frame *(lihat catatan logika `folder_ragu` di bawah)* |
| Cahaya redup (`video_redup.mp4`) | Ya, stabil (800 frame) | **`37.1`** *(35.5–40.9)* | **`39.6`** *(maks 43.1)* | `merahmuda`: 181 (100.0%) | `0` frame *(skor `balok_hitam` sempat turun di uji sampel ke `0.38`, namun `max(skor)` tetap ≥ `0.48`)* |
| Backlight / terang (`video_backlight.mp4`) | Ya, cukup stabil (1200 frame) | **`40.5`** *(36.5–46.0)* | **`46.1`** *(maks 52.8)* | `merahmuda`: 161 (98.8%), `hitam`: 2 (1.2%) | `0` frame *(di uji 6 frame awal, `balok_hitam` sempat hilang 2× akibat kilau/glare)* |

Log lengkap `/aksi_pemilah` tersimpan di [`docs/logs_p12/aksi_pemilah.txt`](docs/logs_p12/aksi_pemilah.txt).

### 4.2 Analisis Frame Ragu (`logs/`) & Kendala Teknis
1. **Penyebab 2 frame unik gagal/ragu di `video_uji.mp4`:** keduanya **`balok_hitam`** — kombinasi pencahayaan redup/kontras rendah, bayangan gelap yang menyatu dengan warna hitam, dan sudut pandang memanjang/miring *(bukan oklusi atau kelas tertukar)*.
2. **Kenapa `logs/{normal,redup,backlight}` berisi `0` frame?** Karena `deteksi_node.py` menggunakan syarat `not skor or max(skor) < self.conf + 0.15` (`< 0.48`). Saat 3 balok muncul bersamaan dan `balok_merahmuda` / `balok_hijautua` memiliki skor tinggi (`0.78–0.93`), `max(skor)` selalu ≥ `0.48` meskipun `balok_hitam` sempat turun skornya. *Saran perbaikan:* gunakan `min(skor)` pada iterasi berikutnya agar frame dengan 1 objek lemah tetap tercatat.
3. **Kenapa `/aksi_pemilah` didominasi `balok_merahmuda` di kondisi redup/backlight?** Karena `/aksi_pemilah` hanya mengambil **1 kelas skor tertinggi** per frame, dan `balok_merahmuda` paling tahan terhadap perubahan cahaya dibanding dua kelas lainnya.
4. **Bugfix `image_publisher_node` ROS2 Jazzy:** pada akhir video (EOF/loop), `image_publisher_node` sempat mengirim frame kosong (`0×0`) sehingga `cv2.imwrite` crash (`!_img.empty()`). Diperbaiki di [`deteksi_node.py`](deteksi_node.py) dengan menambahkan guard `if frame is None or frame.size == 0: return` dan `os.makedirs(self.folder, exist_ok=True)`.

### 4.3 Bukti Screenshot & Sampel Frame Ragu P12
| Bug EOF Sebelum Perbaikan (`video_uji.mp4`) | Uji Cahaya Normal (`video_normal.mp4`) |
| :---: | :---: |
| ![P12 Bug](docs/screenshots/p12_01_launch_video_uji_bug_eof.png) | ![P12 Normal](docs/screenshots/p12_02_uji_normal.png) |

| Uji Cahaya Redup (`video_redup.mp4`) | Uji Backlight / Terang (`video_backlight.mp4`) |
| :---: | :---: |
| ![P12 Redup](docs/screenshots/p12_03_uji_redup.png) | ![P12 Backlight](docs/screenshots/p12_04_uji_backlight.png) |

| Frame Ragu 1 (`balok_hitam`, `video_uji.mp4`) | Frame Ragu 2 (`balok_hitam`, `video_uji.mp4`) |
| :---: | :---: |
| ![Ragu 1](docs/logs_p12/ragu_balok_hitam_01.jpg) | ![Ragu 2](docs/logs_p12/ragu_balok_hitam_02.jpg) |

---

## 5. Pertemuan 13 — Posisi 3D & Perbandingan *Sim-to-Real* (Gazebo + Intel RealSense)

Node [`posisi3d_node.py`](posisi3d_node.py) menyinkronkan `/deteksi` dan citra depth ter-align dengan `ApproximateTimeSynchronizer` (`slop=0.05 s`), memisahkan objek dari latar (`percentile 10`, `tebal=0.05 m`), memproyeksikan balik piksel ke koordinat 3D `(X, Y, Z)` memakai intrinsik `CameraInfo`, menghitung orientasi lewat PCA, lalu menerbitkan **`/posisi_objek`** (`geometry_msgs/PointStamped`).

Pengujian dilakukan pada **2 lingkungan berbeda** (*sim-to-real*):

### 5.1 Sub-tabel A — Simulasi Gazebo Harmonic RGB-D (`40 / 60 / 80 cm`)
World simulasi dan bridge tersedia di [`simulasi_gazebo/p13_depth.sdf`](simulasi_gazebo/p13_depth.sdf) dan [`simulasi_gazebo/bridge.yaml`](simulasi_gazebo/bridge.yaml) (meja putih + 3 balok tinggi `4 cm`, `z_kamera = 0.44 / 0.64 / 0.84 m`, noise Gaussian `2 mm`).

| Jarak Sebenarnya (cm) | Z `balok_hijautua` (cm) | Galat `hijautua` (cm) | Z `balok_merahmuda` (cm) | Galat `merahmuda` (cm) | Z Gabungan (cm) | Galat Gabungan (cm) | Catatan |
|---:|---:|---:|---:|---:|---:|---:|---|
| **40** | `41.00` *(41.0 × 5)* | `+1.00` | `41.80` *(41.8 × 5)* | `+1.80` | **`41.40`** | **`+1.40`** | Stabil |
| **60** | `61.16` *(61.1–61.2)* | `+1.16` | `61.80` *(61.8 × 5)* | `+1.80` | **`61.48`** | **`+1.48`** | Stabil |
| **80** | `80.98` *(80.9–81.0)* | `+0.98` | `81.72` *(81.7–81.8)* | `+1.72` | **`81.35`** | **`+1.35`** | Stabil; `balok_hitam` tidak terdeteksi di render polos (`conf=0.33`) |

### 5.2 Sub-tabel B — Kamera Intel RealSense Asli (`35 / 40 / 45 cm`, Robot UR)
*(Dihitung dari objek balok valid di tengah alas putih; deteksi palsu di luar alas dipisahkan ke analisis domain shift.)*

| Jarak Sebenarnya (cm) | Z `balok_hijautua` (cm) | Galat `hijautua` (cm) | Z `balok_merahmuda` (cm) | Galat `merahmuda` (cm) | Z Gabungan (cm) | Galat Gabungan (cm) | Latency `deteksi_node` (rata / p95) |
|---:|---:|---:|---:|---:|---:|---:|---|
| **35** | `33.65` *(33.7, 33.6)* | `-1.35` | `33.50` *(33.5, 33.5)* | `-1.50` | **`33.58`** | **`-1.42`** | `245.1 / 329.7 ms` |
| **40** | `38.60` *(38.6 × 3)* | `-1.40` | `39.40` *(39.4 × 2)* | `-0.60` | **`38.92`** | **`-1.08`** | `254.5 / 377.3 ms` |
| **45** | `42.56` *(42.5–42.6 × 5)* | `-2.44` | — *(tidak tampil di potongan log)* | — | **`42.56`** | **`-2.44`** | `260.4 / 364.7 ms` |

*(Uji awal RealSense pada jarak terukur `38 cm` juga tercatat konsisten: `balok_hijautua = 36.0 cm` / galat `-2.0 cm`, `balok_merahmuda = 37.3 cm` / galat `-0.7 cm`.)*

### 5.3 Analisis *Sim-to-Real* & Sumber Galat
1. **Arah galat berkebalikan:** di **Gazebo**, galat konsisten **positif (`+1.35` s.d. `+1.48 cm`)** karena posisi lensa eksak dan algoritma `tebal=0.05 m` ikut merata-ratakan sebagian sisi samping balok & tepi meja di belakang permukaan atas (`4 cm`). Di **RealSense asli**, galat konsisten **negatif (`-0.60` s.d. `-2.44 cm`)** akibat perbedaan referensi ukur manual (kaca luar casing kamera vs bidang optik/imager IR internal + kemiringan kecil), kalibrasi sensor, dan noise kedalaman nyata.
2. **Efek pinggir FOV (Gazebo):** `balok_merahmuda` (`X ≈ -0.142 m`) selalu memiliki galat sedikit lebih besar (`+1.72`–`+1.80 cm`) dibanding `balok_hijautua` (`X ≈ 0.000 m`, `+0.98`–`+1.16 cm`) karena bidang sisi samping lebih banyak terlihat kamera.
3. **Domain shift di robot UR (RealSense asli):** muncul beberapa *false positive* `balok_hijautua` di luar alas putih (`X ≈ -0.295 m` pada `40 cm`, `X ≈ -0.27 m` pada `45 cm`, `X ≈ -0.817 m` pada `35 cm`) karena model dilatih di meja putih sedangkan sekitar alas berupa rangka besi holo gelap.
4. **Keterbatasan `balok_hitam`:** tidak muncul di output `posisi3d_node` baik pada render polos Gazebo maupun potongan log RealSense (`35/40/45 cm`) — kombinasi kontras warna rendah dan permukaan hitam yang menyerap sinar inframerah (IR) sehingga menghasilkan piksel depth kosong (`z = 0`).
5. **Beban CPU:** saat `realsense2_camera`, `pointcloud`, `deteksi_node`, `posisi3d_node`, dan RViz2 berjalan bersamaan di CPU laptop, latency `deteksi_node` meningkat dari `~39 ms` (uji video `10 Hz`) menjadi `~245–260 ms` (`p95 ~330–377 ms`). Di simulasi Gazebo, angka `latency` yang sangat besar adalah normal karena `sim_time` Gazebo berbeda dari `wall_clock` Linux.

### 5.4 Bukti Screenshot P13 (Simulasi Gazebo & Intel RealSense + RViz2)
| Simulasi Gazebo `40 cm` | Simulasi Gazebo `60 cm` |
| :---: | :---: |
| ![GZ 40](docs/screenshots/p13_01_gazebo_40cm.png) | ![GZ 60](docs/screenshots/p13_02_gazebo_60cm.png) |

| Simulasi Gazebo `80 cm` | RViz2 RealSense (`PointCloud2` RGB) |
| :---: | :---: |
| ![GZ 80](docs/screenshots/p13_03_gazebo_80cm.png) | ![RViz RGB](docs/screenshots/p13_08_rviz2_pointcloud_rgb.png) |

| RealSense Uji Awal (`38 cm`) | RealSense `35 cm` (RViz2 + `posisi3d_node`) |
| :---: | :---: |
| ![RS 38](docs/screenshots/p13_04_realsense_awal_38cm.png) | ![RS 35](docs/screenshots/p13_05_realsense_35cm.png) |

| RealSense `40 cm` (RViz2 + `posisi3d_node`) | RealSense `45 cm` (RViz2 + `posisi3d_node`) |
| :---: | :---: |
| ![RS 40](docs/screenshots/p13_06_realsense_40cm.png) | ![RS 45](docs/screenshots/p13_07_realsense_45cm.png) |

---

## Cara Reproduksi Singkat (Ubuntu 24.04 + ROS2 Jazzy)

```bash
# 1. Dependensi Python (tanpa openvino, wajib numpy<2 untuk cv_bridge)
pip install --break-system-packages ultralytics onnxruntime onnx "numpy<2"
sudo apt install -y ros-jazzy-image-publisher ros-jazzy-realsense2-camera

# 2. Salin paket ROS2 dari repo ini & build
mkdir -p ~/ros2_ws/src
cp -r ros2/deteksi_sampah ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --packages-select deteksi_sampah && source install/setup.bash

# 3. Uji P12 (video uji)
ros2 launch deteksi_sampah deteksi.launch.py

# 4. Uji P13 (simulasi Gazebo RGB-D)
gz sim -r simulasi_gazebo/p13_depth.sdf
ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:=simulasi_gazebo/bridge.yaml

# 5. Uji P13 (Intel RealSense asli)
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true pointcloud.enable:=true
```

---

## Struktur Repositori

```text
.
├── README.md                          # Dokumentasi utama (fokus P9–P13 + konteks PJ1)
├── MODEL_CARD.md                      # Model card E1-onnx & catatan perawatan (P12)
├── requirements.txt                   # Dependensi Python P1–P11
├── deteksi_node.py                    # Node ROS2 P12–P13 (fix frame kosong EOF + os.makedirs)
├── posisi3d_node.py                   # Node ROS2 P13 (proyeksi 3D + PCA -> /posisi_objek)
├── ros2/
│   ├── deteksi.launch.py              # Launch file template P12 (conf=0.33, imgsz=416, cpu)
│   └── deteksi_sampah/                # Paket ROS2 lengkap siap colcon build (tanpa build/install/log)
├── simulasi_gazebo/
│   ├── p13_depth.sdf                  # World Gazebo Harmonic RGB-D (meja putih + 3 balok)
│   └── bridge.yaml                    # Konfigurasi ros_gz_bridge ke topik ROS2 standar P13
├── 08_catat_mlflow.py · 09_latih_ulang.py · 10_*.py · 11_pruning.py
├── champion/                          # best.pt, best.onnx (DEPLOY), OpenVINO FP32/INT8, pruned30
├── dataset_v1/                        # Split train/val/test + data.yaml portabel
├── hasil_praktik/ · hasil_prediksi/ · hasil_konversi.json · hasil_praktik_4222401043.*
├── 00_data_asli/ · dataset_yolo/ · hasil_balik/ · scripts/ · skrip_P10-P13/
├── mlflow.db · mlruns/                # Arsip lokal MLflow dari Windows (URI C:/...)
├── README_ASSETS/                     # Visualisasi PJ1 (7 gambar)
└── docs/
    ├── eval/                          # Kurva evaluasi champion (BoxF1, CM, results)
    ├── logs_p12/                      # aksi_pemilah.txt + 2 sampel unik frame ragu balok_hitam
    └── screenshots/                   # 32 screenshot bukti P9–P13 (20 P9–P11 + 12 P12–P13)
```

## Tautan Repositori Terkait
- Arsip PJ1 saja: [fairus1702/RET503-PJ1](https://github.com/fairus1702/RET503-PJ1)
- Arsip / repo khusus P9–P13: [fairus1702/RET503-P9-P13](https://github.com/fairus1702/RET503-P9-P13)
