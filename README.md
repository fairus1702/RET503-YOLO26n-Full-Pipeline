<div align="center">

# RET503 — Semua Proyek CV & ML (PJ1 + P9–P13)

### Deteksi Balok PBL dengan YOLO26n → MLflow → Optimasi (ONNX/OpenVINO/INT8/Pruning) → Deployment ROS2 2D & 3D

| Keterangan | Informasi |
|---|---|
| **Nama / NIM** | Fairus / `4222401043` |
| **Mata Kuliah** | RET503 — Computer Vision and Deep Learning |
| **Jalur** | **Jalur B — Non-Jetson** (Windows P1–P11, Ubuntu dual boot + ROS2 P12–P13) |
| **Objek / Kelas** | 3 balok PBL: `balok_hijautua`, `balok_hitam`, `balok_merahmuda` |
| **Model Champion (P9)** | `E1_pretrained` (`yolo26n.pt`, `epochs=30`, `imgsz=416`, `val_mAP50_95=0.9700`) |
| **Model Deploy (P11)** | `E1-onnx` (`champion/best.onnx`, `73.6 FPS` CPU, `mAP50-95=0.9673`, `conf=0.33`) |

</div>

---

## Pahami Tugasnya dalam 1 Menit

Supaya tidak bingung, ini **satu cerita bersambung** dari awal semester sampai akhir (bukan tugas yang terpisah-pisah):

```text
[PJ1 / P4–P7 — Windows]   Foto balok PBL -> anotasi -> cek & split dataset -> latih YOLO26n (E1, E2, E3) -> pilih E1
          │
          ▼
[P9 — Windows]            Catat semua hasil PJ1 ke MLflow (tanpa latih ulang) -> tambah eksperimen E4 (epochs=50)
                          -> bandingkan -> tandai E1_pretrained sebagai "stage = champion"
          │
          ▼
[P10 — Windows]           Ambil E1_pretrained dari MLflow -> ubah ke format cepat (ONNX & OpenVINO FP32)
                          -> ukur akurasi & FPS secara adil (batch=1) -> catat ke MLflow
          │
          ▼
[P11 — Windows]           Ubah ke OpenVINO INT8 (+ eksperimen pruning 30%) -> ukur ulang semua versi sekaligus
                          -> bandingkan trade-off akurasi vs kecepatan -> tandai E1-onnx sebagai "stage = deploy"
          │
          ▼
[P12 — Ubuntu + ROS2]     Jalankan model deploy (champion/best.onnx) sebagai node ROS2 deteksi dari video
                          -> uji 3 kondisi cahaya (normal, redup, backlight) -> evaluasi frame gagal di ~/logs
          │
          ▼
[P13 — Ubuntu + ROS2]     Gabungkan kotak deteksi 2D dengan citra depth (rekaman ros2 bag dari lab)
                          -> hitung posisi 3D (X, Y, Z dalam meter) & sudut objek -> tampilkan di RViz2
                          -> uji akurasi jarak 40, 60, dan 80 cm
```

> **Kenapa dibuat repo gabungan ini?**  
> Sebelumnya repo dipisah menjadi [RET503-PJ1](https://github.com/fairus1702/RET503-PJ1) (PJ1 saja) dan [RET503-P9-P13](https://github.com/fairus1702/RET503-P9-P13) (P9–P13 saja). Repo **`RET503_CVML_ALL_PJ`** ini menyatukan **seluruh isi folder proyek `PJ1_YOLO` secara utuh dari awal sampai akhir** (dataset mentah, dataset split, bobot `best.pt`/`last.pt`, semua hasil eksperimen, semua model konversi, MLflow DB, skrip, screenshot, dan model card), sehingga **di Ubuntu cukup `git clone` repo ini saja lalu langsung lanjut P12–P13**.
>
> **Satu-satunya yang tidak ikut di-push:**
> - `venv/` (`4,5 GB`, berisi binary Windows `.exe`/`.dll` termasuk file >100 MB seperti `cublasLt64_13.dll` 455 MB dan `torch_cuda.dll` 403 MB yang ditolak oleh batas keras GitHub **dan** memang tidak bisa dijalankan di Ubuntu).
> - `.git/` lama (digantikan oleh riwayat Git repo baru ini).

---

## Status Progres Saat Ini

| Tahap | Topik | Lingkungan | Status |
|---|---|---|---|
| **PJ1 (P4–P7)** | Dataset, anotasi, COCO↔YOLO, split, training `E1`–`E3`, uji test | Windows (RTX 3050) | ✅ Selesai |
| **P9** | Catat ke MLflow, eksperimen `E4_epochs50`, pilih `stage = champion` | Windows | ✅ Selesai |
| **P10** | Export ONNX & OpenVINO FP32, benchmark `batch=1`, catat ke MLflow | Windows (CPU i5-13450HX) | ✅ Selesai |
| **P11** | OpenVINO INT8, pruning 30%, trade-off, pilih `stage = deploy` | Windows (CPU i5-13450HX) | ✅ Selesai |
| **P12** | Node ROS2 deteksi (`deteksi_node.py`) + video + uji 3 cahaya | Ubuntu dual boot | ⏳ **Lanjut di sini!** |
| **P13** | Node ROS2 posisi 3D (`posisi3d_node.py`) + `ros2 bag` depth + RViz2 | Ubuntu dual boot | ⏳ Setelah P12 |

---

## BAGIAN 1 — PJ1 (Pertemuan 4–7): Dataset & Training YOLO26n

### 1.1 Dataset & Kelas
Dataset berasal dari objek balok proyek PBL (**359 gambar** dengan 1 kotak anotasi YOLO ternormalisasi per gambar):

| ID | Kelas | Jumlah Gambar |
|---:|---|---:|
| 0 | `balok_hijautua` | 119 |
| 1 | `balok_hitam` | 120 |
| 2 | `balok_merahmuda` | 120 |
|  | **Total** | **359** |

![Contoh anotasi tiga kelas](README_ASSETS/01_contoh_anotasi_3kelas.jpg)

### 1.2 Pipeline Persiapan Data (`scripts/`)
1. **Cek anotasi** (`scripts/01_cek_anotasi.py`): `359` gambar, `0` tanpa label, `0` label kosong, **`0` masalah**.
2. **Konversi YOLO → COCO** (`scripts/02_yolo_ke_coco.py`): menghasilkan `dataset_yolo/annotations_coco.json` (359 gambar, 359 kotak, 3 kategori).
3. **Konversi balik COCO → YOLO** (`scripts/03_coco_ke_yolo.py`): menghasilkan 359 file label di `hasil_balik/labels` untuk verifikasi.
4. **Split dataset** (`scripts/05_split_dataset_yolo.py`): menghasilkan `dataset_v1/` dengan sidik jari label **`DF16F37A14AC`**:

| Split | Jumlah | Persentase |
|---|---:|---:|
| Train | 251 | 69.9% |
| Validation | 71 | 19.8% |
| Test | 37 | 10.3% |
| **Total** | **359** | **100%** |

> *Catatan portabilitas:* `dataset_v1/data.yaml` di repo ini sudah **dihapus path absolut Windows-nya** (`C:\...`) supaya bisa dipakai baik di Windows maupun Ubuntu.

### 1.3 Hasil Training E1, E2, E3 (`scripts/06_latih_bandingkan.py`)
Training dilakukan pada **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (PyTorch `2.14.1+cu130`, Ultralytics `8.4.182`, `batch=8`, `epochs=30`, `seed=0`):

| Eksperimen | Pretrained | `imgsz` | `val_mAP50` | `val_mAP50_95` | Precision | Recall | Inference | Waktu |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`E1_pretrained`** | Ya (`yolo26n.pt`) | 416 | **`0.994`** | **`0.970`** | `0.969` | **`0.996`** | `3.6 ms` | `2.6 mnt` |
| `E2_scratch` | Tidak (`yolo26n.yaml`) | 416 | `0.942` | `0.688` | `0.918` | `0.952` | `3.4 ms` | `2.5 mnt` |
| `E3_tuning` | Ya (`yolo26n.pt`) | 640 | `0.992` | `0.961` | `0.949` | `0.977` | `4.5 ms` | `3.5 mnt` |

- **E1 vs E2:** Pretrained weight meningkatkan `mAP50-95` sangat besar (`0.688 → 0.970`) — transfer learning jauh lebih efektif pada dataset kecil.
- **E1 vs E3:** Menaikkan `imgsz` `416 → 640` tidak meningkatkan `mAP50-95` (`0.970 → 0.961`) dan menambah waktu training/inferensi.
- **Uji `test` set (sekali saja, 37 gambar) pada `E1_pretrained`:** **`mAP50 = 0.995` | `mAP50-95 = 0.970`**.

| Grafik E1 | Grafik E2 | Grafik E3 |
| :---: | :---: | :---: |
| ![E1](README_ASSETS/02_E1_results.png) | ![E2](README_ASSETS/03_E2_results.png) | ![E3](README_ASSETS/04_E3_results.png) |

| Perbandingan Akurasi | Perbandingan Inference Time | Contoh Hasil Test (3 Kelas) |
| :---: | :---: | :---: |
| ![Acc](README_ASSETS/05_perbandingan_akurasi_E1_E2_E3.png) | ![Time](README_ASSETS/06_perbandingan_inference_time.png) | ![Test](README_ASSETS/07_hasil_test_3kelas.jpg) |

---

## BAGIAN 2 — Pertemuan 9: MLflow Tracking, `E4_epochs50`, & Pemilihan `champion`

Seluruh eksperimen (`E1_pretrained`, `E2_scratch`, `E3_tuning`, dan eksperimen baru `E4_epochs50`) dicatat ke experiment MLflow **`pj1-4222401043`** memakai `08_catat_mlflow.py` **tanpa melatih ulang**.

| Eksperimen | Perubahan | `epochs` | `imgsz` | `val_mAP50` | `val_mAP50_95` | Precision | Recall | Tag MLflow |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`E1_pretrained`** | Baseline | 30 | 416 | **`0.9939`** | **`0.9700`** | `0.9687` | **`0.9959`** | **`stage = champion`** |
| `E2_scratch` | Train from scratch | 30 | 416 | `0.9420` | `0.6880` | `0.9177` | `0.9524` | — |
| `E3_tuning` | `imgsz=640` | 30 | 640 | `0.9919` | `0.9613` | `0.9488` | `0.9770` | — |
| `E4_epochs50` | `epochs=50` *(dari E1)* | 50 | 416 | `0.9854` | `0.9665` *(ep 39)* | `0.9692` | `0.9861` | — |

**Hipotesis `E4_epochs50` & keputusan champion:** menambah epoch dari `30` ke `50` diharapkan menaikkan akurasi. Nyatanya, meskipun `train_box_loss` (`0.314 → 0.301`) dan `val_box_loss` (`0.268 → 0.246`) sedikit turun, metrik deteksi utama (`val_mAP50_95`: `0.9700 → 0.9665`, terbaik di epoch 39 dan turun ke `0.9611` di epoch 50; `val_mAP50`: `0.9939 → 0.9854`; `val_recall`: `0.9959 → 0.9861`) justru lebih rendah. Karena itu **`E1_pretrained`** dipilih sebagai **`stage = champion`** (run ID `b32bc576284845c29da973c807dd7348`).

*(Catatan: `NaN` pada `inferensi_ms_val` & `waktu_latih_menit` di `E4_epochs50` normal karena `E4` dibuat setelah CSV PJ1 selesai.)*

### Kurva Evaluasi Champion (`E1_pretrained`)
Dari `BoxF1_curve.png`, **ambang `conf` optimal adalah `0.329` (dibulatkan `0.33`) dengan F1 = `0.98`** — nilai ini yang dipakai di ROS2 pada P12.

| F1-Confidence Curve | Normalized Confusion Matrix | Training Results |
| :---: | :---: | :---: |
| ![BoxF1](docs/eval/BoxF1_curve.png) | ![CM](docs/eval/confusion_matrix_normalized.png) | ![Results](docs/eval/results.png) |

### Dokumentasi P9
| Pencatatan MLflow (Terminal) | Daftar Run MLflow |
| :---: | :---: |
| ![P9 Terminal](docs/screenshots/p9_01_catat_mlflow_terminal.png) | ![P9 Runs](docs/screenshots/p9_02_mlflow_runs.png) |

| Compare E1 vs E4 (Plot) | Compare E1 vs E4 (Metrics) |
| :---: | :---: |
| ![P9 Plot](docs/screenshots/p9_03_compare_e1_vs_e4_plot.png) | ![P9 Metrics](docs/screenshots/p9_04_compare_e1_vs_e4_metrics.png) |

| Compare E1 vs E4 (Tags) | Champion Tag (`stage = champion`) |
| :---: | :---: |
| ![P9 Tags](docs/screenshots/p9_05_compare_e1_vs_e4_tags.png) | ![P9 Champion](docs/screenshots/p9_06_champion_tag.png) |

---

## BAGIAN 3 — Pertemuan 10: Konversi Model & Benchmark

Model champion `E1_pretrained` diambil lewat `10_ambil_champion.py`, diekspor ke **ONNX** & **OpenVINO FP32** (`imgsz=416`), lalu diukur dengan `10_benchmark.py` (`batch=1`, 10 pemanasan, 50 gambar val) di **Intel Core i5-13450HX (CPU)**:

| Model | Format | `mAP50-95` | Selisih vs Champion | FPS | Latency (ms) | Ukuran |
|---|---|---:|---:|---:|---:|---:|
| `E1-pt` | PyTorch | `0.9698` | `-0.0002` | `58.4` | `17.14` | `5.42 MB` |
| **`E1-onnx`** | **ONNX** | `0.9673` | `-0.0027` | **`73.8`** | **`13.55`** | `9.76 MB` |
| `E1-openvino` | OpenVINO FP32 | `0.9673` | `-0.0027` | `61.2` | `16.35` | `9.97 MB` |

| Ambil Champion & Export | Export ONNX & OpenVINO |
| :---: | :---: |
| ![P10 Export 1](docs/screenshots/p10_01_ambil_champion_export_onnx.png) | ![P10 Export 2](docs/screenshots/p10_02_export_onnx_openvino.png) |

| Benchmark 3 Model (Terminal) | Daftar 7 Run MLflow |
| :---: | :---: |
| ![P10 Bench](docs/screenshots/p10_03_benchmark_3_models.png) | ![P10 Runs](docs/screenshots/p10_04_mlflow_runs_7.png) |

| Compare 3 Model (Plot) | Compare 3 Model (Metrics) |
| :---: | :---: |
| ![P10 Plot](docs/screenshots/p10_05_compare_3_models_plot.png) | ![P10 Metrics](docs/screenshots/p10_06_compare_3_models_metrics.png) |

---

## BAGIAN 4 — Pertemuan 11: OpenVINO INT8, Pruning 30%, & Pilih `deploy`

Keempat format diukur ulang dalam **satu perintah** agar adil, ditambah eksperimen opsional **L1 unstructured pruning 30%** (`11_pruning.py`). Hasil mentah tersimpan di [`hasil_konversi.json`](hasil_konversi.json).

| Model | Format | `mAP50-95` | AP `hijautua` | AP `hitam` | AP `merahmuda` | FPS | Latency (ms) | p95 (ms) | Ukuran | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `E1-pt` | PyTorch | `0.9698` | `0.9889` | `0.9501` | `0.9702` | `58.9` | `16.97` | `18.70` | `5.42 MB` | Baseline |
| **`E1-onnx`** | **ONNX** | **`0.9673`** | **`0.9892`** | **`0.9460`** | **`0.9668`** | **`73.6`** | **`13.58`** | `16.89` | `9.76 MB` | **`stage = deploy`** |
| `E1-openvino` | OpenVINO FP32 | `0.9673` | `0.9892` | `0.9458` | `0.9670` | `65.8` | `15.19` | **`16.30`** | `9.97 MB` | — |
| `E1-openvino-int8` | OpenVINO INT8 | `0.9007` | `0.9183` | `0.8939` | `0.8899` | `70.3` | `14.22` | `23.48` | **`3.28 MB`** | Ditolak |
| `E1-pruned30` | PyTorch (pruned 30%) | `0.9188` | `0.9245` | `0.9151` | `0.9167` | `59.3` | `16.85` | `18.41` | `5.45 MB` | Perbandingan |

**Keputusan `deploy` → `E1-onnx` (`champion/best.onnx`):**
- Tercepat (`73.6 FPS`, `1.25×` PyTorch), latency terendah (`13.58 ms`), p95 stabil (`16.89 ms`).
- Akurasi hampir tidak berubah (`mAP50-95` turun hanya `-0.0025` dari `E1-pt`, penurunan AP per kelas maksimal `-0.0041` pada `balok_hitam`).
- **`E1-openvino-int8` ditolak** karena rata-rata FPS lebih lambat (`70.3`), p95 paling buruk (`23.48 ms`), dan **ketiga kelas turun > 0,05** dibanding `E1-pt` (`-0.0706`, `-0.0562`, `-0.0803`) — kemungkinan karena data kalibrasi val hanya 71 gambar (rekomendasi OpenVINO > 300).
- **`E1-pruned30`** menunjukkan bahwa tanpa fine-tuning ulang, membuang 30% bobot konvolusi menurunkan `mAP50-95` sebesar `-0.0512` sementara ukuran (`5.45 MB`) dan FPS (`59.3`) tetap karena tensor masih dense.

Detail lengkap ada di [`MODEL_CARD.md`](MODEL_CARD.md).

| Export OpenVINO INT8 | Benchmark 4 Model (Terminal) |
| :---: | :---: |
| ![P11 INT8](docs/screenshots/p11_01_export_int8.png) | ![P11 Bench](docs/screenshots/p11_02_benchmark_4_models.png) |

| Parallel Coordinates (4 Model) | Scatter Plot (`fps` vs `val_mAP50_95`) |
| :---: | :---: |
| ![P11 Parallel](docs/screenshots/p11_04_compare_4_models_parallel.png) | ![P11 Scatter](docs/screenshots/p11_05_compare_4_models_scatter.png) |

| Compare 4 Model (Metrics) | Parallel Coordinates (5 Model + Pruning) |
| :---: | :---: |
| ![P11 Metrics](docs/screenshots/p11_06_compare_4_models_metrics.png) | ![P11 Pruning](docs/screenshots/p11_07_compare_5_models_pruning.png) |

| Daftar 8 Run MLflow | Deploy Tag (`stage = deploy` di `E1-onnx`) |
| :---: | :---: |
| ![P11 Runs](docs/screenshots/p11_03_mlflow_runs_8.png) | ![P11 Deploy](docs/screenshots/p11_08_deploy_tag_e1_onnx.png) |

---

## BAGIAN 5 — MULAI DARI SINI DI UBUNTU DUAL BOOT (P12 & P13)

Setelah kamu masuk ke **Ubuntu dual boot**, cukup ikuti urutan ini dari atas ke bawah. **Semua file yang dibutuhkan (termasuk `best.onnx`, skrip ROS2, dan 71 gambar `dataset_v1/images/val/`) sudah ada di repo ini!**

### Perbedaan penting antara PDF panduan vs skrip asli di repo ini
1. **`deteksi_node.py`** menerbitkan kelas terbaik ke topik **`/aksi_pemilah`** *(bukan `/deteksi_terbaik`)*.
2. **`posisi3d_node.py`** memakai default topik `/camera/camera/aligned_depth_to_color/image_raw` & `/camera/camera/color/camera_info` *(cek dulu dengan `ros2 bag info ~/rekaman_depth`, lalu sesuaikan lewat `-p`)*.
3. **`conf` optimal adalah `0.33`** *(bukan `0.5` — dari `BoxF1_curve.png` `E1_pretrained`)*.
4. **`mlflow.db` & `mlruns/`** ikut tersimpan sebagai arsip dari Windows (URI di dalamnya menunjuk `file:///C:/...`). **Untuk P12–P13 kamu tidak perlu membuka MLflow.** Kalau suatu saat mau membuka `mlflow ui` di Ubuntu, hapus dulu `mlflow.db` & `mlruns/` lokal lalu jalankan `python3 08_catat_mlflow.py --nim 4222401043`.

---

### Langkah 0 — Clone repo di Ubuntu
```bash
cd ~
git clone https://github.com/fairus1702/RET503_CVML_ALL_PJ.git
cd ~/RET503_CVML_ALL_PJ
```

---

### Pertemuan 12 — Jalankan `best.onnx` sebagai Node ROS2

#### 12.1 Cek versi Ubuntu & pasang ROS2 *(lewati jika ROS2 sudah terpasang)*
```bash
eval $(cat /etc/os-release | grep VERSION_ID)
[ "$VERSION_ID" = "22.04" ] && R=humble || R=jazzy
echo "Ubuntu $VERSION_ID -> ROS2: $R"

sudo apt update && sudo apt install -y software-properties-common curl
sudo add-apt-repository -y universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
sudo apt update
sudo apt install -y ros-$R-desktop ros-$R-cv-bridge ros-$R-vision-msgs ros-$R-image-publisher ros-$R-usb-cam python3-pip python3-colcon-common-extensions ffmpeg
pip install --break-system-packages ultralytics onnxruntime "numpy<2"
echo "source /opt/ros/$R/setup.bash" >> ~/.bashrc && source ~/.bashrc
ros2 --help
```
*(Jika Ubuntu 22.04 menolak `--break-system-packages`, hapus flag tersebut. `numpy<2` wajib agar kompatibel dengan `cv_bridge`.)*

#### 12.2 Salin model `best.onnx` & buat video uji dari `dataset_v1/images/val`
```bash
mkdir -p ~/model ~/logs
cp ~/RET503_CVML_ALL_PJ/champion/best.onnx ~/model/
ffmpeg -framerate 5 -pattern_type glob -i "$HOME/RET503_CVML_ALL_PJ/dataset_v1/images/val/*.jpg" -crf 18 -pix_fmt yuv420p ~/video_uji.mp4
```

#### 12.3 Buat paket ROS2 & salin `deteksi_node.py` + `deteksi.launch.py`
```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
ros2 pkg create --build-type ament_python deteksi_sampah --dependencies rclpy sensor_msgs std_msgs vision_msgs cv_bridge
mkdir -p deteksi_sampah/launch
cp ~/RET503_CVML_ALL_PJ/deteksi_node.py deteksi_sampah/deteksi_sampah/
cp ~/RET503_CVML_ALL_PJ/ros2/deteksi.launch.py deteksi_sampah/launch/
grep -c device deteksi_sampah/deteksi_sampah/deteksi_node.py
```
Pastikan `grep -c device` menghasilkan **`3` atau lebih**.

#### 12.4 Isi `setup.py`
```bash
cat > ~/ros2_ws/src/deteksi_sampah/setup.py << 'EOF'
from setuptools import setup
from glob import glob
import os

package_name = "deteksi_sampah"
setup(
    name=package_name, version="0.1.0", packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"], zip_safe=True,
    maintainer="Fairus", maintainer_email="mhs@polibatam.ac.id",
    description="Deteksi objek YOLO26n", license="MIT",
    entry_points={"console_scripts": ["deteksi_node = deteksi_sampah.deteksi_node:main"]},
)
EOF
```

#### 12.5 Build & jalankan node deteksi
```bash
cd ~/ros2_ws && colcon build --packages-select deteksi_sampah
source install/setup.bash
echo "source ~/ros2_ws/install/setup.bash" >> ~/.bashrc
ros2 launch deteksi_sampah deteksi.launch.py
```
Buka **terminal kedua** untuk mengecek output:
```bash
ros2 topic list
ros2 topic hz /deteksi
ros2 topic echo /aksi_pemilah
```
*(Setiap 100 frame, terminal pertama mencetak `latency end-to-end: rata ... ms, p95 ... ms`.)*

#### 12.6 Uji 3 kondisi cahaya & cek frame gagal
- Siapkan 3 video rekaman HP kondisi **normal**, **redup**, dan **cahaya dari belakang (backlight)**.
- Jalankan ulang dengan masing-masing video (ganti path `video_uji.mp4` di `launch/deteksi.launch.py` lalu `colcon build --packages-select deteksi_sampah`).
- Buka folder **`~/logs`** dan kelompokkan penyebab frame gagal/meragukan: cahaya, sudut, objek tertutup, atau kelas tertukar.

**Checklist Luaran P12:**
- [ ] Tabel uji: deteksi, latency rata-rata & p95, dan hasil uji 3 kondisi cahaya
- [ ] Daftar penyebab kegagalan dari `~/logs`
- [ ] Model card ([`MODEL_CARD.md`](MODEL_CARD.md) sudah tersedia!), `deteksi.launch.py`, dan catatan perawatan

---

### Pertemuan 13 — Dari Kotak 2D ke Posisi 3D

#### 13.1 Tambahkan `posisi3d_node.py` & rebuild
```bash
cp ~/RET503_CVML_ALL_PJ/posisi3d_node.py ~/ros2_ws/src/deteksi_sampah/deteksi_sampah/
cd ~/ros2_ws/src/deteksi_sampah
sed -i 's/deteksi_node:main"]/deteksi_node:main", "posisi3d_node = deteksi_sampah.posisi3d_node:main"]/' setup.py
grep posisi3d setup.py
cd ~/ros2_ws && colcon build --packages-select deteksi_sampah && source install/setup.bash
```

#### 13.2 Cek & putar rekaman `ros2 bag` kamera depth dari lab
Salin folder rekaman dari dosen/lab ke `~/rekaman_depth`, lalu cek nama topiknya:
```bash
ros2 bag info ~/rekaman_depth
# Terminal 1:
ros2 bag play ~/rekaman_depth --loop
```
Catat 3 nama topik persisnya: warna (`image_raw`), depth ter-align (`aligned_depth_to_color/image_raw`), dan `camera_info`.

#### 13.3 Jalankan node deteksi + posisi 3D *(sesuaikan topik dengan `ros2 bag info`)*
```bash
# Terminal 2: node deteksi
ros2 run deteksi_sampah deteksi_node --ros-args -p model:=$HOME/model/best.onnx -p imgsz:=416 -p conf:=0.33 -p device:=cpu -p topik_kamera:=/camera/color/image_raw

# Terminal 3: node posisi 3D
ros2 run deteksi_sampah posisi3d_node --ros-args -p topik_depth:=/camera/aligned_depth_to_color/image_raw -p topik_info:=/camera/color/camera_info
```
Node posisi 3D akan mencetak baris seperti `balok_hijautua: X ... Y ... Z ... m, sudut ... derajat` dan menerbitkan `/posisi_objek`.

#### 13.4 Visualisasi di RViz2 & tabel akurasi jarak
```bash
rviz2
```
- Atur **Fixed Frame** ke frame kamera.
- Tambahkan **PointCloud2** (jika topik point cloud ikut direkam di bag) dan **PointStamped** (`/posisi_objek`).
- Catat `Z rata-rata` & hitung galat untuk jarak **40 cm, 60 cm, dan 80 cm** sesuai catatan perekaman lab.

**Checklist Luaran P13:**
- [ ] Output node posisi 3D yang menerbitkan `/posisi_objek`
- [ ] Screenshot RViz2 (`PointCloud2` + titik `/posisi_objek`)
- [ ] Tabel akurasi 40 / 60 / 80 cm + penjelasan sumber galat

---

## Struktur Repositori (Lengkap PJ1 + P9–P13)

```text
RET503_CVML_ALL_PJ/
├── README.md                          # Panduan lengkap terpadu PJ1 + P9-P13 (file ini)
├── MODEL_CARD.md                      # Model card lengkap E1-onnx (luaran P12)
├── requirements.txt                   # Dependensi Python Windows P1-P11
├── .gitignore                         # Hanya mengecualikan venv/ & cache Python/OS
│
├── 00_data_asli/                      # 600 file data mentah awal PBL
├── dataset_yolo/                      # Dataset anotasi YOLO + annotations_coco.json
├── hasil_balik/                       # Verifikasi konversi balik COCO -> YOLO
├── dataset_v1/                        # Dataset split train/val/test + data.yaml portabel
├── hasil_praktik/                     # E1_pretrained, E2_scratch, E3_tuning, E4_epochs50 (lengkap best.pt!)
├── hasil_prediksi/                    # Hasil prediksi visual data test PJ1
├── champion/                          # best.pt, best.onnx (DEPLOY), OpenVINO FP32/INT8, pruned30
├── weights/ & yolo26n.pt              # Pretrained weight dasar YOLO26n
├── runs/                              # Sisa folder default Ultralytics dari PJ1
│
├── mlflow.db & mlruns/                # Arsip lokal MLflow dari Windows (URI C:/...)
├── hasil_praktik_4222401043.{csv,txt} # Ringkasan metrik & sidik jari dataset PJ1
├── hasil_konversi.json                # Output benchmark lengkap 5 model (P10-P11)
│
├── 08_catat_mlflow.py                 # Skrip P9 (catat ke MLflow)
├── 09_latih_ulang.py                  # Skrip P9 (latih ulang / E4)
├── 10_ambil_champion.py               # Skrip P10 (ambil champion dari MLflow)
├── 10_benchmark.py                    # Skrip P10-P11 (benchmark akurasi & FPS)
├── 10_catat_konversi.py               # Skrip P10-P11 (catat hasil benchmark ke MLflow)
├── 11_pruning.py                      # Skrip P11 (eksperimen L1 unstructured pruning)
├── deteksi_node.py                    # Node ROS2 P12-P13 (publish /deteksi & /aksi_pemilah)
├── posisi3d_node.py                   # Node ROS2 P13 (publish /posisi_objek)
├── scripts/                           # Skrip PJ1 (00..07) + salinan 08_catat_mlflow.py
├── skrip_P10-P13/                     # Arsip asli hasil ekstrak ZIP P10-P13
├── ros2/deteksi.launch.py             # Launch file siap pakai P12 (conf=0.33, imgsz=416, cpu)
│
├── README_ASSETS/                     # Visualisasi PJ1 (7 gambar)
└── docs/
    ├── eval/                          # Kurva evaluasi champion (BoxF1, CM, results)
    └── screenshots/                   # 20 screenshot dokumentasi P9-P11
```

## Tautan Repositori Terkait
- Arsip PJ1 saja: [fairus1702/RET503-PJ1](https://github.com/fairus1702/RET503-PJ1)
- Arsip P9–P13 saja: [fairus1702/RET503-P9-P13](https://github.com/fairus1702/RET503-P9-P13)
