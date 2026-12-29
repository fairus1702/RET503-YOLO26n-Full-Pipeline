# Model Card — YOLO26n Deteksi Balok PBL (`E1-onnx`)

## Ringkasan Model
- **Nama model:** `E1-onnx` (diekspor dari run champion `E1_pretrained`)
- **Arsitektur:** YOLO26n (Ultralytics `8.4.182`, 121 layer fused, 2.390.221 parameter, ~2.2 GFLOPs)
- **Format deploy:** ONNX (`champion/best.onnx`, 9,76 MB, opset 18, slimmed dengan `onnxslim 0.1.101`)
- **Resolusi input:** `416 × 416` (BCHW, batch 1)
- **Ambang confidence rekomendasi:** `0.33` (berdasarkan puncak `BoxF1_curve.png`: F1 `0.98` pada `conf = 0.329`)
- **Pemilik:** Fairus (`4222401043`) — RET503 Computer Vision & Deep Learning
- **Repositori pelatihan (PJ1):** https://github.com/fairus1702/RET503-PJ1 (commit `595824d`)

## Dataset & Kelas
- **Dataset:** `dataset_v1` (sidik jari label SHA-256: `DF16F37A14AC`)
- **Validasi:** 71 gambar `.jpg` (71 instance)
- **Kelas (3):**
  - `0`: `balok_hijautua`
  - `1`: `balok_hitam`
  - `2`: `balok_merahmuda`

## Metrik Evaluasi (Validasi `batch=1`, Intel Core i5-13450HX CPU)
| Metrik | `E1-pt` (Champion) | `E1-onnx` (**Deploy**) | Selisih |
|---|---:|---:|---:|
| `val_mAP50` | `0.9939` | `0.9934` | `-0.0005` |
| `val_mAP50_95` | `0.9698` | `0.9673` | `-0.0025` |
| `val_precision` | `0.9695` | `0.9625` | `-0.0070` |
| `val_recall` | `0.9998` | `1.0000` | `+0.0002` |
| `AP50_95_balok_hijautua` | `0.9889` | `0.9892` | `+0.0003` |
| `AP50_95_balok_hitam` | `0.9501` | `0.9460` | `-0.0041` |
| `AP50_95_balok_merahmuda` | `0.9702` | `0.9668` | `-0.0034` |
| **FPS** | `58.9` | **`73.6`** | **`+14.7` (`1.25×`)** |
| **Latency rata-rata** | `16.97 ms` | **`13.58 ms`** | **`-3.39 ms`** |
| **Latency p95** | `18.70 ms` | **`16.89 ms`** | **`-1.81 ms`** |
| **Ukuran** | `5.42 MB` | `9.76 MB` | `+4.34 MB` |

*Catatan: Run `E1_pretrained` pada evaluasi PJ1 (data `test`, sekali saja) mencapai `mAP50 = 0.995` dan `mAP50-95 = 0.970`.*

## Alasan Tidak Memilih Versi Kompresi Lain
- **OpenVINO FP32 (`E1-openvino`):** akurasi identik (`0.9673`), p95 sedikit lebih ketat (`16.30 ms`), namun FPS rata-rata lebih rendah (`65.8` vs `73.6 FPS`) dan ukuran sedikit lebih besar (`9.97 MB`).
- **OpenVINO INT8 (`E1-openvino-int8`):** ukuran paling kecil (`3.28 MB`), tetapi `mAP50-95` turun tajam menjadi `0.9007` (`-0.0693` vs champion), **seluruh kelas turun > 0,05** (`balok_hijautua -0.0706`, `balok_hitam -0.0562`, `balok_merahmuda -0.0803`), dan p95 paling lambat (`23.48 ms`). Kemungkinan kuat dipengaruhi oleh jumlah gambar kalibrasi yang hanya 71 gambar (rekomendasi OpenVINO > 300).
- **Pruning L1 30% (`E1-pruned30`):** tanpa fine-tuning ulang, `mAP50-95` turun ke `0.9188` (`-0.0512` vs champion) sementara ukuran (`5.45 MB`) dan FPS (`59.3`) praktis tidak membaik karena tensor masih dense.

## Keterbatasan & Catatan Perawatan
- Model dilatih untuk 3 kelas balok PBL pada kondisi laboratorium tertentu; perubahan pencahayaan ekstrem (redup, backlight) atau oklusi berat perlu diuji pada tahap P12 (`~/logs` menyimpan frame meragukan).
- Kalibrasi INT8 di atas dataset validasi kecil (< 300 gambar) berisiko menurunkan akurasi secara tidak merata per kelas. Jika di masa depan akan dikuantisasi ulang, gunakan > 300 gambar representatif dari data latih/lapangan.
- Untuk estimasi posisi 3D (P13), permukaan reflektif atau mengkilap dapat menyebabkan piksel depth kosong (`z = 0`).
- **Rekomendasi perawatan:** kumpulkan frame gagal dari `~/logs` secara berkala, anotasi ulang sebagai dataset v2, latih ulang sebagai eksperimen baru (`E5`), catat di MLflow, dan verifikasi ulang dengan `10_benchmark.py` sebelum mengganti `best.onnx` produksi.

## Metadata Pelacakan MLflow
- **Experiment:** `pj1-4222401043`
- **Champion Run ID:** `b32bc576284845c29da973c807dd7348` (`E1_pretrained`, tag `stage = champion`)
- **Deploy Tag:** `E1-onnx` (tag `stage = deploy`)
