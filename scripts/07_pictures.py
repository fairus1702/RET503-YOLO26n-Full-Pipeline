"""Menyiapkan seluruh gambar yang dipakai oleh README.md.

Jalankan dari root project:
    python .\scripts\07_siapkan_gambar_readme.py

Hasil:
    README_ASSETS/
"""
from pathlib import Path
import csv
import shutil

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "README_ASSETS"
OUT.mkdir(exist_ok=True)

# 1) Salin grafik training E1/E2/E3
salinan = {
    ROOT / "hasil_praktik" / "E1_pretrained" / "results.png": OUT / "02_E1_results.png",
    ROOT / "hasil_praktik" / "E2_scratch" / "results.png": OUT / "03_E2_results.png",
    ROOT / "hasil_praktik" / "E3_tuning" / "results.png": OUT / "04_E3_results.png",
}
for sumber, tujuan in salinan.items():
    if not sumber.exists():
        raise SystemExit(f"File tidak ditemukan: {sumber}")
    shutil.copy2(sumber, tujuan)

# 2) Montage contoh anotasi 3 kelas
cek = ROOT / "dataset_yolo" / "cek_visual"
kelas = ["balok_hijautua", "balok_hitam", "balok_merahmuda"]
contoh = []
for nama in kelas:
    kandidat = sorted(cek.glob(f"{nama}_*"))
    if not kandidat:
        raise SystemExit(f"Contoh anotasi {nama} tidak ditemukan di {cek}")
    img = cv2.imread(str(kandidat[0]))
    if img is None:
        raise SystemExit(f"Gagal membaca {kandidat[0]}")
    img = cv2.resize(img, (480, 360))
    contoh.append(img)
montage = np.hstack(contoh)
cv2.imwrite(str(OUT / "01_contoh_anotasi_3kelas.jpg"), montage)

# 3) Ambil hasil eksperimen dari CSV
csv_path = ROOT / "hasil_praktik_4222401043.csv"
with open(csv_path, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

nama_exp = [r["eksperimen"] for r in rows]
map50 = [float(r["mAP50"]) for r in rows]
map5095 = [float(r["mAP50-95"]) for r in rows]
inferensi = [float(r["inferensi_ms"]) for r in rows]

# 4) Grafik perbandingan akurasi
x = np.arange(len(nama_exp))
lebar = 0.36
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - lebar / 2, map50, lebar, label="mAP50")
ax.bar(x + lebar / 2, map5095, lebar, label="mAP50-95")
ax.set_ylabel("Score")
ax.set_title("Perbandingan Akurasi E1, E2, dan E3")
ax.set_xticks(x)
ax.set_xticklabels(nama_exp)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "05_perbandingan_akurasi_E1_E2_E3.png", dpi=160)
plt.close(fig)

# 5) Grafik inference time
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(nama_exp, inferensi)
ax.set_ylabel("Inference Time (ms)")
ax.set_title("Perbandingan Waktu Inferensi")
ax.grid(axis="y", alpha=0.25)
for bar, nilai in zip(bars, inferensi):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{nilai:.1f} ms",
            ha="center", va="bottom")
fig.tight_layout()
fig.savefig(OUT / "06_perbandingan_inference_time.png", dpi=160)
plt.close(fig)

# 6) Prediksi visual test dengan best.pt
best = ROOT / "hasil_praktik" / "E1_pretrained" / "weights" / "best.pt"
test_dir = ROOT / "dataset_v1" / "images" / "test"
pred_project = ROOT / "hasil_prediksi"
model = YOLO(str(best))
model.predict(source=str(test_dir), imgsz=416, conf=0.25, device=0, save=True,
              project=str(pred_project), name="test", exist_ok=True, verbose=False)

pred_dir = pred_project / "test"
gambar_pred = sorted(
    p for p in pred_dir.iterdir()
    if p.suffix.lower() in (".jpg", ".jpeg", ".png")
)[:6]
if not gambar_pred:
    raise SystemExit(f"Tidak ada gambar prediksi di {pred_dir}")

tiles = []
for p in gambar_pred:
    img = cv2.imread(str(p))
    if img is None:
        continue
    tiles.append(cv2.resize(img, (480, 360)))

while len(tiles) < 6:
    tiles.append(np.zeros((360, 480, 3), dtype=np.uint8))
baris1 = np.hstack(tiles[:3])
baris2 = np.hstack(tiles[3:6])
cv2.imwrite(str(OUT / "07_hasil_test_3kelas.jpg"), np.vstack([baris1, baris2]))

print("\n=== README_ASSETS SELESAI ===")
for p in sorted(OUT.iterdir()):
    print(p.name)
