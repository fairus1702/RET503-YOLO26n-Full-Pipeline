"""Pertemuan 9, langkah 11: latih ulang eksperimen dari args.yaml-nya, dengan atau tanpa SATU perubahan.

Dipakai untuk dua hal:
  1. Membuat ulang best.pt yang hilang (pengaturan persis sama dengan eksperimen aslinya).
  2. Membuat eksperimen baru E4 = champion + SATU perubahan.

Hasil disimpan di hasil_praktik/<nama>/ (args.yaml, results.csv, grafik, weights/best.pt),
sehingga langsung terbaca oleh 08_catat_mlflow.py.

Pemakaian (dari folder PJ1):
  python 09_latih_ulang.py --dari E1_pretrained                               # buat ulang best.pt E1
  python 09_latih_ulang.py --dari E1_pretrained --nama E4_epochs50 --ubah epochs=50
  python 09_latih_ulang.py --dari E1_pretrained --nama E4_mosaic0 --ubah mosaic=0 --device cpu
"""
import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--dari", required=True, help="folder eksperimen asal di hasil_praktik/, misal E1_pretrained")
p.add_argument("--nama", default=None, help="nama eksperimen baru; kosongkan untuk membuat ulang yang lama")
p.add_argument("--ubah", default=None, help="SATU perubahan, format kunci=nilai, misal epochs=50")
p.add_argument("--data", default="dataset_v1/data.yaml")
p.add_argument("--device", default=None, help="0 untuk GPU, cpu untuk CPU (default: otomatis)")
args = p.parse_args()

asal = Path("hasil_praktik") / args.dari / "args.yaml"
if not asal.exists():
    raise SystemExit(f"{asal} tidak ditemukan.")
if not Path(args.data).exists():
    raise SystemExit(f"{args.data} tidak ditemukan. Ekstrak dataset PJ1 dulu (folder berisi data.yaml).")

cfg = yaml.safe_load(open(asal, encoding="utf-8"))
model = cfg.pop("model")
pakai = {k: cfg[k] for k in ["epochs", "imgsz", "batch", "seed", "deterministic", "pretrained", "optimizer",
                             "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "hsv_h", "hsv_s",
                             "hsv_v", "degrees", "translate", "scale", "fliplr", "mosaic", "mixup",
                             "close_mosaic", "patience", "cos_lr"] if k in cfg}
if args.ubah:
    k, v = args.ubah.split("=", 1)
    for ubah in (int, float):
        try:
            v = ubah(v)
            break
        except ValueError:
            pass
    if v in ("True", "False"):
        v = v == "True"
    pakai[k] = v

nama = args.nama or args.dari
pakai.update(data=args.data, project=str(Path("hasil_praktik").resolve()), name=nama, exist_ok=True,
             plots=True, verbose=False)
if args.device is not None:
    pakai["device"] = args.device

print(f"Melatih {nama} dari pengaturan {args.dari}" + (f", perubahan: {args.ubah}" if args.ubah else " (tanpa perubahan)"))
YOLO(model).train(**pakai)
print(f"\nSelesai: hasil_praktik/{nama}/weights/best.pt")
print("Lanjutkan: python 08_catat_mlflow.py --nim <NIM>")
