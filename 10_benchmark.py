"""Pertemuan 10-11: validasi akurasi dan ukur kecepatan satu atau beberapa model (jalankan di Jetson atau laptop).

Untuk setiap model: mAP di data val (batch 1), AP per kelas, lalu latency dan FPS dengan cara yang sama
seperti pertemuan 9 (10 pemanasan, 50 gambar, batch 1). Hasil ditambahkan ke file JSON, yang nanti
dicatat ke MLflow dengan 10_catat_konversi.py di laptop.

Pemakaian (nama:file, dipisah spasi):
  python 10_benchmark.py --data data.yaml --imgsz 416 --device 0 --perangkat "Jetson Orin Nano, MAXN" \
      --model E1-pytorch:champion/best.pt E1-onnx:best.onnx E1-trt-fp16:best.engine
  python 10_benchmark.py --data data.yaml --imgsz 416 --device cpu --perangkat "Laptop i7 CPU" \
      --model E1-openvino:champion/best_openvino_model E1-openvino-int8:champion/best_int8_openvino_model
"""
import argparse
import json
import platform
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--model", nargs="+", required=True, help="nama:path, misal E1-onnx:best.onnx")
p.add_argument("--data", required=True)
p.add_argument("--imgsz", type=int, required=True, help="harus sama dengan imgsz champion")
p.add_argument("--device", default="0")
p.add_argument("--perangkat", default=None, help="nama perangkat dan mode daya, untuk tag")
p.add_argument("--hasil", default="hasil_konversi.json")
p.add_argument("--n", type=int, default=50)
args = p.parse_args()


def folder_val(data_yaml):
    d = yaml.safe_load(open(data_yaml, encoding="utf-8"))
    base = Path(d.get("path") or Path(data_yaml).parent)
    v = d["val"][0] if isinstance(d["val"], list) else d["val"]
    return base / v


def jenis(path):
    n = Path(path).name.lower().rstrip("/\\")
    for akhir, nama in [("_openvino_model", "openvino"), ("_ncnn_model", "ncnn"), ("_saved_model", "tf")]:
        if n.endswith(akhir):
            return nama + ("-int8" if "int8" in n else "")
    return (Path(path).suffix.lstrip(".") or "?") + ("-int8" if "int8" in n else "")


def ukuran_mb(path):
    q = Path(path)
    b = sum(f.stat().st_size for f in q.rglob("*") if f.is_file()) if q.is_dir() else q.stat().st_size
    return round(b / 1e6, 2)


def ukur(model, gambar, pemanasan=10):
    for g in gambar[:pemanasan]:
        model.predict(str(g), imgsz=args.imgsz, device=args.device, verbose=False)
    w = []
    for g in gambar:
        t0 = time.perf_counter()
        model.predict(str(g), imgsz=args.imgsz, device=args.device, verbose=False)
        w.append((time.perf_counter() - t0) * 1000)
    w.sort()
    rata = sum(w) / len(w)
    return rata, w[int(0.95 * (len(w) - 1))], 1000 / rata


gambar = sorted(x for x in folder_val(args.data).rglob("*") if x.suffix.lower() in (".jpg", ".jpeg", ".png"))[: args.n]
if not gambar:
    raise SystemExit("Tidak ada gambar val. Periksa path di data.yaml.")

f = Path(args.hasil)
hasil = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
for item in args.model:
    nama, path = item.split(":", 1)
    print(f"\n[{nama}] {path}")
    m = YOLO(path, task="detect")
    v = m.val(data=args.data, imgsz=args.imgsz, batch=1, device=args.device, plots=False, verbose=False)
    per_kelas = {v.names[int(c)]: round(float(ap), 4) for c, ap in zip(v.box.ap_class_index, v.box.maps[v.box.ap_class_index])}
    lat, p95, fps = ukur(YOLO(path, task="detect"), gambar)
    r = {
        "nama": nama, "file": path, "format": jenis(path), "imgsz": args.imgsz,
        "val_mAP50": round(float(v.box.map50), 4), "val_mAP50_95": round(float(v.box.map), 4),
        "val_precision": round(float(v.box.mp), 4), "val_recall": round(float(v.box.mr), 4),
        "latency_ms": round(lat, 2), "latency_p95_ms": round(p95, 2), "fps": round(fps, 1),
        "ap_per_kelas": per_kelas, "perangkat": args.perangkat or f"{platform.node()} ({args.device})",
        "ukuran_mb": ukuran_mb(path),
    }
    hasil = [h for h in hasil if h["nama"] != nama] + [r]
    print(f"  mAP50-95 {r['val_mAP50_95']} | FPS {r['fps']} | latency {r['latency_ms']} ms | {r['ukuran_mb']} MB")

f.write_text(json.dumps(hasil, indent=2), encoding="utf-8")
print(f"\nTersimpan di {f}. Salin ke laptop, lalu jalankan 10_catat_konversi.py.")
