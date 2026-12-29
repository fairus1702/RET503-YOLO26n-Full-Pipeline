"""Pertemuan 10-11: catat hasil konversi/kompresi ke MLflow sebagai run baru (jalankan di laptop, di folder PJ1).

Membaca hasil_konversi.json dari 10_benchmark.py. Setiap model menjadi satu run di experiment pj1-<NIM>,
bertag parent_run = run ID champion, supaya dashboard memperlihatkan perjalanan model.

Pemakaian:
  python 10_catat_konversi.py --nim 4222401003 --hasil hasil_konversi.json --mode-daya MAXN
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow

p = argparse.ArgumentParser()
p.add_argument("--nim", required=True)
p.add_argument("--hasil", default="hasil_konversi.json")
p.add_argument("--champion", default="champion/champion.json")
p.add_argument("--mode-daya", default="-")
args = p.parse_args()

mlflow.set_tracking_uri("sqlite:///mlflow.db")
exp = mlflow.set_experiment(f"pj1-{args.nim}")
champ = json.loads(Path(args.champion).read_text(encoding="utf-8"))

for r in json.loads(Path(args.hasil).read_text(encoding="utf-8")):
    lama = mlflow.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{r['nama']}'")
    for rid in lama.get("run_id", []):
        mlflow.delete_run(rid)
    with mlflow.start_run(run_name=r["nama"]):
        mlflow.log_params({"format": r["format"], "imgsz": r["imgsz"], "file": Path(r["file"]).name})
        mlflow.log_metrics({k: r[k] for k in ["val_mAP50", "val_mAP50_95", "val_precision", "val_recall",
                                             "latency_ms", "latency_p95_ms", "fps", "ukuran_mb"] if k in r})
        for kelas, ap in r.get("ap_per_kelas", {}).items():
            mlflow.log_metric(f"AP50_95_{kelas.replace(' ', '_')}", ap)
        selisih = None
        if champ.get("pytorch_val_mAP50_95") is not None:
            selisih = r["val_mAP50_95"] - champ["pytorch_val_mAP50_95"]
            mlflow.log_metric("selisih_mAP50_95_vs_champion", selisih)
        mlflow.set_tags({"parent_run": champ["run_id"], "champion": champ["nama"], "perangkat_fps": r["perangkat"],
                         "mode_daya": args.mode_daya, "dataset_sidik_jari": champ.get("dataset_sidik_jari") or "-"})
        mlflow.log_dict(r, "benchmark/hasil.json")
    s = f", selisih mAP50-95 vs champion {selisih:+.4f}" if selisih is not None else ""
    print(f"tercatat: {r['nama']} | mAP50-95 {r['val_mAP50_95']} | FPS {r['fps']}{s}")
