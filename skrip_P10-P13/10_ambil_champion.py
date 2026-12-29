"""Pertemuan 10, langkah 1: ambil model champion dari MLflow (jalankan di laptop, di folder PJ1).

Mencari run bertag stage = champion di experiment pj1-<NIM>, lalu mengunduh best.pt dan args.yaml
ke folder champion/ dan menulis champion/champion.json (run ID, imgsz, metrik pembanding).

Pemakaian:
  python 10_ambil_champion.py --nim 4222401003
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
import yaml

p = argparse.ArgumentParser()
p.add_argument("--nim", required=True)
p.add_argument("--experiment", default=None)
p.add_argument("--keluar", default="champion")
args = p.parse_args()

mlflow.set_tracking_uri("sqlite:///mlflow.db")
exp = mlflow.get_experiment_by_name(args.experiment or f"pj1-{args.nim}")
if exp is None:
    raise SystemExit("Experiment tidak ditemukan. Jalankan dari folder PJ1 yang berisi mlflow.db.")

runs = mlflow.search_runs([exp.experiment_id], filter_string="tags.stage = 'champion'")
if len(runs) == 0:
    raise SystemExit("Belum ada run bertag stage = champion. Tandai champion dulu (pertemuan 9, langkah 10).")
if len(runs) > 1:
    raise SystemExit("Ada lebih dari satu champion: " + ", ".join(runs["tags.mlflow.runName"]) + ". Sisakan satu.")
run = runs.iloc[0]
run_id, nama = run.run_id, run["tags.mlflow.runName"]

out = Path(args.keluar)
out.mkdir(exist_ok=True)
try:
    mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="weights/best.pt", dst_path=str(out))
except Exception:
    raise SystemExit(f"Run {nama} tidak menyimpan weights/best.pt. Lengkapi dulu (pertemuan 9, langkah 11).")
mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="training/args.yaml", dst_path=str(out))

a = yaml.safe_load(open(out / "args.yaml", encoding="utf-8")) or {}
info = {
    "run_id": run_id,
    "nama": nama,
    "imgsz": int(a.get("imgsz", 640)),
    "data": a.get("data"),
    "dataset_sidik_jari": run.get("tags.dataset_sidik_jari"),
    "pytorch_val_mAP50_95": run.get("metrics.val_mAP50_95"),
    "pytorch_latency_ms": run.get("metrics.latency_ms"),
}
info = {k: (None if v != v else v) for k, v in info.items()}  # NaN -> None
(out / "champion.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(f"Champion: {nama} (run {run_id[:8]}), imgsz {info['imgsz']}")
print(f"Tersimpan: {out / 'best.pt'} dan {out / 'champion.json'}")
