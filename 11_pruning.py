"""Pertemuan 11: eksperimen pruning sederhana (L1 unstructured) pada best.pt champion.

Membuang persentase bobot konvolusi terkecil menjadi nol, lalu menyimpan model baru. Tujuannya untuk
MEMBANDINGKAN dampak pruning pada akurasi; pruning unstructured seperti ini biasanya tidak mempercepat
inferensi di GPU, karena ukuran tensor tidak berubah. Ukur sendiri dengan 10_benchmark.py.

Pemakaian:
  python 11_pruning.py --model champion/best.pt --persen 30
"""
import argparse

import torch
import torch.nn.utils.prune as prune
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--model", default="champion/best.pt")
p.add_argument("--persen", type=int, default=30)
args = p.parse_args()

m = YOLO(args.model)
total = nol = 0
for mod in m.model.modules():
    if isinstance(mod, torch.nn.Conv2d):
        prune.l1_unstructured(mod, name="weight", amount=args.persen / 100)
        prune.remove(mod, "weight")
        total += mod.weight.numel()
        nol += int((mod.weight == 0).sum())
keluar = args.model.replace(".pt", f"_pruned{args.persen}.pt")
m.save(keluar)
print(f"Bobot konvolusi bernilai nol: {nol / total:.1%}. Tersimpan: {keluar}")
