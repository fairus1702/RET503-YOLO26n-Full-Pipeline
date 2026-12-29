from pathlib import Path
import argparse
import shutil
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMBER = ROOT / "00_data_asli"
OUTPUT = ROOT / "dataset_yolo"

KELAS_ID = {
    "balok_hijautua": 0,
    "balok_hitam": 1,
    "balok_merahmuda": 2,
}

def cari_bbox(img, nama_kelas):
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    if nama_kelas in ("balok_hijautua", "balok_merahmuda"):
        mask = np.where(hsv[:, :, 1] > 40, 255, 0).astype(np.uint8)
    else:
        v = hsv[:, :, 2]
        ambang = int(max(45, min(130, float(np.median(v)) - 45)))
        mask = np.where(v < ambang, 255, 0).astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    kandidat = []
    for c in contours:
        area = cv2.contourArea(c)
        if h * w * 0.002 <= area <= h * w * 0.60:
            x, y, bw, bh = cv2.boundingRect(c)
            kandidat.append((area, x, y, bw, bh))

    if not kandidat:
        return None

    _, x, y, bw, bh = max(kandidat, key=lambda x: x[0])
    pad = max(2, round(min(h, w) * 0.006))

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w - 1, x + bw + pad)
    y2 = min(h - 1, y + bh + pad)

    return x1, y1, x2, y2

def simpan_label(path, class_id, bbox, shape):
    h, w = shape[:2]
    x1, y1, x2, y2 = bbox

    cx = ((x1 + x2) / 2) / w
    cy = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h

    path.write_text(
        f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n",
        encoding="utf-8",
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kelas",
        nargs=3,
        default=["balok_hijautua", "balok_hitam", "balok_merahmuda"],
    )
    parser.add_argument("--jumlah", type=int, default=120)
    args = parser.parse_args()

    for nama in args.kelas:
        if nama not in KELAS_ID:
            raise SystemExit(f"Kelas tidak didukung: {nama}")
        if not (SUMBER / nama).exists():
            raise SystemExit(f"Folder tidak ditemukan: {SUMBER / nama}")

    if OUTPUT.exists():
        raise SystemExit(
            f"{OUTPUT} sudah ada.\n"
            "Hapus/rename folder dataset_yolo dulu supaya STEP 00 dimulai bersih."
        )

    images_dir = OUTPUT / "images"
    labels_dir = OUTPUT / "labels"
    preview_dir = OUTPUT / "preview"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    preview_dir.mkdir(parents=True)

    (OUTPUT / "classes.txt").write_text(
        "\n".join(args.kelas) + "\n",
        encoding="utf-8",
    )

    berhasil = {nama: 0 for nama in args.kelas}
    gagal = []

    for nama in args.kelas:
        semua = sorted(
            p for p in (SUMBER / nama).iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )[:args.jumlah]

        for img_path in semua:
            img = cv2.imread(str(img_path))
            if img is None:
                gagal.append((img_path.name, "gagal dibaca"))
                continue

            bbox = cari_bbox(img, nama)
            if bbox is None:
                gagal.append((img_path.name, "bbox tidak ditemukan"))
                continue

            tujuan_gambar = images_dir / img_path.name
            shutil.copy2(img_path, tujuan_gambar)

            simpan_label(
                labels_dir / f"{img_path.stem}.txt",
                args.kelas.index(nama),
                bbox,
                img.shape,
            )

            if berhasil[nama] < 10:
                x1, y1, x2, y2 = bbox
                preview = img.copy()
                cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    preview,
                    nama,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )
                cv2.imwrite(str(preview_dir / img_path.name), preview)

            berhasil[nama] += 1

    print("\n=== STEP 00 SELESAI ===")
    for nama in args.kelas:
        print(f"{nama:20s}: {berhasil[nama]} gambar + label")

    total = sum(berhasil.values())
    print(f"TOTAL                : {total}")
    print(f"GAGAL                : {len(gagal)}")
    print(f"Dataset               : {OUTPUT}")
    print(f"Preview               : {preview_dir}")

    if gagal:
        print("\nFile yang perlu dicek:")
        for nama_file, alasan in gagal:
            print(f"- {nama_file}: {alasan}")

if __name__ == "__main__":
    main()
