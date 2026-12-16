#!/usr/bin/env python3
"""Siapkan subset jagung PlantDoc-corrected ke format YOLO.

Sumber: KeenForgeAI/PlantDoc-corrected (Hugging Face, CC BY 4.0)
  https://huggingface.co/datasets/KeenForgeAI/PlantDoc-corrected
  Versi PlantDoc yang dibersihkan (29 kelas, label YOLO TXT + CSV per split).
  Hanya 3 kelas jagung yang tersedia di dataset ini (tidak ada kelas
  "daun jagung sehat" — daun sehat = tidak ada deteksi, ditangani
  Tahap 1 klasifikasi per kotak).

Pemetaan kelas -> id YOLO lokal:
  Corn Rust Leaf       -> 0 karat
  Corn Gray Leaf Spot  -> 1 bercak_abu_abu
  Corn Leaf Blight     -> 2 hawar

Label dibuat dari CSV resmi repo (xmin/ymin/xmax/ymax piksel +
width/height) -> format YOLO ternormalisasi. Gambar diunduh apa adanya
dari images/{split}/.

Output: data-yolo/{train,val,test}/{images,labels}/ + data-yolo/data.yaml
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO = "KeenForgeAI/PlantDoc-corrected"
SRC = Path(__file__).resolve().parent.parent / "data-yolo-src" / "csv"
OUT = Path(__file__).resolve().parent.parent / "data-yolo"

CLASS_MAP = {
    "Corn Rust Leaf": (0, "karat"),
    "Corn Gray Leaf Spot": (1, "bercak_abu_abu"),
    "Corn Leaf Blight": (2, "hawar"),
}


def main() -> int:
    from huggingface_hub import hf_hub_download

    stats = {}
    for split in ("train", "val", "test"):
        rows = list(csv.DictReader(open(SRC / f"{split}_labels.csv")))
        byimg = defaultdict(list)
        for r in rows:
            if r["class"] in CLASS_MAP:
                byimg[r["filename"]].append(r)
        img_dir = OUT / split / "images"
        lbl_dir = OUT / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        n_boxes = Counter()
        for fname, rs in sorted(byimg.items()):
            p = hf_hub_download(REPO, f"images/{split}/{fname}",
                                repo_type="dataset", local_dir=OUT / "_cache")
            # hf_hub_download menaruh file di _cache/images/...; salin ke tempat final
            import shutil
            dest = img_dir / fname
            shutil.copy2(p, dest)
            lines = []
            for r in rs:
                cid, _ = CLASS_MAP[r["class"]]
                w, h = float(r["width"]), float(r["height"])
                xmin, ymin, xmax, ymax = (float(r[k]) for k in
                                          ("xmin", "ymin", "xmax", "ymax"))
                xc = ((xmin + xmax) / 2) / w
                yc = ((ymin + ymax) / 2) / h
                bw = (xmax - xmin) / w
                bh = (ymax - ymin) / h
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                n_boxes[r["class"]] += 1
            stem = fname.rsplit(".", 1)[0]
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        stats[split] = (len(byimg), dict(n_boxes))
        print(f"{split}: {len(byimg)} gambar, kotak: {dict(n_boxes)}")

    (OUT / "data.yaml").write_text(
        "# path di-resolve ultralytics terhadap cwd (root proyek),\n"
        "# jadi train/val/test ditulis relatif ke root proyek.\n"
        "path: .\n"
        "train: data-yolo/train/images\n"
        "val: data-yolo/val/images\n"
        "test: data-yolo/test/images\n\n"
        "nc: 3\n"
        "names: [karat, bercak_abu_abu, hawar]\n"
    )
    print("data.yaml ditulis")
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
