"""Pick example photos per class from the official train set for the plant list ("Daftar tanaman").

Photos are drawn at random with a fixed seed. A photo that is a near-duplicate (dHash) of one already
picked for the same class is skipped, so the photos of a class look different from each other.

Usage:
  python3 tools/make_species_photos.py --data <competition dir with train.csv> --out . [--per-class 5]
Writes <out>/species/NN-K.jpg (NN = class index as in class_mapping.csv, K = 1..per-class).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

PICK_SEED = 20261128
SIZE = 192               # square thumbnail, shown at about 60-100 px
NEAR_DUP = 12            # dHash Hamming distance treated as the same photo


def dhash(image):
    g = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--per-class", type=int, default=5)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    (out / "species").mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data / "train.csv")
    rng = np.random.default_rng(PICK_SEED)
    for label in range(30):
        ids = train.id[train.label == label].tolist()
        picked, hashes = [], []
        for i in rng.permutation(len(ids)):
            with Image.open(data / "train" / ids[i]) as handle:
                image = handle.convert("RGB")
            h = dhash(image)
            if any((h != other).sum() <= NEAR_DUP for other in hashes):
                continue
            picked.append(ids[i])
            hashes.append(h)
            thumb = ImageOps.fit(image, (SIZE, SIZE), Image.Resampling.LANCZOS, centering=(0.5, 0.45))
            thumb.save(out / "species" / f"{label:02d}-{len(picked)}.jpg", "JPEG", quality=78,
                       optimize=True, progressive=True)
            if len(picked) == args.per_class:
                break
        print(f"{label:02d}: {', '.join(Path(p).name for p in picked)}")


if __name__ == "__main__":
    main()
