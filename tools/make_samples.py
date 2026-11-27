"""Build the sample-photo gallery for the RIMBA web demo from the official test set.

The models were trained only on the train set, so test photos were never seen in training.
Photos are drawn at random with a fixed seed; they are not picked by prediction (the test labels
are not public). Test photos with a near-duplicate (dHash) in the train set are skipped, because
the models may have trained on that duplicate.

Usage:
  python3 tools/make_samples.py --data <competition dir with train.csv and test/> --out . [--n 30]
Writes <out>/samples/NN.jpg, <out>/samples/t/NN.jpg (thumbnails) and <out>/samples.js.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

PICK_SEED = 20261128
DISPLAY_LONG = 640       # long side of the photo the web analyses
THUMB = 200
NEAR_DUP = 10            # dHash Hamming distance treated as the same photo


def dhash(path):
    with Image.open(path) as im:
        im.draft("L", (64, 64))
        g = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return np.unpackbits(np.packbits((a[:, 1:] > a[:, :-1]).ravel()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)

    train_bits = np.stack([dhash(data / "train" / i) for i in pd.read_csv(data / "train.csv").id]).astype(bool)
    test_ids = pd.read_csv(data / "sample_submission.csv").id.tolist()

    (out / "samples" / "t").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(PICK_SEED)
    samples, skipped = [], 0
    for idx in rng.permutation(len(test_ids)):
        test_id = test_ids[idx]
        path = data / "test" / test_id
        if ((train_bits != dhash(path).astype(bool)).sum(1) <= NEAR_DUP).any():
            skipped += 1
            continue
        key = f"{len(samples) + 1:02d}"
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        display = image.copy()
        display.thumbnail((DISPLAY_LONG, DISPLAY_LONG), Image.Resampling.LANCZOS)
        display.save(out / "samples" / f"{key}.jpg", "JPEG", quality=84, optimize=True, progressive=True)
        ImageOps.fit(image, (THUMB, THUMB), Image.Resampling.LANCZOS).save(
            out / "samples" / "t" / f"{key}.jpg", "JPEG", quality=76, optimize=True, progressive=True)
        samples.append({"key": key, "id": test_id})
        if len(samples) == args.n:
            break
    print(f"{len(samples)} samples, {skipped} skipped as near-duplicates of train photos")

    body = json.dumps(samples, separators=(",", ":"))
    (out / "samples.js").write_text(
        "// Foto contoh: foto acak dari data uji resmi, tidak pernah dilihat model saat pelatihan\n"
        "// (dibuat oleh tools/make_samples.py). Label data uji tidak publik, jadi tidak ada kunci jawaban.\n"
        f"window.RIMBA_SAMPLES = {body};\n")


if __name__ == "__main__":
    main()
