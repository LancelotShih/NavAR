"""How much of each floor class (and road) the U-Net saw in training, used in Qualitative Results.

Counts pixels and images per class in the raw ADE20K annotations of my training split
(splits/train.txt), and how often sidewalk images also contain road (labelled not floor).

Usage, from the repo root:
    python scripts/train_class_mix.py
"""

from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
ANN = REPO / "data" / "raw" / "ADEChallengeData2016" / "annotations" / "training"
CLASSES = {"floor": 4, "rug": 29, "sidewalk": 12, "path": 53, "road": 7}   # ADE20K label values
FLOOR = ("floor", "rug", "sidewalk", "path")


def count(id_: str) -> list[int]:
    ann = cv2.imread(str(ANN / f"{id_}.png"), cv2.IMREAD_UNCHANGED)
    return [int((ann == v).sum()) for v in CLASSES.values()]


def main():
    ids = (REPO / "splits" / "train.txt").read_text().split()
    with Pool(8) as pool:
        counts = np.array(pool.map(count, ids, chunksize=200))
    names = list(CLASSES)
    px, imgs = counts.sum(0), (counts > 0).sum(0)
    floor_px = sum(px[names.index(k)] for k in FLOOR)
    for k, n, m in zip(names, px, imgs):
        print(f"{k:9s} pixels = {n / floor_px:6.1%} of floor pixels   in {m:5d} images ({m / len(ids):.1%})")
    sw, rd = counts[:, names.index("sidewalk")] > 0, counts[:, names.index("road")] > 0
    print(f"sidewalk images that also contain road: {(sw & rd).sum() / sw.sum():.1%}")
    print(f"road : sidewalk pixels = {px[names.index('road')] / px[names.index('sidewalk')]:.1f} : 1")


if __name__ == "__main__":
    main()
