"""Thumbnails for the architecture figure (Figure 2 of the final report).

Writes into documentation/final_report/figures/:
    arch_grid.jpg      the Figure 1 frame with layer4's 1/32 grid drawn on it; one cell is
                       highlighted, since each cell becomes one 512-channel feature
    arch_dec{16,4,1}.jpg  the frame tinted where the U-Net predicts floor, with the final
                       prediction resampled to H/16, H/4 and H. They show the grid each decoder
                       stage works on; they are not the decoder's own (multi-channel) features.
                       Cropped to DEC_CROP around the curb so the blocks are visible in print.

Usage, from the repo root:
    python scripts/make_arch_figure.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import make_figures as mf                                   # noqa: E402  (shared style and helpers)
from src.dataset import build_transform                     # noqa: E402
from src.predict import best_checkpoint, predict, tint      # noqa: E402

FIG = REPO / "documentation" / "final_report" / "figures"
HIGHLIGHT_CELL = (6, 3)          # (row, col) of the layer4 cell to highlight: on the sidewalk
DEC_CROP = (220, 277, 580, 480)  # (left, top, right, bottom) px: zoom the decoder thumbnails on the curb
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 90]


def stage_cell(h: int, w: int, stride: int) -> float:
    """Side, in original-image pixels, of one cell at a stage with this stride.
    The model sees the image with its shorter side resized to 256."""
    return stride * min(h, w) / 256


def grid_image(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    cell = stage_cell(h, w, 32)
    out = (0.75 * bgr).astype(np.uint8)          # dim slightly so the grid reads
    for x in np.arange(0, w, cell):
        cv2.line(out, (round(x), 0), (round(x), h), (255, 255, 255), 2, cv2.LINE_AA)
    for y in np.arange(0, h, cell):
        cv2.line(out, (0, round(y)), (w, round(y)), (255, 255, 255), 2, cv2.LINE_AA)
    r, c = HIGHLIGHT_CELL
    p0 = (round(c * cell), round(r * cell))
    p1 = (round((c + 1) * cell), round((r + 1) * cell))
    out[p0[1]:p1[1], p0[0]:p1[0]] = bgr[p0[1]:p1[1], p0[0]:p1[0]]   # undim the highlighted cell
    cv2.rectangle(out, p0, p1, (0, 140, 255), 5)                    # orange (BGR)
    return out


def stage_mask(bgr: np.ndarray, prob: np.ndarray, stride: int) -> np.ndarray:
    h, w = prob.shape
    cell = stage_cell(h, w, stride)
    if cell > 1:
        small = cv2.resize(prob, (max(1, round(w / cell)), max(1, round(h / cell))),
                           interpolation=cv2.INTER_AREA)
        prob = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return tint(bgr[..., ::-1], prob > 0.5, mf.FLOOR_RGB)[..., ::-1]


def main():
    bgr = cv2.imread(str(FIG / "overview_input.jpg"))
    model, _, device = mf.load_models(best_checkpoint())
    prob = predict(model, build_transform(train=False), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), device)

    cv2.imwrite(str(FIG / "arch_grid.jpg"), grid_image(bgr), JPEG)
    for stride in (16, 4, 1):
        l, t, r, b = DEC_CROP
        cv2.imwrite(str(FIG / f"arch_dec{stride}.jpg"), stage_mask(bgr, prob, stride)[t:b, l:r], JPEG)
    print(f"wrote {FIG}/arch_*.jpg")


if __name__ == "__main__":
    main()
