"""How the colour baseline works, on one validation photo (the baseline figure of the final report).

Writes documentation/final_report/figures/baseline_steps.pdf, four panels:
    (a) the photo with the seed patch (bottom 20% of rows, middle 30% of columns) outlined
    (b) each pixel's colour distance (MSE in Lab) from the seed patch's mean colour
    (c) the baseline's floor: pixels with distance below the tuned threshold
    (d) the ground-truth label

The photo is ADE_train_00000215 from my validation split (not the test set). It sits at the
baseline's median IoU among validation photos whose seed patch is floor and whose floor covers at
least 20% of the image, so it shows a typical result rather than a best case.

Usage, from the repo root (after python -m src.baseline):
    python scripts/make_baseline_figure.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import make_figures as mf                                                  # noqa: E402  (shared style)
from src.baseline import OUT as BASELINE_DIR, baseline_transform, color_distance, seed_patch, to_rgb  # noqa: E402
from src.dataset import IGNORE, FloorDataset                               # noqa: E402
from src.evaluate import image_iou                                         # noqa: E402
from src.predict import tint                                               # noqa: E402

FIG = REPO / "documentation" / "final_report" / "figures"
EXAMPLE = ("val", "ADE_train_00000215")
SEED_RGB = "#ff8c00"   # orange, as in the architecture figure


def main():
    split, id_ = EXAMPLE
    ds = FloorDataset(split, transform=baseline_transform())
    image, mask = ds[ds.ids.index(id_)]
    rgb, m = to_rgb(image), mask.numpy()
    tau = json.loads((BASELINE_DIR / "threshold.json").read_text())["threshold"]

    mse = color_distance(rgb)
    pred = mse < tau
    iou = image_iou(mask.new_tensor(pred, dtype=bool), mask)
    h, w = m.shape
    rows, cols = seed_patch(h, w)

    fig, axes = plt.subplots(1, 4, figsize=(6.9, 1.55))
    titles = ["(a) seed patch, assumed floor",
              f"(b) colour distance (white = close)",
              f"(c) floor where distance $< {tau}$",
              "(d) ground truth"]
    panels = [rgb,
              None,
              tint(rgb, pred, mf.FLOOR_RGB),
              tint(tint(rgb, m == 1, mf.FLOOR_RGB), m == IGNORE, mf.IGNORE_RGB)]
    for ax, title, img in zip(axes, titles, panels):
        if img is None:
            # log scale so near and far colours both show; white = close to the floor colour
            ax.imshow(np.log10(mse + 1), cmap="Greys", aspect="auto")
            ax.contour(pred, levels=[0.5], colors=[np.array(mf.FLOOR_RGB) / 255], linewidths=0.8)
        else:
            ax.imshow(img, aspect="auto")
        ax.set_title(title, fontsize=7, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].add_patch(plt.Rectangle((cols.start, rows.start), cols.stop - cols.start - 1,
                                    rows.stop - rows.start - 1, fill=False, ec=SEED_RGB, lw=1.5))
    axes[2].text(0.03, 0.05, f"IoU {iou:.2f}", transform=axes[2].transAxes, fontsize=7, color="white",
                 bbox=dict(facecolor="black", alpha=0.6, pad=1.2, lw=0))

    fig.tight_layout(pad=0.1, w_pad=0.3)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "baseline_steps.pdf", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {FIG / 'baseline_steps.pdf'}  (IoU {iou:.2f})")


if __name__ == "__main__":
    main()
