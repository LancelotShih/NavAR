"""Make the figures that are new in the final report (the rest are reused from the progress report).

Writes into documentation/final_report/figures/:
    overview_{input,mask,nav}.jpg  one video frame: raw, U-Net floor mask, navigation arrow (Figure 1)
    self_qualitative.pdf           my own photos at the 90th/50th/10th percentile of U-Net IoU + worst
    nav_frames.pdf                 three moments from the navigation demo

Needs, from the repo root:
    python -m src.evaluate --split self_batch_2      (outputs/eval_self_batch_2/per_image.csv)
    python -m src.navigate data/videos/nCDi_LN9zMo2.mp4   (outputs/video/nCDi_LN9zMo2_nav.mp4)

Usage:
    python scripts/make_final_figures.py
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import make_figures as mf                                   # noqa: E402  (shared style and helpers)
from src.dataset import build_transform                     # noqa: E402
from src.predict import best_checkpoint, predict, tint      # noqa: E402

FIG = REPO / "documentation" / "final_report" / "figures"

# Bystanders to blur in the published figure, as (left, top, right, bottom) fractions of the photo.
# Blurred after the models run, so scores and masks are unchanged; only the picture is hidden.
BLUR = {"20261126_131705": (0.79, 0.37, 1.0, 1.0)}   # pedestrian on the right of the worst photo


def blurred_run_example(split, id_, model, threshold, device):
    rgb, mask, preds = _run_example(split, id_, model, threshold, device)
    if id_ in BLUR:
        h, w = rgb.shape[:2]
        l, t, r, b = BLUR[id_]
        x0, y0, x1, y1 = int(l * w), int(t * h), int(r * w), int(b * h)
        rgb = rgb.copy()
        rgb[y0:y1, x0:x1] = cv2.GaussianBlur(rgb[y0:y1, x0:x1], (0, 0), sigmaX=max(w, h) / 40)
    return rgb, mask, preds


_run_example = mf.run_example
mf.run_example = blurred_run_example   # qualitative() looks it up in make_figures at call time


def read_frame(video: Path, t: float):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * (cap.get(cv2.CAP_PROP_FPS) or 30.0)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"could not read {video} at {t}s")
    return frame


def pick_self(split: str) -> list[str]:
    # same rule as the progress report (90th / 50th / 10th percentile of U-Net IoU), plus the worst
    with open(REPO / "outputs" / f"eval_{split}" / "per_image.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["unet"] and float(r["floor_frac"]) > 0.05]
    rows.sort(key=lambda r: float(r["unet"]))
    return [rows[int(q * (len(rows) - 1))]["id"] for q in (0.9, 0.5, 0.1)] + [rows[0]["id"]]


def overview(video: Path, nav: Path, t: float, model, device) -> None:
    frame = read_frame(video, t)
    prob = predict(model, build_transform(train=False), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), device)
    mask = tint(frame[..., ::-1], prob > 0.5, mf.FLOOR_RGB)[..., ::-1]
    q = [cv2.IMWRITE_JPEG_QUALITY, 90]
    cv2.imwrite(str(FIG / "overview_input.jpg"), frame, q)
    cv2.imwrite(str(FIG / "overview_mask.jpg"), mask, q)
    cv2.imwrite(str(FIG / "overview_nav.jpg"), read_frame(nav, t), q)


def nav_frames(nav: Path, moments: list[tuple[float, str]]) -> None:
    fig, axes = plt.subplots(1, len(moments), figsize=(6.9, 1.45))
    for ax, (t, text) in zip(axes, moments):
        ax.imshow(cv2.cvtColor(read_frame(nav, t), cv2.COLOR_BGR2RGB), aspect="auto")
        ax.set_title(f"({'abc'[moments.index((t, text))]}) {int(t) // 60}:{int(t) % 60:02d}  {text}", fontsize=7)
        ax.axis("off")
    fig.tight_layout(pad=0.1, w_pad=0.3)
    fig.savefig(FIG / "nav_frames.pdf", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="self_batch_2", help="my own labelled photos")
    ap.add_argument("--video", type=Path, default=REPO / "data" / "videos" / "nCDi_LN9zMo2.mp4")
    ap.add_argument("--overview-t", type=float, default=57.0, help="second of the video used in Figure 1")
    args = ap.parse_args()
    nav = REPO / "outputs" / "video" / f"{args.video.stem}_nav.mp4"

    FIG.mkdir(parents=True, exist_ok=True)
    mf.FIG = FIG                                   # make_figures writes into its own FIG
    model, threshold, device = mf.load_models(best_checkpoint())

    ids = pick_self(args.split)
    mf.qualitative(args.split, ids, model, threshold, device)
    (FIG / "qualitative.pdf").rename(FIG / "self_qualitative.pdf")
    print("self examples:", ids)

    overview(args.video, nav, args.overview_t, model, device)
    nav_frames(nav, [(2.0, "crowded sidewalk"),
                     (40.0, "after turning right"),
                     (57.0, "near the curb")])
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()
