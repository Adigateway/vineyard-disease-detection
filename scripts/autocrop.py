#!/usr/bin/env python3
"""
Step 5: cut the target region out of every photo, without a human.

Takes the middle FRACTION of each frame. That sounds crude, and it is - but it
is what the mount geometry buys you: a fixed working distance and viewing
angle put the target in the same part of every frame, so a fixed box finds it.

Measured in the transfer setting over four training seeds (see README):

    hand-drawn boxes          0.807 +- 0.055
    automatic centre 60%      0.815 +- 0.052
    whole frame, no crop      0.684 +- 0.022

The first two are indistinguishable - the gap is far smaller than the spread
between seeds - so the claim is that automatic cropping is NO WORSE, not that
it is better. Cropping itself is what matters: whole frames lose 13 points.

This is the step that makes unattended capture possible. With manual cropping
in the pipeline, a rover could not run it; without any cropping, accuracy
collapses. A fixed geometric box is the cheapest thing that works.

Existing crops are never touched. Any image already listed in crop_boxes.csv
keeps whatever decision is recorded there, including hand-drawn boxes and
rejections, so this can be re-run safely and mixed with crop_tool.py.

    python autocrop.py                 # crop whatever is still uncropped
    python autocrop.py --fraction 0.5  # tighter box
    python autocrop.py --redo          # re-cut everything, overwriting
    python autocrop.py --list          # report only, write nothing
"""
import argparse, os
import cv2

from crop_tool import load_boxes, save_boxes, build_jobs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def centre_box(w, h, frac):
    """Pixel box covering the middle `frac` of a w x h frame."""
    bw, bh = int(round(w * frac)), int(round(h * frac))
    return (w - bw) // 2, (h - bh) // 2, (w - bw) // 2 + bw, (h - bh) // 2 + bh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--classes", nargs="+", default=["esca", "healthy"])
    ap.add_argument("--fraction", type=float, default=0.6,
                    help="side length of the box as a fraction of the frame")
    ap.add_argument("--redo", action="store_true",
                    help="re-cut images that already have a crop")
    ap.add_argument("--list", action="store_true", help="report, write nothing")
    args = ap.parse_args()

    if not 0.1 <= args.fraction <= 1.0:
        raise SystemExit("--fraction must be between 0.1 and 1.0")

    tiff_root = os.path.join(args.dataset, "tiff")
    crops_root = os.path.join(args.dataset, "crops")
    csv_path = os.path.join(crops_root, "crop_boxes.csv")

    jobs = build_jobs(tiff_root, args.classes)
    if not jobs:
        raise SystemExit(f"no TIFFs under {tiff_root} - run convert_to_tiff.py first")
    boxes = load_boxes(csv_path)
    todo = jobs if args.redo else [j for j in jobs if j[1] not in boxes]

    kept = len(jobs) - len(todo)
    print(f"{len(jobs)} images | {kept} already cropped | {len(todo)} to do "
          f"| centre {args.fraction:.0%}")
    if args.list or not todo:
        if not todo:
            print("nothing to do")
        return

    done = 0
    for label, tif in todo:
        src = cv2.imread(os.path.join(tiff_root, label, tif), cv2.IMREAD_UNCHANGED)
        if src is None:
            print(f"  unreadable, skipped: {tif}")
            continue
        h, w = src.shape[:2]
        x0, y0, x1, y1 = centre_box(w, h, args.fraction)
        out_dir = os.path.join(crops_root, label)
        os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(os.path.join(out_dir, tif), src[y0:y1, x0:x1],
                    [cv2.IMWRITE_TIFF_COMPRESSION, 5])
        boxes[tif] = {"tif": tif, "label": label, "status": "auto",
                      "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                      "w": x1 - x0, "h": y1 - y0}
        done += 1
        if done % 25 == 0:
            save_boxes(csv_path, boxes)
            print(f"  {done}/{len(todo)}", flush=True)

    save_boxes(csv_path, boxes)
    print(f"cropped {done} images -> {crops_root}")
    print(f"box record -> {csv_path}")


if __name__ == "__main__":
    main()
