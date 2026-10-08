#!/usr/bin/env python3
"""
Step 1b: reduce the 3-photos-per-vine block to one photo per vine.

The first 105 JPGs in dataset/healthy were shot roughly three-per-vine, but the
exact vine boundaries could not be recovered from the files: the consecutive-
threes rhythm only holds for photos 1-29, the runs between shooting breaks are
not divisible by 3, time-gap clustering yields no clean triples, and image
similarity carries no signal (within-triple 0.30 vs between-vine 0.28).

So this does NOT try to identify vines. It keeps every 3rd photo at a fixed
stride. That does not guarantee one photo per vine, but it does guarantee that
no two kept photos are adjacent in the shooting order, which bounds how
correlated the kept set can be. State this limitation in the write-up.

The global offset (0, 1 or 2) is chosen by median sharpness, which keeps the
stride intact while avoiding a systematically blurry phase.

Nothing is deleted; unused photos move to dataset/setaside_triples/.
Dry run by default. Pass --apply to move files.
"""

import argparse
import csv
import os
import re
import shutil
import statistics as st
import sys

import cv2

# Project root = the folder containing this scripts/ directory, so the whole
# Thesis/ folder can be copied anywhere and every default still resolves.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


NAME_RE = re.compile(r"^(?P<stem>2024_\d{4}_(?P<time>\d{6})_(?P<seq>\d{3}))\.JPG$")
WORK_WIDTH = 1024


def sharpness(path):
    """Variance of the Laplacian at a fixed working width."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"could not read {path}")
    h, w = img.shape
    if w != WORK_WIDTH:
        img = cv2.resize(img, (WORK_WIDTH, max(1, round(h * WORK_WIDTH / w))),
                         interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--healthy", default=os.path.join(ROOT, "dataset", "healthy"))
    ap.add_argument("--setaside", default=os.path.join(ROOT, "dataset", "setaside_triples"))
    ap.add_argument("--count", type=int, default=105,
                    help="how many leading JPGs are in the 3-per-vine block")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--offset", type=int, default=None,
                    help="force an offset instead of picking by sharpness")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    allj = sorted(n for n in os.listdir(args.healthy) if NAME_RE.match(n))
    if len(allj) < args.count:
        sys.exit(f"only {len(allj)} JPGs in {args.healthy}, need {args.count}")
    block, singles = allj[:args.count], allj[args.count:]

    print(f"healthy JPGs      : {len(allj)}")
    print(f"3-per-vine block  : {len(block)} photos")
    print(f"already 1-per-vine: {len(singles)} photos, untouched\n")

    print("scoring sharpness...")
    scores = {n: sharpness(os.path.join(args.healthy, n)) for n in block}

    print("\noffset comparison (stride 3, all keep the non-adjacency guarantee):")
    stats = {}
    for off in range(args.stride):
        sel = block[off::args.stride]
        med = st.median(scores[n] for n in sel)
        stats[off] = (sel, med)
        print(f"  offset {off}: {len(sel):3d} photos, median sharpness {med:7.1f}")

    off = args.offset if args.offset is not None else max(stats, key=lambda o: stats[o][1])
    keep = stats[off][0]
    drop = [n for n in block if n not in set(keep)]
    print(f"\nchosen offset {off} -> keep {len(keep)}, set aside {len(drop)}")
    print(f"final healthy set : {len(keep) + len(singles)} photos")

    gaps = [block.index(keep[i]) - block.index(keep[i - 1]) for i in range(1, len(keep))]
    print(f"minimum spacing between kept photos: {min(gaps)} "
          f"(must be >1 for the non-adjacency guarantee)")

    rows = [{"jpg": n, "sharpness": round(scores[n], 1),
             "position": block.index(n) + 1, "kept": n in set(keep)} for n in block]

    if not args.apply:
        print("\nDry run - nothing moved. Re-run with --apply.")
        return

    os.makedirs(args.setaside, exist_ok=True)
    # The JPG->RAW pairing comes from the manifest written by split_dataset.py.
    # Matching on the _NNN.RAW suffix is NOT safe: the camera's counter resets
    # several times, so a suffix can name more than one file.
    manifest = os.path.join(os.path.dirname(args.setaside), "manifest.csv")
    with open(manifest) as fh:
        pairing = {r["jpg"]: r["raw"] for r in csv.DictReader(fh) if r["raw"]}
    moved = 0
    for n in drop:
        members = [n] + ([pairing[n]] if n in pairing else [])
        for name in members:
            s, d = os.path.join(args.healthy, name), os.path.join(args.setaside, name)
            if os.path.exists(s) and not os.path.exists(d):
                shutil.move(s, d)
                moved += 1

    log = os.path.join(os.path.dirname(args.setaside), "triple_selection.csv")
    with open(log, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["jpg", "sharpness", "position", "kept"])
        w.writeheader()
        w.writerows(rows)

    print(f"\nMoved {moved} files to {args.setaside}")
    print(f"Selection log: {log}")


if __name__ == "__main__":
    main()
